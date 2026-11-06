"""Text-prompted instance segmentation behind one small interface.

    seg = make_segmenter("gdino-base+sam2.1-large+siglip")   # '<DETECTORS>+<SAMS>[+<VERIFIERS>]'
    dets = seg.segment(rgb, {"plate": ["beige plate"], "bowl": ["pink bowl"]})
    dets["plate"].mask  # HxW bool, .score, .det_score, .verify_p, .mask_score (SAM), .box (x1,y1,x2,y2 px), .phrase

segment(rgb, prompts) takes an HxWx3 uint8 RGB image and {object: [phrases]} and returns
{object: Detection} for the objects it found (missing key = not found). One detection per
object, except objects listed in instances={object: max_n} (task D: several vial caps / dishes):
those return up to max_n detections as "<object>_1".."<object>_n" (best score first; a mask that
covers two others, i.e. a box around a group, and overlapping duplicates are dropped). GroundedSam2: Grounding DINO proposes boxes for all phrases in one pass, SAM 2.1 turns
every candidate box into a mask, and (optionally) SigLIP/CLIP re-labels each masked crop over the
object descriptions plus a few scene negatives (floor, wall, robot gripper): a candidate keeps
the object the verifier prefers (or is dropped if a negative wins), score = det_score x p. This
removes GDINO's label mix-ups (a close-up bin read as "pink bowl") and false positives on the
floor in the wrist views. A SAM 3.x segmenter (native text prompts) only has to implement
Segmenter.segment with the same signature.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch
from PIL import Image

DEFAULT_PROMPTS = {"plate": ["beige plate"], "bowl": ["pink bowl"], "bin": ["dark blue plastic tub"],
                   "cup": ["red plastic cup"]}
# CLIP texts for the verifier: one description per object (first phrase if missing) + scene negatives
DEFAULT_DESCRIPTIONS = {"plate": "a beige compartment plate", "bowl": "a pink bowl", "bin": "a navy blue plastic bin",
                        "cup": "a red plastic cup", "cap": "a dark blue screw cap of a tube",
                        "rack": "a yellow foam tube rack", "dish": "a square beige paper dish", "tray": "a black plastic serving tray"}
NEGATIVES = ["a beige floor", "a grey wall", "a black robot gripper", "a grey robot arm"]


@dataclasses.dataclass
class Detection:
    mask: np.ndarray          # HxW bool
    score: float              # detector (grounding) confidence
    mask_score: float         # SAM predicted IoU
    box: tuple                # x1, y1, x2, y2 in pixels
    phrase: str
    det_score: float = 0.0    # raw detector score (score = det_score x verifier probability)
    verify_p: float = 1.0


class Segmenter:
    name = "base"

    def segment(self, rgb: np.ndarray, prompts: dict[str, list[str]]) -> dict[str, Detection]:
        raise NotImplementedError

    timings: dict = {}


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Detector:
    """Open-vocabulary box detector: detect(img, phrases) -> [(phrase_idx, box, score)]."""

    def __init__(self, model_id, device):
        self.model_id, self.device = model_id, device


class GroundingDino(Detector):
    # IDEA-Research/grounding-dino-{tiny,base}, openmmlab-community/mm_grounding_dino_*
    def __init__(self, model_id, device, box_threshold=0.25, text_threshold=0.25):
        super().__init__(model_id, device)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.bt, self.tt = box_threshold, text_threshold

    @torch.inference_mode()
    def detect(self, img, phrases):
        # one pass with every phrase: they compete for the same boxes
        text = " . ".join(p.lower() for p in phrases) + " ."
        inputs = self.proc(images=img, text=text, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model(**inputs)
        out.pred_boxes, out.logits = out.pred_boxes.float(), out.logits.float()
        r = self.proc.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=self.bt, text_threshold=self.tt,
            target_sizes=[img.size[::-1]])[0]
        labels = r.get("text_labels", r.get("labels"))
        res = []
        for box, score, lab in zip(r["boxes"].tolist(), r["scores"].tolist(), labels):
            k = self.match(lab, phrases)
            if k is not None:
                res.append((k, box, score))
        return res

    @staticmethod
    def match(lab, phrases):
        """GDINO returns the sub-phrase tokens above text_threshold; map back to a phrase."""
        lab = lab.strip().lower()
        best, best_n = None, 0
        for k, p in enumerate(phrases):
            if lab == p.lower():
                return k
            n = len(set(lab.split()) & set(p.lower().split()))
            if n > best_n:
                best, best_n = k, n
        return best


class OwlV2(Detector):
    # google/owlv2-base-patch16-ensemble, google/owlv2-large-patch14-ensemble
    def __init__(self, model_id, device, threshold=0.1):
        super().__init__(model_id, device)
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
        self.th = threshold

    @torch.inference_mode()
    def detect(self, img, phrases):
        inputs = self.proc(text=[[f"a photo of a {p}" for p in phrases]], images=img, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        s = max(img.size)          # OWLv2 pads to a square at the bottom/right
        r = self.proc.post_process_grounded_object_detection(out, threshold=self.th, target_sizes=[(s, s)])[0]
        w, h = img.size
        return [(int(k), [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)], sc)
                for b, sc, k in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())]


DETECTORS = {
    "gdino-tiny": (GroundingDino, "IDEA-Research/grounding-dino-tiny"),
    "gdino-base": (GroundingDino, "IDEA-Research/grounding-dino-base"),
    "mmgdino-large": (GroundingDino, "openmmlab-community/mm_grounding_dino_large_all"),
    "owlv2-base": (OwlV2, "google/owlv2-base-patch16-ensemble"),
    "owlv2-large": (OwlV2, "google/owlv2-large-patch14-ensemble"),
}
SAMS = {"sam2.1-tiny": "facebook/sam2.1-hiera-tiny", "sam2.1-small": "facebook/sam2.1-hiera-small",
        "sam2.1-base": "facebook/sam2.1-hiera-base-plus", "sam2.1-large": "facebook/sam2.1-hiera-large"}


class Verifier:
    """Zero-shot (CLIP / SigLIP) classification of masked crops (crop to the box + 10 %, outside the mask white:
    a grey/black fill made CLIP pick "grey robot arm"/"black robot gripper" for the bin)."""

    def __init__(self, model_id, device):
        from transformers import AutoModel, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else None)
        self.model = self.model.to(device).eval()
        self.device = device
        self.padding = "max_length" if "siglip" in model_id else True    # SigLIP was trained with max_length

    @staticmethod
    def crop(rgb, mask, box):
        h, w = mask.shape
        x1, y1, x2, y2 = box
        mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
        c = rgb[y1:y2, x1:x2].copy()
        c[~mask[y1:y2, x1:x2]] = 255
        return Image.fromarray(c)

    @torch.inference_mode()
    def probs(self, crops, texts):
        inputs = self.proc(text=texts, images=crops, return_tensors="pt", padding=self.padding).to(self.device)
        if self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        return self.model(**inputs).logits_per_image.float().softmax(-1).cpu().numpy()


# SigLIP so400m: 1/45 errors on the dev candidates (a 1160 px plate sliver) vs 3-5 for CLIP ViT-L/14,
# which called the close-up bin in the right wrist view "a grey robot arm" (logs/t5_dev_probe4.log)
VERIFIERS = {"clip-l": "openai/clip-vit-large-patch14", "siglip": "google/siglip-so400m-patch14-384"}


class GroundedSam2(Segmenter):
    """Grounded-SAM-2: open-vocabulary boxes (Grounding DINO / OWLv2) -> SAM 2.1 box prompts
    (-> optional CLIP re-labelling of the masked candidates)."""

    def __init__(self, detector="gdino-base", sam="sam2.1-large", verifier="siglip", device=None,
                 detector_kwargs=None, min_score=0.1, max_candidates=10):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cls, mid = DETECTORS[detector]
        self.detector = cls(mid, self.device, **(detector_kwargs or {}))
        from transformers import Sam2Model, Sam2Processor
        self.sam_proc = Sam2Processor.from_pretrained(SAMS[sam])
        self.sam = Sam2Model.from_pretrained(SAMS[sam]).to(self.device).eval()
        self.verifier = Verifier(VERIFIERS[verifier], self.device) if verifier else None
        self.name = f"{detector}+{sam}" + (f"+{verifier}" if verifier else "")
        self.min_score, self.max_candidates = min_score, max_candidates
        self.descriptions, self.negatives = DEFAULT_DESCRIPTIONS, NEGATIVES
        self.timings, self.candidates = {}, []

    @staticmethod
    def dedup(dets, owner):
        """Per object, drop boxes that duplicate a higher-scoring box of the same object."""
        keep = []
        for k, box, sc in sorted(dets, key=lambda d: -d[2]):
            if not any(owner[k] == owner[k2] and box_iou(box, b2) > 0.85 for k2, b2, _ in keep):
                keep.append((k, box, sc))
        return keep

    @torch.inference_mode()
    def masks(self, img, boxes):
        inputs = self.sam_proc(images=img, input_boxes=[boxes], return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            res = self.sam(**inputs, multimask_output=False)
        m = self.sam_proc.post_process_masks(res.pred_masks.float(), inputs["original_sizes"])[0]
        return m[:, 0].cpu().numpy().astype(bool), res.iou_scores.float().cpu().numpy().reshape(len(boxes), -1)[:, 0]

    @staticmethod
    def pick_instances(cands, masks, max_n):
        """cands [(score, obj, i, k, p)] of one object, best first -> up to max_n of them: masks covering >= 60 % of
        two other candidates (a group box) and masks overlapping an accepted one (IoU > 0.3) are dropped."""
        area = {c[2]: max(1, int(masks[c[2]].sum())) for c in cands}

        def cover(a, b):          # fraction of b inside a
            return (masks[a] & masks[b]).sum() / area[b]
        singles = [c for c in cands if sum(cover(c[2], d[2]) > 0.6 for d in cands if d[2] != c[2]) < 2]
        out = []
        for c in singles:
            if all((masks[c[2]] & masks[o[2]]).sum() / (masks[c[2]] | masks[o[2]]).sum() <= 0.3 for o in out):
                out.append(c)
            if len(out) == max_n:
                break
        return out

    @torch.inference_mode()
    def segment(self, rgb, prompts=None, instances=None):
        prompts = prompts or DEFAULT_PROMPTS
        instances = instances or {}
        img = Image.fromarray(rgb)
        sync = torch.cuda.synchronize if self.device == "cuda" else (lambda: None)
        t0 = time.perf_counter()
        objs = list(prompts)
        owner = [o for o in objs for _ in prompts[o]]
        phrases = [p for o in objs for p in prompts[o]]
        n_max = self.max_candidates + 3 * sum(instances.values())
        dets = self.dedup(self.detector.detect(img, phrases), owner)[:n_max]
        sync()
        t1 = time.perf_counter()
        out, self.candidates = {}, []
        if dets:
            masks, ious = self.masks(img, [list(map(float, b)) for _, b, _ in dets])
            sync()
            t2 = time.perf_counter()
            if self.verifier is not None:
                texts = [self.descriptions.get(o, prompts[o][0]) for o in objs] + self.negatives
                crops = [self.verifier.crop(rgb, m, b) for m, (_, b, _) in zip(masks, dets)]
                P = self.verifier.probs(crops, texts)
            cands = []
            for i, (k, box, sc) in enumerate(dets):
                if self.verifier is None:
                    obj, p = owner[k], 1.0
                else:
                    j = int(P[i].argmax())
                    if j >= len(objs):          # a scene negative wins: not an object
                        self.candidates.append(dict(phrase=phrases[k], box=box, det=sc, clip=P[i].round(3).tolist(), obj=None))
                        continue
                    obj, p = objs[j], float(P[i, j])
                self.candidates.append(dict(phrase=phrases[k], box=box, det=sc,
                                            clip=None if self.verifier is None else P[i].round(3).tolist(), obj=obj))
                if masks[i].any():
                    cands.append((sc * p, obj, i, k, p))
            def det(score, i, k, p):
                return Detection(mask=masks[i], score=float(score), mask_score=float(ious[i]),
                                 box=tuple(float(v) for v in dets[i][1]), phrase=phrases[k],
                                 det_score=float(dets[i][2]), verify_p=p)
            cands = [c for c in sorted(cands, key=lambda c: -c[0]) if c[0] >= self.min_score]
            for obj in objs:
                mine = [c for c in cands if c[1] == obj]
                if obj in instances:
                    for j, (score, _, i, k, p) in enumerate(self.pick_instances(mine, masks, instances[obj])):
                        out[f"{obj}_{j + 1}"] = det(score, i, k, p)
                elif mine:
                    out[obj] = det(mine[0][0], *mine[0][2:])
        else:
            t2 = t1
        sync()
        t3 = time.perf_counter()
        self.timings = {"detect_s": t1 - t0, "sam_s": t2 - t1, "verify_s": t3 - t2, "total_s": t3 - t0,
                        "candidates": len(dets)}
        return out


def make_segmenter(name="gdino-base+sam2.1-large+siglip", device=None) -> Segmenter:
    """'<detector>+<sam>[+<verifier>]' -> GroundedSam2. Add other back-ends (e.g. 'sam3.1') here."""
    det, sam, *ver = name.split("+")
    return GroundedSam2(det, sam, ver[0] if ver else None, device)
