# Perception (task 5): text-prompted masks

Own image `autodemo-perception:latest` (`./run.sh seg-build`, PyTorch 2.7.1 + CUDA 12.8 for the RTX 5060 /
sm_120; HF transformers). Weights download on first use into `perception/.cache/` (git-ignored, mounted as
HF_HOME). Default segmenter: **Grounding DINO base + SAM 2.1 large + SigLIP check** (`gdino-base+sam2.1-large+siglip`).

How it works (`autodemo_perception/segmenter.py`): Grounding DINO base gets all phrases in one text prompt
(fp16, box/text threshold 0.25) -> up to 10 candidate boxes -> SAM 2.1 large masks every box (bf16) ->
SigLIP so400m/14-384 classifies each masked crop (outside the mask white) over one description per object plus
scene negatives ("a beige floor", "a grey wall", "a black robot gripper", "a grey robot arm"). A candidate
takes the object SigLIP prefers (dropped if a negative wins); score = det x p_verifier; best candidate per object.

Why this combination (dev frames, logs/t5_dev_*.log in the session folder; benchmark in metrics/t5/run1):
- Grounding DINO base/tiny + SAM 2.1 already give IoU 0.98-0.99 on the scene camera. In the wrist views
  (close-ups at home pose) GDINO alone hallucinates: the floor as "beige plate", the gripper fingers as
  "tub", the close-up bin as "pink bowl". The zero-shot check removes these. CLIP ViT-L/14 as the checker
  made 3-5/45 mistakes on the dev candidates (the close-up bin in the right wrist view became "a grey robot
  arm": one official FAIL, logs/t5_run2_clip_fail.log); SigLIP so400m made 1/45 (a 1160 px plate sliver).
- OWLv2 (base/large) missed the plate and swapped labels on these renders; MM-Grounding-DINO large ran out
  of memory on the 8 GB GPU at its default 800x1333 input.
- The bin phrase "dark blue plastic tub" scored highest of navy bin / blue tub / storage bin / black tub.

## Pipeline input: captures
`./run.sh seg-capture [DIR]` (scripts/capture_frames.py, gz image) writes one synchronized set (same sim stamp)
per camera: `DIR/<cam>/{color.png, depth.npy (float32 m, 0 = invalid), depth_mm.png, camera_info.json}` and
`DIR/meta.json` (arm joints). `camera_info.json` has the colour and depth K, sizes and the camera pose in the
world (gz sensor frame; the sim's FK of the rig = URDF FK). `DIR/gt/<cam>_labels.png` are the segmentation
camera labels (plate 30, bowl 40, bin 50) for SCORERS only: the pipeline never reads them, and nothing reads
object poses. The capture world adds scorer-only segmentation cameras to the wrist cams (`--wrist-seg`).

## Interface for tasks 6/7
Python (inside this image):
```python
from autodemo_perception.segmenter import make_segmenter, DEFAULT_PROMPTS
seg = make_segmenter("gdino-base+sam2.1-large+siglip")
dets = seg.segment(rgb)   # DEFAULT_PROMPTS = {"plate": ["beige plate"], "bowl": ["pink bowl"], "bin": ["dark blue plastic tub"]}
dets["plate"].mask, .box, .score, .mask_score, .phrase   # mask HxW bool in the colour image
```
`Segmenter.segment(rgb, prompts) -> {object: Detection}` is the swap point: a SAM 3.x back-end only implements
that method and registers a name in `make_segmenter`.

HTTP (`./run.sh seg-serve`, 127.0.0.1:47200; client `autodemo_perception/client.py` needs only numpy):
```python
from autodemo_perception.client import segment, segment_capture
dets = segment(rgb)                     # {obj: {"mask": bool HxW, "score", "mask_score", "box", "phrase"}}
segment_capture("/demo/output/seg_capture", "/demo/output/seg_capture/masks")   # file based
```
`segment_capture` writes `<out>/<cam>/{<obj>_mask.png, detections.json, overlay.png}`. Masks are in the colour
image; for the scene camera the depth image has other intrinsics (848x480 vs 1280x720, same optical frame):
reproject with both K's.

## Test
`./run.sh seg-test`: 3 fresh sim captures (run 1 nominal, runs 2-3 with object poses +-2 cm / +-10 deg and
lights x0.85-1.15), then `autodemo_perception.seg_test` scores IoU per camera/object against the labels
(visible objects need IoU >= 0.7; detections of absent objects fail). `SEG_MODELS=a,b,...` benchmarks more
models (names in `segmenter.DETECTORS` / `SAMS`).
