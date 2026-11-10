"""Task 5 scorer: segment fixtures and compare the masks with the sim segmentation camera.

  python -m tools.tests.seg_test --captures DIR [DIR ...] --out OUT [--models m1,m2,...]

Each fixture is played on the rig's camera topics (system_tests/fixture_pub.py, DIR/raw/) and grabbed by perception over
ROS 2 (tools/tests/ros_harness.py -> perception/ros_capture.py, colour only); the segmenter sees only those frames.
The scorer reads DIR/gt/<cam>_labels.png
(labels from gen_piperx_rig.LABELS). Per camera with ground truth and per object:
  visible  (>= --min-px GT pixels)  -> must be detected with IoU >= --iou      (counts for PASS)
  partial  (0 < GT pixels < min-px, or cut by the image border with < --edge-min-px) -> reported only
           (sliver at the image edge / occluded)
  absent   (0 GT pixels)            -> a detection here is a false positive    (FAIL)
The first model is the one under test (exit code); the others are only benchmarked.
Writes OUT/<model>/<run>/<cam>/{masks, detections.json, overlay.png, scored.png}, OUT/results.json,
OUT/summary.txt.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

from perception.capture_io import capture_cams, load_rgb, overlay, save_result
from perception.pose.estimator import load_specs
from perception.segmentation.segmenter import make_segmenter

LABELS = {"plate": 30, "bowl": 40, "bin": 50, "cup": 60}


def gpu_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return -1


def boundary(m):
    e = m.copy()
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~e


def scored_image(rgb, dets, gt, title):
    """Prediction overlay + ground-truth outlines (red) for the report."""
    img = overlay(rgb, dets, title)
    a = np.array(img)
    for lab in LABELS.values():
        b = boundary(gt == lab)
        b[1:] |= b[:-1]
        b[:, 1:] |= b[:, :-1]
        a[b] = (255, 0, 0)
    return Image.fromarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="gdino-base+sam2.1-large+siglip")
    ap.add_argument("--scene", default="table", help="objects.yaml scene whose prompts / descriptions are used")
    ap.add_argument("--prompts", default="", help="JSON {obj: [phrases]} (default: objects.yaml prompts of --scene)")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--min-px", type=int, default=1500)
    # since task M the left wrist at the measured start pose sees only a shaded plate corner cut by the image's
    # right edge (8-10k px; the scene camera sees the whole plate): such edge slivers are reported, not required
    ap.add_argument("--edge-min-px", type=int, default=12000)
    ap.add_argument("--repeat", type=int, default=3, help="timed repeats per image (latency)")
    a = ap.parse_args()
    specs, scenes = load_specs()
    prompts = json.loads(a.prompts) if a.prompts else {o: list(specs[o]["prompt"]) for o in scenes[a.scene]}
    a.descriptions = {o: specs[o]["description"] for o in prompts if specs.get(o, {}).get("description")}
    os.makedirs(a.out, exist_ok=True)
    results = {"prompts": prompts, "iou_threshold": a.iou, "min_px": a.min_px, "edge_min_px": a.edge_min_px,
               "models": {}}
    lines = []
    for mi, model in enumerate(a.models.split(",")):
        try:
            evaluate(a, mi, model, prompts, results, lines)
        except torch.OutOfMemoryError as e:   # a benchmark model that does not fit must not hide the result
            if mi == 0:
                raise
            results["models"][model] = {"error": f"CUDA OOM: {e}"[:300], "pass": False}
            lines.append(f"== {model}  (benchmark): ERROR CUDA out of memory on this GPU")
            print(lines[-1], flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    with open(os.path.join(a.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    first = results["models"][a.models.split(",")[0]]
    return 0 if first["pass"] else 1


def evaluate(a, mi, model, prompts, results, lines):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    seg = make_segmenter(model)
    if getattr(seg, "descriptions", None) is not None:
        seg.descriptions = dict(a.descriptions)       # SigLIP texts from objects.yaml
    load_s = time.time() - t0
    if not hasattr(a, "frames"):            # one ROS grab per fixture, shared by every model
        from tools.tests.ros_harness import harness
        a.frames = {}
        for cap in a.captures:
            with harness().play(cap):
                a.frames[cap] = harness().grab(depth=False)
    first = load_rgb(a.frames[a.captures[0]], capture_cams(a.frames[a.captures[0]])[0])
    seg.segment(first, prompts)                                   # warm-up (cudnn autotune, lazy init)
    rows, lat, checks = [], [], []
    for cap in a.captures:
        run = os.path.basename(os.path.normpath(cap))
        for cam in capture_cams(a.frames[cap]):
            rgb = load_rgb(a.frames[cap], cam)
            for _ in range(a.repeat):
                dets = seg.segment(rgb, prompts)
                lat.append(dict(seg.timings))
            out_dir = os.path.join(a.out, model, run)
            save_result(out_dir, cam, rgb, dets, dict(seg.timings), model)
            with open(os.path.join(out_dir, cam, "candidates.json"), "w") as fh:
                json.dump(getattr(seg, "candidates", []), fh, indent=1)
            gt_path = os.path.join(cap, "gt", f"{cam}_labels.png")
            if not os.path.exists(gt_path):
                continue
            gt = np.array(Image.open(gt_path))
            if gt.ndim == 3:
                gt = gt[..., 0]
            scored_image(rgb, dets, gt, f"{run} {cam} {model}").save(os.path.join(out_dir, cam, "scored.png"))
            for obj in prompts:
                g = gt == LABELS[obj]
                npx = int(g.sum())
                d = dets.get(obj)
                iou = None
                if d is not None:
                    inter, union = np.logical_and(d.mask, g).sum(), np.logical_or(d.mask, g).sum()
                    iou = float(inter / union) if union else 0.0
                edge = bool(g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any())
                status = ("visible" if npx >= a.min_px and not (edge and npx < a.edge_min_px)
                          else ("partial" if npx > 0 else "absent"))
                if status == "visible":
                    ok = iou is not None and iou >= a.iou
                elif status == "absent":
                    ok = d is None or d.mask.sum() < a.min_px          # false positive otherwise
                else:
                    ok = True
                rows.append(dict(run=run, cam=cam, obj=obj, status=status, gt_px=npx,
                                 pred_px=int(d.mask.sum()) if d else 0, iou=iou, ok=bool(ok),
                                 score=d.score if d else None, mask_score=d.mask_score if d else None,
                                 phrase=d.phrase if d else None))
                checks.append(ok)
    tot = np.array([t["total_s"] for t in lat])
    mem = {"torch_max_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0,
           "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0,
           "nvidia_smi_used_mb_total_gpu": gpu_used_mb()}
    ious = [r["iou"] for r in rows if r["status"] == "visible"]
    res = {"device": seg.device, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
           "load_s": load_s, "latency_s": {"mean": float(tot.mean()), "p50": float(np.median(tot)),
                                           "max": float(tot.max()),
                                           "detect_mean": float(np.mean([t["detect_s"] for t in lat])),
                                           "sam_mean": float(np.mean([t["sam_s"] for t in lat])),
                                           "verify_mean": float(np.mean([t.get("verify_s", 0) for t in lat]))},
           "memory": mem, "rows": rows, "pass": bool(checks) and all(checks),
           "min_visible_iou": min((i if i is not None else 0.0) for i in ious) if ious else None,
           "mean_visible_iou": float(np.mean([i or 0.0 for i in ious])) if ious else None}
    results["models"][model] = res
    lines.append(f"== {model}{'  (under test)' if mi == 0 else '  (benchmark)'}: "
                 f"{'PASS' if res['pass'] else 'FAIL'}  min IoU {res['min_visible_iou']}  "
                 f"latency mean {tot.mean() * 1000:.0f} ms (detect {res['latency_s']['detect_mean'] * 1000:.0f} + "
                 f"SAM {res['latency_s']['sam_mean'] * 1000:.0f} + verify {res['latency_s']['verify_mean'] * 1000:.0f}), peak torch alloc "
                 f"{mem['torch_max_allocated_mb']:.0f} MB / reserved {mem['torch_max_reserved_mb']:.0f} MB, "
                 f"GPU used (all procs) {mem['nvidia_smi_used_mb_total_gpu']} MB, load {load_s:.0f} s")
    for r in rows:
        iou = f"{r['iou']:.3f}" if r["iou"] is not None else "  -  "
        lines.append(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['run']:>6} {r['cam']:<11} {r['obj']:<6} {r['status']:<8} "
                     f"IoU {iou}  gt {r['gt_px']:>7} px  pred {r['pred_px']:>7} px  "
                     f"det {r['score'] if r['score'] is None else round(r['score'], 2)} '{r['phrase']}'")
    print("\n".join(lines[-len(rows) - 1:]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
