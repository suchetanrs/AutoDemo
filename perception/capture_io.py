"""Capture-dir I/O shared by the CLI, the HTTP service and the test (see simulation/bridge/capture_frames.py).

Only <capture>/<cam>/{color.png,depth.npy,camera_info.json} are read here; <capture>/gt/ is for the
scorer (seg_test.py) and is never touched by the pipeline.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw

COLOURS = {"plate": (255, 200, 0), "bowl": (0, 220, 255), "bin": (60, 255, 60), "cup": (255, 80, 255),
           "cap": (255, 60, 60), "rack": (0, 160, 255), "dish": (60, 255, 60), "tray": (255, 255, 255)}


def colour(obj):
    return COLOURS.get(obj, COLOURS.get(obj.rsplit("_", 1)[0], (255, 0, 255)))


def load_rgb(capture, cam):
    return np.array(Image.open(os.path.join(capture, cam, "color.png")).convert("RGB"))


def capture_cams(capture):
    meta = os.path.join(capture, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))["cams"]
    return sorted(d for d in os.listdir(capture) if os.path.exists(os.path.join(capture, d, "color.png")))


def overlay(rgb, dets, title=""):
    img = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    for obj, d in dets.items():
        c = colour(obj)
        a = np.zeros((*d.mask.shape, 4), np.uint8)
        a[d.mask] = (*c, 110)
        layer = Image.alpha_composite(layer, Image.fromarray(a))
    img = Image.alpha_composite(img, layer)
    dr = ImageDraw.Draw(img)
    for obj, d in dets.items():
        c = colour(obj)
        dr.rectangle(d.box, outline=c, width=2)
        dr.text((d.box[0] + 3, max(d.box[1] - 12, 0)), f"{obj} '{d.phrase}' {d.score:.2f}/{d.mask_score:.2f}", fill=c)
    if title:
        dr.text((5, 5), title, fill=(255, 255, 255))
    return img.convert("RGB")


def save_result(out_dir, cam, rgb, dets, timings, model):
    d = os.path.join(out_dir, cam)
    os.makedirs(d, exist_ok=True)
    for obj, det in dets.items():
        Image.fromarray(det.mask.astype(np.uint8) * 255).save(os.path.join(d, f"{obj}_mask.png"))
    js = {"model": model, "timings": timings,
          "objects": {o: {"score": x.score, "mask_score": x.mask_score, "box": list(x.box), "phrase": x.phrase,
                          "mask": f"{o}_mask.png", "pixels": int(x.mask.sum())} for o, x in dets.items()}}
    with open(os.path.join(d, "detections.json"), "w") as fh:
        json.dump(js, fh, indent=1)
    overlay(rgb, dets, f"{cam} {model}").save(os.path.join(d, "overlay.png"))
    return js


def segment_capture(seg, capture, out_dir, prompts=None, cams=None, instances=None):
    """Segment every camera of a capture dir; writes <out>/<cam>/{<obj>_mask.png,detections.json,overlay.png}.
    instances: {obj: max_n} -> masks <obj>_1.. (Segmenter.segment)."""
    res = {}
    for cam in cams or capture_cams(capture):
        rgb = load_rgb(capture, cam)
        dets = seg.segment(rgb, prompts, instances) if instances else seg.segment(rgb, prompts)
        res[cam] = save_result(out_dir, cam, rgb, dets, dict(seg.timings), seg.name)
    return res
