"""Segmentation over one synchronized camera set (perception/ros_capture.Frames, grabbed from the ROS topics) shared by
the perception node and the tests; writes masks / detections / overlays to an output dir (outputs only, never inputs)."""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
from PIL import Image, ImageDraw

PALETTE = [(255, 200, 0), (0, 220, 255), (60, 255, 60), (255, 80, 255), (255, 60, 60), (0, 160, 255), (255, 255, 255),
           (255, 140, 0), (160, 100, 255), (0, 255, 180)]


def colour(obj):
    """Overlay colour of a mask key (<class> or <class>_<i>): fixed per class name, no object list."""
    k = obj.rsplit("_", 1)[0] if obj.rsplit("_", 1)[-1].isdigit() else obj
    return PALETTE[zlib.crc32(k.encode()) % len(PALETTE)]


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


def zoom_instances(seg, rgb, dets, around, prompts, instances, pad=(0.5, 1.0, 0.5, 0.2), scale=4.0, max_frac=0.3):
    """Re-segment the objects of `prompts` in an upscaled crop around detection `around` (pad = margins left / top /
    right / bottom in units of its box size) and return them as full-image detections (objects.yaml `zoom`: small
    objects in the real scene camera, ~15 px wide, that Grounding DINO misses in the full image). Masks larger than
    max_frac of `around`'s mask are dropped (the whole holder labelled as the object). {} when `around` is missing."""
    import dataclasses
    if around not in dets:
        return {}
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = dets[around].box
    w, h = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - pad[0] * w)), int(max(0, y1 - pad[1] * h))
    X2, Y2 = int(min(W, x2 + pad[2] * w)), int(min(H, y2 + pad[3] * h))
    crop = Image.fromarray(rgb[Y1:Y2, X1:X2]).resize((int((X2 - X1) * scale), int((Y2 - Y1) * scale)), Image.BICUBIC)
    out = {}
    for k, d in seg.segment(np.array(crop), prompts, instances).items():
        m = np.zeros((H, W), bool)
        m[Y1:Y2, X1:X2] = np.array(Image.fromarray(d.mask).resize((X2 - X1, Y2 - Y1), Image.NEAREST))
        if m.sum() > max_frac * dets[around].mask.sum():
            continue
        b = d.box
        k = f"{k.rsplit('_', 1)[0]}_{sum(1 for o in out if o.rsplit('_', 1)[0] == k.rsplit('_', 1)[0]) + 1}"
        out[k] = dataclasses.replace(d, mask=m, box=(X1 + b[0] / scale, Y1 + b[1] / scale, X1 + b[2] / scale, Y1 + b[3] / scale))
    return out


WHOLE = "~whole"             # label suffix of an object competing with its own part (segment_capture parts pass)


def segment_capture(seg, frames, out_dir, prompts, cams=None, instances=None, zoom=(), parts=None):
    """Segment every camera of `frames`; writes <out>/<cam>/{<obj>_mask.png,detections.json,overlay.png}.
    instances: {obj: max_n} -> masks <obj>_1.. (Segmenter.segment).
    parts: optional second pass for objects.yaml `pose_part` (an opaque part of an object, segmented on its own prompt):
    {prompts: {obj: [part phrases]}, instances, descriptions: {obj: part text}, zoom: [(obj, around, kwargs)],
    whole: {obj + WHOLE: [phrases]} for every object of the call, whole_descriptions, whole_instances} ->
    <out>/<cam>/part/{<obj>[_i]_mask.png,...} (mask keys = the object's, so the estimator pairs them). Every object of the
    call competes as a label with the parts (a part phrase also boxes the whole object or another object; the verifier
    gives those candidates to the WHOLE labels, which are dropped)."""
    res = {}
    for cam in cams or frames.names():
        rgb = frames[cam]["rgb"]
        dets = seg.segment(rgb, prompts, instances) if instances else seg.segment(rgb, prompts)
        for obj, around, kw in zoom:          # [(object, around, zoom_instances kwargs)]: keep the zoom if it finds more
            z = zoom_instances(seg, rgb, dets, around, {obj: prompts[obj]}, {obj: instances[obj]}, **kw)
            if len(z) > sum(k.rsplit("_", 1)[0] == obj for k in dets):
                dets = {k: v for k, v in dets.items() if k.rsplit("_", 1)[0] != obj} | z
        res[cam] = save_result(out_dir, cam, rgb, dets, dict(seg.timings), seg.name)
        if parts:
            old = getattr(seg, "descriptions", None)
            if old is not None:
                seg.descriptions = {**old, **parts["whole_descriptions"], **parts["descriptions"]}
            try:
                pinst = {**parts["instances"], **parts["whole_instances"]}
                pp = {**parts["prompts"], **parts["whole"]}
                pd = seg.segment(rgb, pp, pinst) if pinst else seg.segment(rgb, pp)
                pd = {k: v for k, v in pd.items() if WHOLE not in k}
                for obj, around, kw in parts["zoom"]:
                    z = zoom_instances(seg, rgb, dets, around, {obj: parts["prompts"][obj]}, {obj: parts["instances"][obj]}, **kw)
                    if len(z) > sum(k.rsplit("_", 1)[0] == obj for k in pd):
                        pd = {k: v for k, v in pd.items() if k.rsplit("_", 1)[0] != obj} | z
            finally:
                if old is not None:
                    seg.descriptions = old
            res[cam]["parts"] = save_result(out_dir, os.path.join(cam, "part"), rgb, pd, dict(seg.timings), seg.name)["objects"]
    return res


def segment_objects(seg, frames, out_dir, objects, specs, cams=None, zoom=False, parts=True):
    """segment_capture with everything taken from objects.yaml specs (perception/pose/estimator.load_specs): prompts,
    instances, SigLIP descriptions (+ the objects' `negatives` added to the verifier's scene negatives), (zoom=True, real
    scene camera) the optional zoom crops, and (parts=True) the `pose_part` prompts of the objects that have one."""
    prompts = {o: list(specs[o]["prompt"]) for o in objects}
    inst = {o: int(specs[o]["instances"]) for o in objects if int(specs[o].get("instances", 1)) > 1}
    zm = [(o, specs[o]["zoom"]["around"], {k: v for k, v in specs[o]["zoom"].items() if k != "around"})
          for o in objects if zoom and specs[o].get("zoom") and specs[o]["zoom"]["around"] in objects]
    po = [o for o in objects if parts and specs[o].get("pose_part")]
    pp = None
    if po:
        pp = dict(prompts={o: list(specs[o]["pose_part"]["prompt"]) for o in po},
                  instances={o: inst[o] for o in po if o in inst},
                  descriptions={o: specs[o]["pose_part"]["description"] for o in po if specs[o]["pose_part"].get("description")},
                  zoom=[(o, a, kw) for o, a, kw in zm if o in po and o in inst],
                  whole={o + WHOLE: prompts[o] for o in objects},
                  whole_descriptions={o + WHOLE: specs[o].get("description") or prompts[o][0] for o in objects},
                  whole_instances={o + WHOLE: n for o, n in inst.items()})
    old = getattr(seg, "descriptions", None)
    old_neg = getattr(seg, "negatives", None)
    if old is not None:
        seg.descriptions = {**old, **{o: specs[o]["description"] for o in objects if specs[o].get("description")}}
    if old_neg is not None:       # objects.yaml `negatives`: verifier texts of look-alikes that are no object of the call
        seg.negatives = list(old_neg) + [t for o in objects for t in specs[o].get("negatives", []) if t not in old_neg]
    try:
        # zoom_instances needs an instance count for the zoomed object
        return segment_capture(seg, frames, out_dir, prompts, cams, instances=inst or None,
                               zoom=[(o, a, kw) for o, a, kw in zm if o in inst], parts=pp)
    finally:
        if old is not None:
            seg.descriptions = old
        if old_neg is not None:
            seg.negatives = old_neg
