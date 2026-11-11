"""Mask check of a 6D pose: render the posed mesh's silhouette into every camera where the object has a 2D instance mask
and compare it with that mask. A pose whose silhouette does not match the segmentation is wrong (turned, shifted, on
the wrong object) even when its depth consistency is high. Generic: no object names; the threshold is
perception/config.yaml mask_check.min_score (objects.yaml `mask_min_score` overrides it per object, unused so far).

Per view: silhouette S (nvdiffrast, the GPU rasteriser FoundationPose already uses) with its depth Z; pixels hidden in
the observed depth (something in front of the model surface by more than max(5 mm, 1 % z)) and pixels inside another
object's mask (occluders, or regions another object claims) are not judged. The object's instance mask m with the
largest IoU against the judged silhouette is its match (instance masks are not matched across cameras):
  iou = |S & m| / |S | m|,  precision = |S & m| / |S|  (a pose sticking out of the mask),  recall = |S & m| / |m|
  (the part of the mask the pose explains),  view score = max(precision, recall).
A wrong pose (turned, shifted) both sticks out of the mask and leaves part of it unexplained; a correct pose on an
imperfect mask loses only one side: an under-segmented mask (only the rim of a flat container) keeps recall ~1, a mask over
two touching copies of an object keeps precision ~1. IoU alone rejected such correct poses (sim fixtures: 0.27 / 0.38).
Checked views: the posed mesh is visible (>= MIN_PX judged pixels) and its matched mask overlaps it (IoU >=
mask_check.min_overlap); a view where none of the object's masks touches the silhouette (instance missed by the
segmenter there, or the class mask is another object) is not checked.
  score = lowest view score over the checked views (every checked view must agree);  iou = lowest IoU over them.

  from perception.pose.mask_check import check, min_score
  r = check(T_world_obj, mdl, views, vm, obj, specs, glctx)
  # -> {score, iou (None if no view was checked), views: {cam: {iou, precision, recall, key, px, checked}}}
"""
from __future__ import annotations

import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = yaml.safe_load(open(os.path.join(ROOT, "perception", "config.yaml"))).get("mask_check") or {}
MIN_PX = 50            # judged silhouette pixels below this: the view does not see the object (not checked)
MIN_OVERLAP = float(CFG.get("min_overlap", 0.05))


def min_score(obj=None, specs=None):
    """The threshold for obj (objects.yaml mask_min_score, else perception/config.yaml mask_check.min_score)."""
    sp = (specs or {}).get(obj) or {}
    return float(sp.get("mask_min_score", CFG.get("min_score", 0.0)))


def render(glctx, mdl, T_cam_obj, K, hw, near=0.01, far=10.0):
    """Silhouette (bool HxW) and camera depth (HxW [m], 0 outside) of mesh mdl at T_cam_obj (OpenCV camera frame)."""
    import torch
    import nvdiffrast.torch as dr
    key = id(glctx)
    cache = mdl.__dict__.setdefault("_dr", {})
    if key not in cache:
        cache[key] = (torch.as_tensor(mdl.V, dtype=torch.float32, device="cuda"),
                      torch.as_tensor(mdl.F, dtype=torch.int32, device="cuda").contiguous())
    V, F = cache[key]
    T = torch.as_tensor(T_cam_obj, dtype=torch.float32, device="cuda")
    P = V @ T[:3, :3].T + T[:3, 3]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    h, w = hw
    # pixel centre (u, v) integer -> NDC (2u + 1) / W - 1; nvdiffrast row 0 = NDC y -1, so row index = v
    xn = (2 * (K[0, 0] * x + K[0, 2] * z) + z) / w - z          # = ndc_x * z (clip x, w = z)
    yn = (2 * (K[1, 1] * y + K[1, 2] * z) + z) / h - z
    zc = (z * (far + near) - 2 * far * near) / (far - near)
    clip = torch.stack([xn, yn, zc, z], 1)[None].contiguous()
    rast, _ = dr.rasterize(glctx, clip, F, resolution=[h, w])
    depth, _ = dr.interpolate(P[None, :, 2:3].contiguous(), rast, F)
    sil = rast[0, ..., 3] > 0
    return sil.cpu().numpy(), (depth[0, ..., 0] * sil).cpu().numpy()


def check(T_world, mdl, views, vm, obj, specs, glctx, key_class=None):
    """Mask IoU of the pose T_world (mesh frame in world) in every view with a mask of obj.
    vm: {cam: {mask key: bool mask at the view's resolution}}. -> {score, iou (None if no view was checked), views}."""
    if key_class is None:
        from perception.pose.estimator import key_class
    out = {}
    for v in views:
        masks = vm.get(v.name) or {}
        mine = {k: m for k, m in masks.items() if key_class(k, specs) == obj and m.any()}
        if not mine:
            continue
        sil, Z = render(glctx, mdl, np.linalg.inv(v.T_world_cam) @ T_world, v.K, v.hw)
        if sil.sum() < MIN_PX:
            continue
        D = v.depth
        hidden = (D > 0) & (D < Z - np.maximum(0.005, 0.01 * Z))
        S = sil & ~hidden
        best = None
        for k, m in mine.items():
            others = np.zeros(v.hw, bool)
            for k2, m2 in masks.items():
                if k2 != k:
                    others |= m2
            Sj = S & ~others
            if Sj.sum() < MIN_PX:
                continue
            inter = float((Sj & m).sum())
            iou = inter / float((Sj | m).sum())
            if best is None or iou > best["iou"]:
                best = dict(iou=round(iou, 4), precision=round(inter / float(Sj.sum()), 4),
                            recall=round(inter / float(m.sum()), 4), key=k, px=int(Sj.sum()))
        if best is not None:
            best["checked"] = best["iou"] >= MIN_OVERLAP
            out[v.name] = best
    chk = [r for r in out.values() if r["checked"]]
    return dict(score=min(max(r["precision"], r["recall"]) for r in chk) if chk else None,
                iou=min(r["iou"] for r in chk) if chk else None, views=out)
