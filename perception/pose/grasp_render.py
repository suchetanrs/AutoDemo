"""Debug renders for task 6 (PIL only): the estimate drawn into the scene colour image, and a
top-down view of the fused point clouds with the registered meshes and grasps.
Optional gt = {obj: T_world_obj} (scorer only) is drawn in red."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw

from perception.pose.grasp_pose import OBJECTS, TIP, model

COL = {"plate": (255, 200, 0), "bowl": (0, 220, 255), "bin": (60, 255, 60), "cup": (255, 80, 255)}
RED = (255, 40, 40)


def _proj(cam, Pw):
    T = np.linalg.inv(cam["T_world_color"])
    P = Pw @ T[:3, :3].T + T[:3, 3]
    K = cam["Kc"]
    ok = P[:, 2] > 0.05
    uv = np.full((len(P), 2), -1e6)
    uv[ok] = np.column_stack([K[0, 0] * P[ok, 0] / P[ok, 2] + K[0, 2], K[1, 1] * P[ok, 1] / P[ok, 2] + K[1, 2]])
    return uv


def _model_pts(obj, T, n=1500):
    p = model(obj).pts
    p = p[:: max(1, len(p) // n)]
    return p @ T[:3, :3].T + T[:3, 3]


def _grasp_lines(Tg, L=0.05):
    """TCP axes (x closing red-ish, z approach blue) and the two fingertips."""
    o = Tg[:3, 3]
    tip = o + Tg[:3, 2] * TIP
    return [(o, o + Tg[:3, 0] * L, (255, 80, 80)), (o, o + Tg[:3, 1] * L, (80, 255, 80)),
            (o - Tg[:3, 2] * 0.08, tip, (80, 120, 255))]


def overlay(scene, res, cam, gt=None):
    rgb = np.array(Image.open(os.path.join(scene.capture, cam, "color.png")).convert("RGB"))
    img = Image.fromarray(rgb)
    dr = ImageDraw.Draw(img)
    c = scene.views[cam]
    for obj in OBJECTS:
        r = res.get(obj)
        if gt and obj in gt:
            for u, v in _proj(c, _model_pts(obj, gt[obj], 700)):
                dr.point((u, v), fill=RED)
        if not r or not r.get("ok"):
            continue
        for u, v in _proj(c, _model_pts(obj, np.array(r["T_obj"]))):
            dr.point((u, v), fill=COL[obj])
        if obj == "bin":
            u, v = _proj(c, np.array([r["drop_point"]]))[0]
            dr.ellipse((u - 6, v - 6, u + 6, v + 6), outline=(255, 0, 255), width=3)
        else:
            for a, b, col in _grasp_lines(np.array(r["grasp"]["T"])):
                (u0, v0), (u1, v1) = _proj(c, np.array([a, b]))
                dr.line((u0, v0, u1, v1), fill=col, width=3)
        p = r["pose"]
        dr.text((8, 8 + 14 * OBJECTS.index(obj)), f"{obj}: x {p['x']:.3f} y {p['y']:.3f} yaw {p['yaw_deg']:.1f} "
                f"conf {r['confidence']:.2f}", fill=COL[obj])
    if gt:
        dr.text((8, 8 + 14 * 3), "red = ground truth (scorer only)", fill=RED)
    return img


def topdown(scene, res, gt=None, x=(0.05, 0.85), y=(-0.75, 0.35), px_per_m=1000):
    W, H = int((y[1] - y[0]) * px_per_m), int((x[1] - x[0]) * px_per_m)
    img = Image.new("RGB", (W, H), (20, 20, 24))
    dr = ImageDraw.Draw(img)

    def uv(P):          # world x up the image (away from the robot), world y to the left
        return np.column_stack([(y[1] - P[:, 1]) * px_per_m, (x[1] - P[:, 0]) * px_per_m])
    for obj in OBJECTS:
        P = scene.cloud(obj)
        if len(P):
            z = np.clip(P[:, 2] / max(P[:, 2].max(), 1e-3), 0, 1)
            for (u, v), s in zip(uv(P), z):
                k = 0.35 + 0.65 * s
                dr.point((u, v), fill=tuple(int(cc * k) for cc in COL[obj]))
    for obj in OBJECTS:
        if gt and obj in gt:
            for u, v in uv(_model_pts(obj, gt[obj], 900)):
                dr.point((u, v), fill=RED)
        r = res.get(obj)
        if not r or not r.get("ok"):
            continue
        for u, v in uv(_model_pts(obj, np.array(r["T_obj"]), 900)):
            dr.point((u, v), fill=(255, 255, 255))
        if obj == "bin":
            (u, v), = uv(np.array([r["drop_point"]]))
            dr.ellipse((u - 8, v - 8, u + 8, v + 8), outline=(255, 0, 255), width=3)
        else:
            for a, b, col in _grasp_lines(np.array(r["grasp"]["T"])):
                (u0, v0), (u1, v1) = uv(np.array([a, b]))
                dr.line((u0, v0, u1, v1), fill=col, width=3)
    dr.text((6, 6), "top view: clouds (by height), white = registered mesh, red = GT (scorer), "
                    "grasp axes x red / y green / approach blue, bin drop point magenta", fill=(230, 230, 230))
    return img


def render_all(scene, res, out_dir, gt=None, prefix=""):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for cam in scene.views:
        p = os.path.join(out_dir, f"{prefix}{cam}_grasp.png")
        overlay(scene, res, cam, gt).save(p)
        paths.append(p)
    p = os.path.join(out_dir, f"{prefix}topdown_cloud.png")
    topdown(scene, res, gt).save(p)
    return paths + [p]
