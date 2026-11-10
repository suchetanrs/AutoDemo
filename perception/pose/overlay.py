"""Overlays of posed meshes on the camera images (generic estimator output, any object): the mesh surface samples at
T_obj are z-buffered into each camera; visible ones are tinted with the model colour, plus the silhouette outline and
the instance name. -> <out>/overlay_<cam>.png"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from perception.pose import estimator as est
from perception.pose import grasp_pose as gp


def render_capture(capture, results, out, specs=None, cams=None):
    specs = specs or est.load_specs()[0]
    os.makedirs(out, exist_ok=True)
    items = [(k, r) for k, r in results.items() if not k.startswith("_") and r.get("ok")]
    paths = []
    for cam in cams or gp.capture_cams(capture):
        c = gp.load_cam(capture, cam)
        img = np.array(Image.open(os.path.join(capture, cam, "color.png")).convert("RGB")).astype(float)
        h, w = img.shape[:2]
        K, Tc = c["Kc"], np.linalg.inv(c["T_world_color"])
        Z = np.full((h, w), np.inf)
        lab = np.full((h, w), -1)
        for i, (k, r) in enumerate(items):
            mdl = est.mesh(r.get("model") or specs[r["object"]]["model"])
            T = np.array(r["T_obj"])
            P = mdl.pts @ T[:3, :3].T + T[:3, 3]
            P = P @ Tc[:3, :3].T + Tc[:3, 3]
            z = P[:, 2]
            ok = z > 0.02
            u = np.round(K[0, 0] * P[ok, 0] / z[ok] + K[0, 2]).astype(int)
            v = np.round(K[1, 1] * P[ok, 1] / z[ok] + K[1, 2]).astype(int)
            zz = z[ok]
            m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v, zz = u[m], v[m], zz[m]
            Zi = np.full((h, w), np.inf)
            np.minimum.at(Zi, (v, u), zz)
            Zi = ndimage.grey_erosion(Zi, size=3)          # close the gaps between samples
            win = Zi < Z
            Z[win], lab[win] = Zi[win], i
        draw_items = []
        for i, (k, r) in enumerate(items):
            sel = lab == i
            if not sel.any():
                continue
            col = np.array(est.mesh(r.get("model") or specs[r["object"]]["model"]).C.mean(0)) * 255
            col = np.clip(col * 0.6 + np.array([255, 0, 255]) * 0.4, 0, 255)     # tint toward magenta: visible on any colour
            img[sel] = img[sel] * 0.45 + col * 0.55
            edge = sel & ~ndimage.binary_erosion(sel, iterations=2)
            img[edge] = (255, 255, 0)
            vv, uu = np.nonzero(sel)
            draw_items.append((k, int(uu.min()), int(vv.min()), r))
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for k, u0, v0, r in draw_items:
            dr.text((u0, max(0, v0 - 12)), f"{k} {r.get('score', 0):.2f}", fill=(255, 255, 0))
        p = os.path.join(out, f"overlay_{cam}.png")
        im.save(p)
        paths.append(p)
    return paths
