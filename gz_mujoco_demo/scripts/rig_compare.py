#!/usr/bin/env python3
"""Side-by-side sheet of real rig camera screenshots and sim frames (host python, PIL).

One row per camera: real screenshot | sim RGB | sim depth (false colour).
  rig_compare.py --sim output/piperx_rig/frames --out cmp.png \
      --real cam_335lg=a.png --real cam_305g=b.png --real cam_305g_b=c.png [--real extra=d.png ...]
Real screenshots are webrtc page grabs (UI around the video), shown as they are.
Unknown camera names in --real go in an extra row "other real views".
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

CAMS = [("cam_335lg", "scene cam_335lg (Gemini 335Lg)"),
        ("cam_305g", "left wrist cam_305g (URDF mapping)"),
        ("cam_305g_b", "right wrist cam_305g_b (URDF mapping)")]
W, H, PAD, TXT = 640, 360, 8, 22


def tile(path, label):
    im = Image.new("RGB", (W, H + TXT), (30, 30, 30))
    if path and os.path.exists(path):
        src = Image.open(path).convert("RGB")
        src.thumbnail((W, H))
        im.paste(src, ((W - src.width) // 2, TXT + (H - src.height) // 2))
    else:
        label += " (missing)"
    d = ImageDraw.Draw(im)
    d.text((6, 4), label, fill=(240, 240, 240), font=ImageFont.load_default())
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", action="append", default=[], help="cam=path")
    a = ap.parse_args()
    real = {}
    extra = []
    for r in a.real:
        k, p = r.split("=", 1)
        (real.setdefault(k, p) if k in dict(CAMS) else extra.append((k, p)))
    rows = []
    for cam, title in CAMS:
        rows.append([tile(real.get(cam), f"REAL {title}"),
                     tile(os.path.join(a.sim, f"{cam}_color.png"), f"SIM {cam} RGB"),
                     tile(os.path.join(a.sim, f"{cam}_depth_vis.png"), f"SIM {cam} depth")])
    seg = os.path.join(a.sim, "cam_335lg_segmentation_colored_map.png")
    for i in range(0, len(extra), 3):
        rows.append([tile(p, f"REAL {k}") for k, p in extra[i:i + 3]])
    if os.path.exists(seg):
        rows[0].append(tile(seg, "SIM cam_335lg segmentation (scorers only)"))
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGB", (cols * (W + PAD) + PAD, len(rows) * (H + TXT + PAD) + PAD), (12, 12, 12))
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            sheet.paste(t, (PAD + j * (W + PAD), PAD + i * (H + TXT + PAD)))
    sheet.save(a.out)
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
