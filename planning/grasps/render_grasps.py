"""MP4 of an object mesh alone, turning, with the gripper drawn at the top-N grasps of one or more grasps .npz files (best-scoring, mutually distinct)
(side by side, one panel each), coloured by score (legend). Headless (pyrender + EGL: PYOPENGL_PLATFORM=egl).

  PYOPENGL_PLATFORM=egl python3 -m planning.grasps.render_grasps --model_dir perception/object_models/vial \
      --grasps A.npz [B.npz ...] [--labels A,B] [--top 12] [--seconds 12] --out vial_grasps.mp4
  only grasps matching a grasp_metrics.py feature expression (features .npz per grasps file, same order):
      ... --features FA.npz FB.npz --where "(region=='cap') & (elev_deg<=75)"

The jaws of each drawn gripper are at that grasp's width (NaN width -> open). Fingers are drawn opaque in the score
colour, the base housing translucent. Object colours from model.json ("visuals" parts or "colour_rgb").
"""
import argparse
import json
import math
import os

import numpy as np
import trimesh

from planning.grasps.gripper import ParallelGripper


def object_meshes(model_dir):
    meta = json.load(open(os.path.join(model_dir, "model.json")))
    parts = meta.get("visuals") or [{"mesh": meta["visual"], "colour_rgb": meta.get("colour_rgb", [0.7, 0.7, 0.7])}]
    out = []
    for p in parts:
        m = trimesh.load(os.path.join(model_dir, p["mesh"]), force="mesh")
        alpha = 1.0 - float(p.get("transparency", 0.0)) * 0.6
        out.append((m, list(p.get("colour_rgb", [0.7, 0.7, 0.7])) + [alpha]))
    return out, meta


def legend(width, height, cmap, lo, hi, title, sub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.08, 0.06, 0.03, 0.34])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, cax=ax)
    cb.set_label("score", fontsize=11)
    fig.text(0.03, 0.96, title, fontsize=14, weight="bold", va="top")
    fig.text(0.03, 0.91, sub, fontsize=10, va="top")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--grasps", nargs="+", required=True)
    ap.add_argument("--labels", default="", help="panel titles separated by '|'")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--distinct", default="0.015,30", help="skip grasps within D m and A deg of a drawn better one "
                                                            "('0,0' = plain top-N)")
    ap.add_argument("--score_range", default="", help="lo,hi of the colour scale (default: the drawn grasps')")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="720x720", help="per panel WxH")
    ap.add_argument("--elev", type=float, default=20.0, help="camera elevation [deg]")
    ap.add_argument("--dist", type=float, default=0.0, help="camera distance [m] (0 = fit)")
    ap.add_argument("--cmap", default="plasma")
    ap.add_argument("--features", nargs="*", default=[], help="grasp_metrics.py --features .npz per --grasps file")
    ap.add_argument("--where", default="", help="numpy expression over the feature names: draw only matching grasps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import imageio.v2 as imageio
    import matplotlib
    import pyrender

    W, H = (int(v) for v in a.size.split("x"))
    objs, meta = object_meshes(a.model_dir)
    labels = a.labels.split("|") if a.labels else [os.path.splitext(os.path.basename(p))[0] for p in a.grasps]
    g = ParallelGripper()
    cmap = matplotlib.colormaps[a.cmap]
    centre = np.mean([m.bounds.mean(0) for m, _ in objs], axis=0)
    panels = []
    for n, (path, lab) in enumerate(zip(a.grasps, labels)):
        d = np.load(path)
        T, S = d["T_obj_tcp"].astype(float), d["score"].astype(float)
        sel = np.ones(len(S), bool)
        if a.where:
            sel = np.asarray(eval(a.where, {"__builtins__": {}}, dict(np.load(a.features[n]), np=np)), bool)
        Wd = d["width"].astype(float) if "width" in d else np.full(len(S), g.max_width)
        dp, da = (float(v) for v in a.distinct.split(","))
        o = []
        for i in np.argsort(-S):
            if not sel[i]:
                continue
            if len(o) >= a.top:
                break
            if any(np.linalg.norm(T[i][:3, 3] - T[k][:3, 3]) <= dp and T[i][:3, 2] @ T[k][:3, 2] >= math.cos(math.radians(da))
                   for k in o):
                continue
            o.append(i)
        if not o:
            raise SystemExit(f"{path}: no grasp matches --where")
        o = np.array(o)
        lo, hi = float(S[o].min()), float(S[o].max())
        if a.score_range:
            lo, hi = (float(v) for v in a.score_range.split(","))
        if hi - lo < 1e-6:
            lo, hi = lo - 0.01, hi + 0.01
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.35, 0.35, 0.35])
        for m, c in objs:
            mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=c, metallicFactor=0.0, roughnessFactor=0.6,
                                                     alphaMode="BLEND" if c[3] < 1 else "OPAQUE")
            scene.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
        reach = 0.0
        for i in o[::-1]:                     # best drawn last
            w = Wd[i] if np.isfinite(Wd[i]) else g.max_width
            col = list(cmap((S[i] - lo) / (hi - lo))[:3])
            for ln, (V, F) in g.meshes(min(w, g.max_width)).items():
                Vt = V @ T[i][:3, :3].T + T[i][:3, 3]
                reach = max(reach, float(np.linalg.norm(Vt - centre, axis=1).max()))
                fing = ln != g.base
                mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=col + [1.0 if fing else 0.25], metallicFactor=0.0,
                                                         roughnessFactor=0.7, alphaMode="OPAQUE" if fing else "BLEND")
                scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(Vt, F, process=False), material=mat, smooth=False))
        sub = (f"best {len(o)} of {int(sel.sum())} grasps" + (" matching" if a.where else "") +
               (f" (>= {dp * 1000:g} mm / {da:g} deg apart)" if dp > 0 else "") +
               f"\nscore {S[o].min():.3f}..{S[o].max():.3f}; PiperX jaws at each grasp's width")
        panels.append(dict(scene=scene, legend=legend(W, H, cmap, lo, hi, lab, sub), reach=reach))
    dist = a.dist or 1.15 * max(p["reach"] for p in panels) / math.tan(math.radians(22.5))
    dist = min(dist, 1.2)
    r = pyrender.OffscreenRenderer(W, H)
    cam = pyrender.PerspectiveCamera(yfov=math.radians(45), aspectRatio=W / H)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    nfr = int(a.seconds * a.fps)
    writer = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, macro_block_size=8)
    el = math.radians(a.elev)
    for k in range(nfr):
        az = 2 * math.pi * k / nfr
        eye = centre + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        z = eye - centre
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        P = np.eye(4)
        P[:3, :3] = np.column_stack([x, y, z])
        P[:3, 3] = eye
        tiles = []
        for p in panels:
            nc = p["scene"].add(cam, pose=P)
            nl = p["scene"].add(light, pose=P)
            col, _ = r.render(p["scene"], flags=pyrender.RenderFlags.RGBA)
            p["scene"].remove_node(nc)
            p["scene"].remove_node(nl)
            img = col[..., :3].astype(float)
            L = p["legend"].astype(float)
            al = L[..., 3:4] / 255.0
            img = img * (1 - al) + L[..., :3] * al
            tiles.append(img.astype(np.uint8))
        writer.append_data(np.concatenate(tiles, axis=1))
    writer.close()
    print(f"{nfr} frames, {len(panels)} panel(s) -> {a.out}")


if __name__ == "__main__":
    main()
