"""Antipodal grasps of a parallel gripper (planning/grasps/gripper.py) on an object model mesh -> grasps .npz (CPU).

Generic: any assets/<model>/ dir (mesh = model.json "visual", convex collision pieces for penetration)
and any ParallelGripper. The ACRONYM / GraspGen data recipe without physics:
  1. sample surface points p with their face normals n; cast a ray from p along -n through the object: the exit point q
     (first hit) within the stroke is the opposite contact
  2. keep pairs inside the friction cone: the jaw axis d = (q - p)/|q - p| within atan(mu) of -n_p and of n_q
  3. the contact midpoint goes to the finger pad centre (TCP frame, gripper.pad_centre(): the object centred on the
     pads); X = d, the approach Z swept around d
     (--approaches steps, random phase per pair)
  4. reject any gripper link (fingers, base housing) colliding with the object (python-fcl) with the jaws open (max
     width) at the grasp and backed off along the approach every 1 cm up to --pre (the approach path), and closed to the
     pair width + 1 mm centred on the midpoint (the grasp)
  5. jaw width, contact centre on the pad etc. from planning/grasps/geometry.py (as grasp_metrics.py); score in 0..1 =
     0.5 antipodality (1 - worst normal angle / cone angle) + 0.3 pad centring (1 - contact centre to pad centre /
     pad half-length) + 0.2 width margin (stroke - width, saturating at --margin)
Output: T_obj_tcp / score / width / meta (planning/grasps/README.md) + contacts (N,2,3) (p, q; object frame), best 1st.

  python3 -m planning.grasps.antipodal --model_dir assets/<model> \
      --out assets/<model>/grasps/piperx_antipodal.npz [--points 250 --approaches 24 --mu 0.4]
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np
import trimesh

from planning.grasps.candidates import mesh_sha256
from planning.grasps.geometry import GraspGeometry, load_model
from planning.grasps.gripper import ParallelGripper


def antipodal_pairs(mesh, n_points, mu, max_width, rng):
    """(p, q, d, antipodality 0..1) of surface samples whose opposite surface point is within max_width, in the cone."""
    P, fi = trimesh.sample.sample_surface(mesh, n_points, seed=rng)
    N = mesh.face_normals[fi]
    loc, iray, itri = mesh.ray.intersects_location(P - 1e-5 * N, -N, multiple_hits=False)
    q = np.full_like(P, np.nan)
    nq = np.full_like(P, np.nan)
    q[iray], nq[iray] = loc, mesh.face_normals[itri]
    w = np.linalg.norm(q - P, axis=1)
    ok = np.isfinite(w) & (w > 1e-3) & (w <= max_width)
    P, q, N, nq, w = P[ok], q[ok], N[ok], nq[ok], w[ok]
    d = (q - P) / w[:, None]
    cone = math.atan(mu)
    worst = np.maximum(np.arccos(np.clip(-(N * d).sum(1), -1, 1)), np.arccos(np.clip((nq * d).sum(1), -1, 1)))
    keep = worst <= cone
    return P[keep], q[keep], d[keep], 1.0 - worst[keep] / cone


def frames(d, n, phase=0.0):
    """n rotations per jaw axis d: X = d, Z (approach) swept around d in 2 pi / n steps from `phase`."""
    a = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    out = []
    for t in phase + np.arange(n) * 2 * math.pi / n:
        z = math.cos(t) * a + math.sin(t) * b
        out.append(np.column_stack([d, np.cross(z, d), z]))
    return out


def sample(model_dir, gripper=None, n_points=250, n_approach=24, mu=0.4, margin=0.010, pre=0.06, seed=0, depths=(0.0,),
           log=print):
    g = gripper or ParallelGripper()
    mesh, meta, pieces = load_model(model_dir)
    geo = GraspGeometry(g, mesh, pieces, seed=seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    P, Q, D, anti = antipodal_pairs(mesh, n_points, mu, g.max_width - 0.001, rng)
    log(f"{len(P)} antipodal pairs of {n_points} samples ({time.time() - t0:.1f} s)")
    pc = g.pad_centre()
    backs = [np.eye(4)]
    for s in np.arange(0.01, pre + 1e-9, 0.01):
        backs.append(np.eye(4))
        backs[-1][2, 3] = -s
    half_pad = 0.5 * (g.pad["z"][1] - g.pad["z"][0]) if g.pad is not None else 0.017
    rows = []
    n_tested = n_open = n_closed = 0
    for p, q, d, s_anti in zip(P, Q, D, anti):
        c, w_pair = 0.5 * (p + q), float(np.linalg.norm(q - p))
        for R, dz in itertools.product(frames(d, n_approach, rng.uniform(0, 2 * math.pi / n_approach)), depths):
            T = np.eye(4)                                   # random phase per pair; dz: contact dz toward the tips
            T[:3, :3], T[:3, 3] = R, c - R @ pc - dz * R[:, 2]
            n_tested += 1
            if any(any(geo.collisions(T @ back, g.max_width)[0].values()) for back in backs):   # open-jaw approach
                n_open += 1
                continue
            j = geo.jaw(T)
            if j["width"] is None or j["width"] > g.max_width:
                continue
            # closed on the pair (0.5 mm per finger) at the jaw gap: a flat pad on a curved wall touches before the pair
            hit, _ = geo.collisions(T, min(g.max_width, max(w_pair, j["width"]) + 0.001))
            if any(hit.values()):
                n_closed += 1
                continue
            s_pad = max(0.0, 1.0 - j["pad_dist"] / half_pad)
            s_w = min(1.0, (g.max_width - j["width"]) / margin)
            rows.append((T, 0.5 * s_anti + 0.3 * s_pad + 0.2 * s_w, j["width"], p, q))
    log(f"{n_tested} poses: {n_open} hit at open jaws, {n_closed} hit closed, {len(rows)} grasps "
        f"({time.time() - t0:.1f} s)")
    rows.sort(key=lambda r: -r[1])
    T = np.array([r[0] for r in rows]).reshape(-1, 4, 4)
    out = dict(T_obj_tcp=T.astype(np.float32), score=np.array([r[1] for r in rows], np.float32),
               width=np.array([r[2] for r in rows], np.float32),
               contacts=np.array([[r[3], r[4]] for r in rows], np.float32).reshape(-1, 2, 3))
    out["meta"] = json.dumps(dict(
        method="antipodal", sampler="planning/grasps/antipodal.py (trimesh rays + python-fcl, no learning)",
        gripper=g.name, max_width=g.max_width, mesh=os.path.join(model_dir, meta["visual"]),
        mesh_sha256=mesh_sha256(os.path.join(model_dir, meta["visual"])), points=n_points,
        approaches=n_approach, depths=list(depths), mu=mu, margin=margin, pre=pre, seed=seed, pairs=int(len(P)), poses=n_tested,
        hit_open=n_open, hit_closed=n_closed, seconds=round(time.time() - t0, 1),
        score="0.5 antipodality + 0.3 pad centring + 0.2 width margin",
        width="jaw gap at contact [m], planning/grasps/geometry.py", contacts="(p, q) object frame"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", type=int, default=250, help="surface samples")
    ap.add_argument("--approaches", type=int, default=24, help="approach directions around each jaw axis")
    ap.add_argument("--mu", type=float, default=0.4, help="friction coefficient (cone half-angle atan(mu))")
    ap.add_argument("--margin", type=float, default=0.010, help="width margin to the stroke that scores full [m]")
    ap.add_argument("--pre", type=float, default=0.06, help="open-jaw approach path checked this far back [m]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depths", default="0", help="contact this far from the pad centre toward the tips, tried per "
                    "approach [m, comma list]: shallow features (rims, dividers) need the tips clear of the floor")
    a = ap.parse_args()
    out = sample(a.model_dir, None, a.points, a.approaches, a.mu, a.margin, a.pre, a.seed,
                 [float(v) for v in a.depths.split(",")])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"{len(out['score'])} grasps, score {out['score'].min() if len(out['score']) else 0:.3f}.."
          f"{out['score'].max() if len(out['score']) else 0:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
