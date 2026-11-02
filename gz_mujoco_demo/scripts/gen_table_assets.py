#!/usr/bin/env python3
"""Procedural meshes of the three table-cleaning objects on the real rig (task 4):

  plate  beige 3-compartment plate (moulded fibre look), 25 x 20 x 2.2 cm
  bowl   pink PP bowl, 21 cm across the rim, 8.5 cm deep
  bin    dark navy open storage bin, 45 x 35 x 27 cm (sits at the back right)

Dimensions are estimates from the 2026-11-02 rig screenshots (SCOPING.md); masses are
typical for such items (see MASS). Writes, per object, to object_models/<name>/:

  <name>.obj            visual mesh (watertight, metres, origin = bottom centre, z up)
  collision/<name>_cNN.obj  convex pieces, one file each (gz-physics#1162: collisions
                        must not share a mesh file). Exact by construction: thin walls are
                        lofted rings, cut into azimuth segments whose hulls are convex,
                        so no CoACD/V-HACD approximation is needed.
  model.json            dimensions, mass, centre of mass, inertia, colour, frame notes

These are the "known object models" for later tasks (they would exist for the real
objects too). Deterministic: re-running gives byte-identical files.

  gen_table_assets.py [--out object_models]
"""
import argparse
import json
import math
import pathlib

import numpy as np
import trimesh

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Real-object estimates. Plate: bagasse/fibre 3-compartment plates of this size weigh
# 30-80 g (melamine ones ~250 g; the screenshots look like fibre). Bowl: thin PP bowl
# ~2.5 mm wall. Bin: PP storage box ~45x35x27 cm.
MASS = {"plate": 0.07, "bowl": 0.13, "bin": 1.4}
COLOUR = {"plate": (0.80, 0.77, 0.66), "bowl": (0.98, 0.16, 0.56), "bin": (0.06, 0.09, 0.30)}


def rounded_rect(hx, hy, r, n_corner=5):
    """Closed loop (N x 2) of a rounded rectangle, counter-clockwise, starting on +x side."""
    r = max(min(r, hx, hy), 1e-4)
    pts = []
    for cx, cy, a0 in ((hx - r, hy - r, 0), (-hx + r, hy - r, 90), (-hx + r, -hy + r, 180),
                       (hx - r, -hy + r, 270)):
        for k in range(n_corner):
            a = math.radians(a0 + 90 * k / (n_corner - 1))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)


def circle(r, n):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def loop3(xy, z):
    return np.column_stack([xy, np.full(len(xy), z)])


def loft(loops, cap_first=False, cap_last=False, closed=False):
    """Mesh through rings of equal length (each N x 3, cyclic); consecutive rings joined
    by quads. closed: the last ring joins the first (a torus-like closed wall)."""
    n = len(loops[0])
    V = np.vstack(loops)
    F = []
    pairs = list(zip(range(len(loops) - 1), range(1, len(loops))))
    if closed:
        pairs.append((len(loops) - 1, 0))
    for a, b in pairs:
        for i in range(n):
            j = (i + 1) % n
            F += [[a * n + i, a * n + j, b * n + j], [a * n + i, b * n + j, b * n + i]]
    for idx, cap, s in ((0, cap_first, 1), (len(loops) - 1, cap_last, -1)):
        if cap:
            c = len(V)
            V = np.vstack([V, loops[idx].mean(axis=0)])
            F += [[c, idx * n + (i + 1) % n, idx * n + i][::s] for i in range(n)]
    m = trimesh.Trimesh(V, np.array(F), process=True)
    if m.volume < 0:                      # consistent winding by construction; outward
        m.invert()
    return m


def segment_pieces(loops):
    """Convex pieces of a closed wall: hull of segment i..i+1 over all wall rings."""
    n = len(loops[0])
    return [trimesh.convex.convex_hull(np.vstack([L[[i, (i + 1) % n]] for L in loops]))
            for i in range(n)]


def prism(xy, z0, z1):
    return trimesh.convex.convex_hull(np.vstack([loop3(xy, z0), loop3(xy, z1)]))


def offset_rr(hx, hy, r, d, n_corner):
    return rounded_rect(hx + d, hy + d, r + d, n_corner)


# --- objects -----------------------------------------------------------------
def make_plate():
    L, W, H = 0.25, 0.20, 0.022           # outer top extent, rim height
    t, tf, draft = 0.003, 0.003, 0.005    # wall, floor thickness, inward draft at the foot
    r = 0.03
    nc = 5
    ob = offset_rr(L / 2 - draft, W / 2 - draft, r, 0, nc)           # outer foot
    ot = offset_rr(L / 2, W / 2, r, 0, nc)                           # outer top
    it = offset_rr(L / 2 - t, W / 2 - t, r, -t, nc)                  # inner top
    ib = offset_rr(L / 2 - draft - t, W / 2 - draft - t, r, -t, nc)  # inner foot
    wall_loops = [loop3(ob, 0.0), loop3(ot, H), loop3(it, H), loop3(ib, tf)]
    pieces = segment_pieces(wall_loops)
    pieces.insert(0, prism(ob, 0.0, tf))                             # floor
    # dividers: one along the long axis (big compartment at -y), one across the +y half
    hd, td = 0.018, 0.003
    ya = 0.015
    pieces.append(trimesh.creation.box((L - 2 * draft - 2 * t, td, hd),
                                       trimesh.transformations.translation_matrix((0, ya, hd / 2))))
    yb0, yb1 = ya, W / 2 - draft - t
    pieces.append(trimesh.creation.box((td, yb1 - yb0, hd), trimesh.transformations.translation_matrix(
        (0, (yb0 + yb1) / 2, hd / 2))))
    visual = trimesh.util.concatenate([loft(wall_loops, closed=True), pieces[0], pieces[-2], pieces[-1]])
    meta = dict(size=[L, W, H], wall=t, floor=tf, rim_height=H, corner_radius=r, foot_inset=draft,
                dividers=dict(long=dict(y=ya, height=hd, thickness=td),
                              short=dict(x=0.0, y=[yb0, yb1], height=hd, thickness=td)),
                compartments="big one at local y < 0.015 (front when yaw = -90 deg in the "
                             "world), two small ones at y > 0.015 split at x = 0",
                material="moulded fibre (bagasse) look")
    return visual, pieces, meta


def make_bowl():
    R_top, R_bot, H = 0.105, 0.065, 0.085   # outer radius at the rim / at the foot, depth
    t, tb, lip_w, lip_h = 0.0025, 0.003, 0.004, 0.004
    n = 24
    c = lambda rr: circle(rr, n)            # noqa: E731
    slope = (R_top - R_bot) / H
    wall_loops = [loop3(c(R_bot), 0.0),                               # outer foot
                  loop3(c(R_top - slope * lip_h), H - lip_h),         # outer, under the lip
                  loop3(c(R_top + lip_w), H - lip_h),                 # lip
                  loop3(c(R_top + lip_w), H),
                  loop3(c(R_top - t), H),                             # inner rim
                  loop3(c(R_bot - t + slope * tb), tb)]               # inner foot
    pieces = [prism(c(R_bot), 0.0, tb)] + segment_pieces(wall_loops)
    visual = loft(wall_loops[::-1], cap_first=True, cap_last=True)
    meta = dict(size=[2 * (R_top + lip_w), 2 * (R_top + lip_w), H], rim_outer_radius=R_top,
                foot_radius=R_bot, depth=H, wall=t, floor=tb, lip=[lip_w, lip_h],
                wall_angle_from_vertical_deg=round(math.degrees(math.atan(slope)), 2),
                material="polypropylene")
    return visual, pieces, meta


def make_bin():
    Lt, Wt, H = 0.45, 0.35, 0.27            # outer top (under the lip), height
    Lb, Wb = 0.41, 0.31                     # outer foot
    t, tb, r, lip_w, lip_h = 0.004, 0.005, 0.03, 0.008, 0.012
    nc = 4

    def rr(hx, hy, d):
        return offset_rr(hx, hy, r, d, nc)
    wall_loops = [loop3(rr(Lb / 2, Wb / 2, 0), 0.0),
                  loop3(rr(Lt / 2, Wt / 2, 0), H - lip_h),
                  loop3(rr(Lt / 2, Wt / 2, lip_w), H - lip_h),
                  loop3(rr(Lt / 2, Wt / 2, lip_w), H),
                  loop3(rr(Lt / 2, Wt / 2, -t), H),
                  loop3(rr(Lb / 2, Wb / 2, -t), tb)]
    pieces = [prism(rr(Lb / 2, Wb / 2, 0), 0.0, tb)] + segment_pieces(wall_loops)
    visual = loft(wall_loops[::-1], cap_first=True, cap_last=True)
    meta = dict(size=[Lt + 2 * lip_w, Wt + 2 * lip_w, H], outer_top=[Lt, Wt], outer_foot=[Lb, Wb],
                inner_top=[Lt - 2 * t, Wt - 2 * t], rim_height=H, wall=t, floor=tb,
                lip=[lip_w, lip_h], corner_radius=r, material="polypropylene")
    return visual, pieces, meta


def write_obj(path, m, normals):
    m = m.copy()
    lines = [f"# {path.name}: generated by scripts/gen_table_assets.py (metres)\n"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in m.vertices]
    if normals:
        lines += [f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in m.vertex_normals]
        lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}\n" for a, b, c in m.faces]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in m.faces]
    path.write_text("".join(lines))


def build(name, out):
    visual, pieces, meta = {"plate": make_plate, "bowl": make_bowl, "bin": make_bin}[name]()
    d = out / name
    (d / "collision").mkdir(parents=True, exist_ok=True)
    for old in (d / "collision").glob("*.obj"):
        old.unlink()
    write_obj(d / f"{name}.obj", visual, normals=True)
    for i, p in enumerate(pieces):
        write_obj(d / "collision" / f"{name}_c{i:02d}.obj", p, normals=False)
    # mass properties from the convex pieces (overlaps at segment joints are tiny)
    vol = sum(p.volume for p in pieces)
    rho = MASS[name] / vol
    com = sum(p.volume * p.center_mass for p in pieces) / vol
    I = np.zeros((3, 3))
    for p in pieces:
        p.density = rho
        r = p.center_mass - com
        I += p.moment_inertia + p.mass * (r @ r * np.eye(3) - np.outer(r, r))
    lo, hi = visual.bounds
    meta = dict(name=name, generator="scripts/gen_table_assets.py",
                frame="origin at the centre of the bottom face, z up, metres",
                mass=MASS[name], density_effective=round(rho, 2),
                com=[round(v, 6) for v in com],
                inertia=dict(ixx=I[0, 0], iyy=I[1, 1], izz=I[2, 2], ixy=I[0, 1], ixz=I[0, 2], iyz=I[1, 2]),
                bbox_min=[round(v, 5) for v in lo], bbox_max=[round(v, 5) for v in hi],
                colour_rgb=list(COLOUR[name]), visual=f"{name}.obj",
                visual_watertight=bool(visual.is_watertight),
                collision=[f"collision/{name}_c{i:02d}.obj" for i in range(len(pieces))],
                **meta)
    meta["inertia"] = {k: (0.0 if abs(v) < 1e-12 else float(f"{v:.6g}")) for k, v in meta["inertia"].items()}
    (d / "model.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "object_models"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    for name in ("plate", "bowl", "bin"):
        m = build(name, out)
        print(f"{name}: bbox {np.round(np.subtract(m['bbox_max'], m['bbox_min']), 3)} m, "
              f"{m['mass']} kg, {len(m['collision'])} convex pieces, watertight visual {m['visual_watertight']}")


if __name__ == "__main__":
    main()
