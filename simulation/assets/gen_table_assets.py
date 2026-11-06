#!/usr/bin/env python3
"""Procedural meshes of the table-cleaning objects on the real rig (task 4):

  plate  beige 3-compartment plate (moulded fibre look), 21 x 21 x 2.1 cm
  bowl   pink PP bowl, 22.2 cm across the rim (lip), 7.3 cm deep, wall 18 deg from vertical
  bin    dark navy open tub, 57 x 40 cm at the lip, opening 55 x 35.4 cm, 31.3 cm to the rim
  cup    red plastic (party) cup, 8.6 cm across the rim, 9.5 cm tall (task S: the red cup in
         screenshot 2026-11-02 22-24-46; may stand on the plate)
  vial   50 mL Falcon-style tube (task D): clear body 29 mm x 102 mm, dark-blue screw cap 35 mm x 13 mm
  rack   yellow foam 2x2 tube rack, 110 x 110 x 80 mm, 33 mm holes at 55 mm pitch, 5 mm floor (static)
  dish   square beige paper dish, 145 x 145 x 18 mm (static)
  tray   black tray, 400 x 440 x 15 mm, 4 mm floor (static)

Vial-task sizes: the 2026-11-05 rig captures (tools/fixtures/real/vials_cap1, cap4; VIALS_FEASIBILITY.md).
Plate, bowl and bin dimensions: real_rig/description/measured.yaml (depth fits of the real objects,
2026-11-03/04); the cup's are estimates from the 2026-11-02 screenshots. Masses are typical for
such items (see MASS). Writes, per object, to perception/object_models/<name>/:

  <name>.obj            visual mesh (watertight, metres, origin = bottom centre, z up)
  collision/<name>_cNN.obj  convex pieces, one file each (gz-physics#1162: collisions
                        must not share a mesh file). Exact by construction: thin walls are
                        lofted rings, cut into azimuth segments whose hulls are convex,
                        so no CoACD/V-HACD approximation is needed.
  model.json            dimensions, mass, centre of mass, inertia, colour, frame notes

These are the "known object models" for later tasks (they would exist for the real
objects too). Deterministic: re-running gives byte-identical files.

  gen_table_assets.py [--out perception/object_models] [--objects plate,bowl,...]
"""
import argparse
import json
import math
import pathlib

import numpy as np
import trimesh
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
MEASURED = yaml.safe_load((ROOT / "real_rig" / "description" / "measured.yaml").read_text())["objects"]

# Real-object estimates. Plate: bagasse/fibre 3-compartment plates of this size weigh
# 30-80 g (melamine ones ~250 g; the screenshots look like fibre). Bowl: thin PP bowl
# ~2.5 mm wall. Bin: PP storage box ~45x35x27 cm.
# Cup: 120 g, a heavy reusable tumbler rather than a 10-15 g party cup: light objects get very soft
# contacts in the MuJoCo plugin and at 40 g / 3 mm wall a closing finger sank into the wall and hooked
# the cup (task S dev run 1; BRIEF T4).
# Vial: 60 g = a 50 mL tube holding ~45 mL of water (an empty 13 g tube gets very soft contacts, see the cup).
# Rack, dish and tray are static in the sim (masses only for model.json).
MASS = {"plate": 0.07, "bowl": 0.13, "bin": 1.4, "cup": 0.12, "vial": 0.06, "rack": 0.08, "dish": 0.01, "tray": 0.5}
COLOUR = {"plate": (0.80, 0.77, 0.66), "bowl": (0.98, 0.16, 0.56), "bin": (0.06, 0.09, 0.30),
          "cup": (0.78, 0.07, 0.09), "vial": (0.85, 0.88, 0.90), "rack": (0.98, 0.84, 0.12),
          "dish": (0.88, 0.84, 0.72), "tray": (0.07, 0.07, 0.08)}
VIAL_CAP = (0.04, 0.10, 0.62)


def rounded_rect(hx, hy, r, n_corner=5, n_side=(0, 0)):
    """Closed loop (N x 2) of a rounded rectangle, counter-clockwise, starting on +x side.
    n_side: extra points inside the (x-parallel, y-parallel) straight sides."""
    r = max(min(r, hx, hy), 1e-4)
    pts = []
    corners = ((hx - r, hy - r, 0), (-hx + r, hy - r, 90), (-hx + r, -hy + r, 180), (hx - r, -hy + r, 270))
    for c, (cx, cy, a0) in enumerate(corners):
        for k in range(n_corner):
            a = math.radians(a0 + 90 * k / (n_corner - 1))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        nx, ny, _ = corners[(c + 1) % 4]
        a = math.radians(a0 + 90)
        p0 = np.array(pts[-1])
        p1 = np.array((nx + r * math.cos(a), ny + r * math.sin(a)))
        m = n_side[0] if c % 2 == 0 else n_side[1]
        pts += [tuple(p0 + (p1 - p0) * (k + 1) / (m + 1)) for k in range(m)]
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


def banded_pieces(ob, ot, it, ib, n_bands):
    """Wall between outer (foot ob -> top ot) and inner (foot ib -> top it) rings, cut into
    n_bands height bands x azimuth segments. MuJoCo makes ONE contact per convex pair, so a
    finger pad needs several pieces (along and up the wall) under it to resist a moment."""
    out = []
    for b in range(n_bands):
        f0, f1 = b / n_bands, (b + 1) / n_bands
        o0, o1 = ob + (ot - ob) * f0, ob + (ot - ob) * f1
        i0, i1 = ib + (it - ib) * f0, ib + (it - ib) * f1
        out += segment_pieces([o0, o1, i1, i0])
    return out


def box_between(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return trimesh.creation.box(hi - lo, trimesh.transformations.translation_matrix((lo + hi) / 2))


def prism(xy, z0, z1):
    return trimesh.convex.convex_hull(np.vstack([loop3(xy, z0), loop3(xy, z1)]))


def offset_rr(hx, hy, r, d, n_corner, n_side=(0, 0)):
    return rounded_rect(hx + d, hy + d, r + d, n_corner, n_side)


# --- objects -----------------------------------------------------------------
def make_plate():
    (L, W), H = MEASURED["plate"]["size"], MEASURED["plate"]["height"]   # outer top extent, rim height
    t, tf, draft = 0.003, 0.003, 0.005    # wall, floor thickness, inward draft at the foot
    r = 0.03
    nc = 5
    ns = (int((L - 2 * r) / 0.02), int((W - 2 * r) / 0.02))        # ~2 cm pieces on the sides
    ob = offset_rr(L / 2 - draft, W / 2 - draft, r, 0, nc, ns)           # outer foot
    ot = offset_rr(L / 2, W / 2, r, 0, nc, ns)                           # outer top
    it = offset_rr(L / 2 - t, W / 2 - t, r, -t, nc, ns)                  # inner top
    ib = offset_rr(L / 2 - draft - t, W / 2 - draft - t, r, -t, nc, ns)  # inner foot
    wall_loops = [loop3(ob, 0.0), loop3(ot, H), loop3(it, H), loop3(ib, tf)]
    pieces = banded_pieces(*wall_loops, n_bands=2)
    pieces.insert(0, prism(ob, 0.0, tf))                             # floor
    # dividers: one along the long axis (big compartment at -y), one across the +y half
    hd, td = 0.018, 0.006                # dividers: moulded ridges, 6 mm wide
    ya = 0.015
    yb0, yb1 = ya, W / 2 - draft - t
    xa = L / 2 - draft - t
    div_a = box_between((-xa, ya - td / 2, 0), (xa, ya + td / 2, hd))
    div_b = box_between((-td / 2, yb0, 0), (td / 2, yb1, hd))
    # collision: the dividers in ~2 cm x half-height blocks (one MuJoCo contact per pair; the
    # divider is the plate's grasp edge, several contacts per pad resist twisting). 1 cm blocks
    # overflowed MuJoCo's arena (mj_stackAlloc, ncon 331) with this plugin's default memory.
    na, nb = int(round(2 * xa / 0.02)), max(1, int(round((yb1 - yb0) / 0.02)))
    for k in range(na):
        for z0, z1 in ((0, hd / 2), (hd / 2, hd)):
            x0 = -xa + 2 * xa * k / na
            pieces.append(box_between((x0, ya - td / 2, z0), (x0 + 2 * xa / na, ya + td / 2, z1)))
    for k in range(nb):
        for z0, z1 in ((0, hd / 2), (hd / 2, hd)):
            y0 = yb0 + (yb1 - yb0) * k / nb
            pieces.append(box_between((-td / 2, y0, z0), (td / 2, y0 + (yb1 - yb0) / nb, z1)))
    visual = trimesh.util.concatenate([loft(wall_loops, closed=True), pieces[0], div_a, div_b])
    meta = dict(size=[L, W, H], wall=t, floor=tf, rim_height=H, corner_radius=r, foot_inset=draft,
                dividers=dict(long=dict(y=ya, height=hd, thickness=td),
                              short=dict(x=0.0, y=[yb0, yb1], height=hd, thickness=td)),
                compartments="big one at local y < 0.015 (front when yaw = -90 deg in the "
                             "world), two small ones at y > 0.015 split at x = 0",
                material="moulded fibre (bagasse) look")
    return visual, pieces, meta


def make_bowl():
    m = MEASURED["bowl"]
    t, tb, lip_w, lip_h = 0.0025, 0.003, 0.004, 0.004
    H = m["height"]
    R_top = m["rim_radius_outer"] - lip_w   # outer wall radius at the rim (the fitted rim radius includes the lip)
    R_bot = R_top - H * math.tan(math.radians(m["wall_from_vertical_deg"]))   # at the foot
    n = 24
    c = lambda rr: circle(rr, n)            # noqa: E731
    slope = (R_top - R_bot) / H
    wall_loops = [loop3(c(R_bot), 0.0),                               # outer foot
                  loop3(c(R_top - slope * lip_h), H - lip_h),         # outer, under the lip
                  loop3(c(R_top + lip_w), H - lip_h),                 # lip
                  loop3(c(R_top + lip_w), H),
                  loop3(c(R_top - t), H),                             # inner rim
                  loop3(c(R_bot - t + slope * tb), tb)]               # inner foot
    W = wall_loops
    pieces = ([prism(c(R_bot), 0.0, tb)] + banded_pieces(W[0], W[1], W[4], W[5], n_bands=3)
              + segment_pieces(W[1:5]))                               # lip ring
    visual = loft(wall_loops[::-1], cap_first=True, cap_last=True)
    meta = dict(size=[2 * (R_top + lip_w), 2 * (R_top + lip_w), H], rim_outer_radius=R_top,
                foot_radius=R_bot, depth=H, wall=t, floor=tb, lip=[lip_w, lip_h],
                wall_angle_from_vertical_deg=round(math.degrees(math.atan(slope)), 2),
                material="polypropylene")
    return visual, pieces, meta


def make_cup():
    """Tapered cup like the bowl, smaller and steeper: rim pinch (one finger inside) like the bowl.
    4 mm wall (thicker than a real 1 mm party cup: thin light walls let the fingers sink in, BRIEF T4),
    cut into 24 azimuth segments x 3 height bands (one MuJoCo contact per convex pair)."""
    R_top, R_bot, H = 0.043, 0.030, 0.095
    t, tb, lip_w, lip_h = 0.004, 0.004, 0.002, 0.003
    n = 24
    c = lambda rr: circle(rr, n)            # noqa: E731
    slope = (R_top - R_bot) / H
    wall_loops = [loop3(c(R_bot), 0.0),
                  loop3(c(R_top - slope * lip_h), H - lip_h),
                  loop3(c(R_top + lip_w), H - lip_h),
                  loop3(c(R_top + lip_w), H),
                  loop3(c(R_top - t), H),
                  loop3(c(R_bot - t + slope * tb), tb)]
    W = wall_loops
    pieces = ([prism(c(R_bot), 0.0, tb)] + banded_pieces(W[0], W[1], W[4], W[5], n_bands=3)
              + segment_pieces(W[1:5]))
    visual = loft(wall_loops[::-1], cap_first=True, cap_last=True)
    meta = dict(size=[2 * (R_top + lip_w), 2 * (R_top + lip_w), H], rim_outer_radius=R_top,
                foot_radius=R_bot, depth=H, wall=t, floor=tb, lip=[lip_w, lip_h],
                wall_angle_from_vertical_deg=round(math.degrees(math.atan(slope)), 2),
                material="polypropylene (reusable party-cup look)")
    return visual, pieces, meta


def make_bin():
    m = MEASURED["bin"]
    t, tb, r, lip_h, taper = 0.004, 0.005, 0.03, 0.012, 0.02   # wall, floor, corner, lip height, foot inset/side
    (Ll, Wl), (Li, Wi), H = m["outer"], m["inner_opening"], m["height"]   # lip outline, opening, rim height
    Lt, Wt = Li + 2 * t, Wi + 2 * t          # outer wall under the lip
    Lb, Wb = Lt - 2 * taper, Wt - 2 * taper  # outer foot (taper assumed, as the old 45 x 35 bin)
    nc = 4

    def rr(hx, hy, rad):
        return rounded_rect(hx, hy, rad, nc)
    wall_loops = [loop3(rr(Lb / 2, Wb / 2, r), 0.0),
                  loop3(rr(Lt / 2, Wt / 2, r), H - lip_h),
                  loop3(rr(Ll / 2, Wl / 2, r), H - lip_h),
                  loop3(rr(Ll / 2, Wl / 2, r), H),
                  loop3(rr(Li / 2, Wi / 2, r - t), H),
                  loop3(rr(Lb / 2 - t, Wb / 2 - t, r - t), tb)]
    W = wall_loops
    # wall and lip as separate convex pieces: one hull over both would fill the wedge under the
    # (up to 19 mm wide) lip down to the tapered foot
    pieces = ([prism(rr(Lb / 2, Wb / 2, r), 0.0, tb)] + segment_pieces([W[0], W[1], W[4], W[5]])
              + segment_pieces(W[1:5]))
    visual = loft(wall_loops[::-1], cap_first=True, cap_last=True)
    meta = dict(size=[Ll, Wl, H], outer_top=[Lt, Wt], outer_foot=[Lb, Wb],
                inner_top=[Li, Wi], rim_height=H, wall=t, floor=tb,
                lip=[[round((Ll - Lt) / 2, 4), round((Wl - Wt) / 2, 4)], lip_h], corner_radius=r,
                material="polypropylene")
    return visual, pieces, meta


def make_vial():
    """50 mL Falcon-style tube standing on its base. The real tubes (cap4 wrist view) have a conical bottom and
    cannot stand on a flat dish; the sim tube has the self-standing (skirted) form of the same size, so the
    user's upright placement is physically possible (PROGRESS task D). Collision: the body in 6 height bands and the
    cap in 2 (MuJoCo: one contact per convex pair; a pad needs several pieces under it, BRIEF T4)."""
    r_body, r_cap, L_body, L = 0.0145, 0.0175, 0.102, 0.115
    n = 16
    bands = (0.0, 0.02, 0.04, 0.055, 0.07, 0.085, L_body)
    pieces = [prism(circle(r_body, n), z0, z1) for z0, z1 in zip(bands[:-1], bands[1:])]
    pieces += [prism(circle(r_cap, n), L_body, 0.1085), prism(circle(r_cap, n), 0.1085, L)]
    body = prism(circle(r_body, 32), 0.0, L_body)
    cap = prism(circle(r_cap, 32), L_body, L)
    visual = trimesh.util.concatenate([body, cap])
    meta = dict(size=[2 * r_cap, 2 * r_cap, L], body_radius=r_body, body_length=L_body, cap_radius=r_cap,
                cap_height=L - L_body, length=L, material="clear polypropylene body, dark-blue HDPE cap",
                visuals=[dict(mesh="vial_body.obj", colour_rgb=list(COLOUR["vial"]), transparency=0.6),
                         dict(mesh="vial_cap.obj", colour_rgb=list(VIAL_CAP))])
    return visual, pieces, meta, {"vial_body.obj": body, "vial_cap.obj": cap}


def make_rack():
    """2x2 foam rack: a 5 mm floor slab + 4 cells (55 x 55 mm square around a 33 mm round hole), each cell lofted from
    its square outline to the hole circle (16 rays, corners included) and cut into 16 convex segments."""
    S, H, pitch, r, floor = 0.11, 0.08, 0.055, 0.0165, 0.005
    n = 16
    a = np.arange(n) * 2 * math.pi / n
    holes = [(sx * pitch / 2, sy * pitch / 2) for sx in (1, -1) for sy in (1, -1)]
    pieces = [box_between((-S / 2, -S / 2, 0.0), (S / 2, S / 2, floor))]
    cells = []
    for hx, hy in holes:
        d = (pitch / 2) / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
        sq = np.column_stack([hx + d * np.cos(a), hy + d * np.sin(a)])
        ci = np.column_stack([hx + r * np.cos(a), hy + r * np.sin(a)])
        loops = [loop3(sq, floor), loop3(sq, H), loop3(ci, H), loop3(ci, floor)]
        pieces += segment_pieces(loops)
        cells.append(loft(loops, closed=True))
    visual = trimesh.util.concatenate([pieces[0]] + cells)
    meta = dict(size=[S, S, H], holes=[[round(x, 4), round(y, 4)] for x, y in holes], hole_radius=r, hole_floor=floor,
                pitch=pitch, material="yellow foam")
    return visual, pieces, meta


def make_dish():
    """Square paper dish: rounded square, walls flaring out, 2 mm floor."""
    S, H, t, tf, flare, rc = 0.145, 0.018, 0.0025, 0.002, 0.008, 0.02
    nc = 4
    ns = (int((S - 2 * rc) / 0.025), int((S - 2 * rc) / 0.025))
    ob = offset_rr(S / 2 - flare, S / 2 - flare, rc, 0, nc, ns)
    ot = offset_rr(S / 2, S / 2, rc, 0, nc, ns)
    it = offset_rr(S / 2 - t, S / 2 - t, rc, -t, nc, ns)
    ib = offset_rr(S / 2 - flare - t, S / 2 - flare - t, rc, -t, nc, ns)
    loops = [loop3(ob, 0.0), loop3(ot, H), loop3(it, H), loop3(ib, tf)]
    pieces = [prism(ob, 0.0, tf)] + segment_pieces(loops)
    visual = trimesh.util.concatenate([loft(loops, closed=True), pieces[0]])
    meta = dict(size=[S, S, H], floor=tf, wall=t, flare=flare, inner_floor=[S - 2 * (flare + t)] * 2,
                corner_radius=rc, material="moulded paper")
    return visual, pieces, meta


def make_tray():
    """Black serving tray: 4 mm floor and a 15 mm rim."""
    L, W, H, t, tf, rc = 0.40, 0.44, 0.015, 0.006, 0.004, 0.04
    nc = 5
    ns = (int((L - 2 * rc) / 0.06), int((W - 2 * rc) / 0.06))
    o = offset_rr(L / 2, W / 2, rc, 0, nc, ns)
    i = offset_rr(L / 2 - t, W / 2 - t, rc, -t, nc, ns)
    loops = [loop3(o, 0.0), loop3(o, H), loop3(i, H), loop3(i, tf)]
    pieces = [prism(o, 0.0, tf)] + segment_pieces(loops)
    visual = trimesh.util.concatenate([loft(loops, closed=True), pieces[0]])
    meta = dict(size=[L, W, H], floor=tf, wall=t, corner_radius=rc, material="black plastic")
    return visual, pieces, meta


def write_obj(path, m, normals):
    m = m.copy()
    lines = [f"# {path.name}: generated by simulation/assets/gen_table_assets.py (metres)\n"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in m.vertices]
    if normals:
        lines += [f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in m.vertex_normals]
        lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}\n" for a, b, c in m.faces]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in m.faces]
    path.write_text("".join(lines))


def build(name, out):
    made = {"plate": make_plate, "bowl": make_bowl, "bin": make_bin, "cup": make_cup, "vial": make_vial,
            "rack": make_rack, "dish": make_dish, "tray": make_tray}[name]()
    visual, pieces, meta = made[:3]
    d = out / name
    (d / "collision").mkdir(parents=True, exist_ok=True)
    for old in (d / "collision").glob("*.obj"):
        old.unlink()
    if name in ("rack", "tray"):             # boxy: per-face vertices, so the vertex normals are the face normals
        visual = visual.copy()
        visual.unmerge_vertices()
    write_obj(d / f"{name}.obj", visual, normals=True)
    for fn, m in (made[3] if len(made) > 3 else {}).items():     # extra visuals (one material each, e.g. vial cap)
        write_obj(d / fn, m, normals=True)
    for i, p in enumerate(pieces):
        write_obj(d / "collision" / f"{name}_c{i:02d}.obj", p, normals=False)
    # mass properties from the convex pieces (overlaps at segment joints are tiny)
    vol = sum(p.volume for p in pieces)
    rho = MASS[name] / vol
    dens = [rho] * len(pieces)
    if name == "vial":      # a 13 g shell (uniform) + 47 g of water in the body up to 7 cm: CoM ~4 cm up, not ~6 (uniform
        # pieces make the cap end heavy; a tube held below that CoM is an inverted pendulum and fell over in the hand)
        wet = [i for i, p in enumerate(pieces) if p.bounds[1][2] <= 0.0705]
        v_wet = sum(pieces[i].volume for i in wet)
        dens = [0.013 / vol + (0.047 / v_wet if i in wet else 0.0) for i in range(len(pieces))]
    m_tot = sum(dn * p.volume for dn, p in zip(dens, pieces))
    com = sum(dn * p.volume * p.center_mass for dn, p in zip(dens, pieces)) / m_tot
    I = np.zeros((3, 3))
    for dn, p in zip(dens, pieces):
        p.density = dn
        r = p.center_mass - com
        I += p.moment_inertia + p.mass * (r @ r * np.eye(3) - np.outer(r, r))
    lo, hi = visual.bounds
    meta = dict(name=name, generator="simulation/assets/gen_table_assets.py",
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
    ap.add_argument("--out", default=str(ROOT / "perception" / "object_models"))
    ap.add_argument("--objects", default="plate,bowl,bin,cup,vial,rack,dish,tray")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    for name in a.objects.split(","):
        m = build(name, out)
        print(f"{name}: bbox {np.round(np.subtract(m['bbox_max'], m['bbox_min']), 3)} m, "
              f"{m['mass']} kg, {len(m['collision'])} convex pieces, watertight visual {m['visual_watertight']}")


if __name__ == "__main__":
    main()
