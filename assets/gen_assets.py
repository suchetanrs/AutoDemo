#!/usr/bin/env python3
"""Procedural meshes of the table-cleaning objects on the real rig (task 4):

  plate  beige 3-compartment plate (moulded fibre look), 21 x 21 x 2.1 cm
  bowl   pink PP bowl, 22.2 cm across the rim (lip), 7.3 cm deep, wall 18 deg from vertical
  bin    dark navy open tub, 57 x 40 cm at the lip, opening 55 x 35.4 cm, 31.3 cm to the rim
  cup    red plastic (party) cup, 8.6 cm across the rim, 9.5 cm tall (task S: the red cup in
         screenshot 2026-11-02 22-24-46; may stand on the plate)
  vial   LabXprt 50 mL conical centrifuge tube, empty: body 29.15 mm, cap 34.79 x 17 mm, 119.5 mm with the cap
  rack   the real 2x2 tube rack from its STL (rack/centrifuge_vial_rack_v6.stl), 120 x 120 x 79 mm (static)
  dish   beige moulded-paper tray, 150 x 150 x 25 mm, with a thin yellow paper base on its floor (static)
  tray   black tray, 350 x 450 mm, 25 mm side walls (static)

Every dimension, mass and colour comes from assets/specs.yaml (the single source: real objects; the rack's
shape from its STL); the vial scene is checked by tools/tests/check_vial_assets.py, the regeneration by
tools/tests/check_assets.py. Writes, per object, to assets/<name>/:

  <name>.obj            visual mesh (watertight, metres, origin = bottom centre, z up)
  collision/<name>_cNN.obj  convex pieces, one file each (gz-physics#1162: collisions
                        must not share a mesh file). Exact by construction: thin walls are
                        lofted rings, cut into azimuth segments whose hulls are convex,
                        so no CoACD/V-HACD approximation is needed (the rack: its STL's hole
                        profile, measured from sections, lofted the same way).
  model.json            dimensions, mass, centre of mass, inertia, colour, frame notes

These are the "known object models" for later tasks (they would exist for the real
objects too). Deterministic: re-running gives byte-identical files.

  gen_assets.py [--out assets] [--objects plate,bowl,...]   (needs trimesh: the gz image)
"""
import argparse
import json
import math
import pathlib

import numpy as np
import trimesh
import yaml

OBJ_DIR = pathlib.Path(__file__).resolve().parent      # assets/ (this file lives in it)
SPEC = yaml.safe_load((OBJ_DIR / "specs.yaml").read_text())
OBJECTS = ("plate", "bowl", "bin", "cup", "vial", "rack", "dish", "tray")
MASS = {n: SPEC[n]["mass"] for n in OBJECTS}
COLOUR = {n: tuple(SPEC[n]["colour_body" if n == "vial" else "colour"]) for n in OBJECTS}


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
    (L, W), H = SPEC["plate"]["size"], SPEC["plate"]["height"]   # outer top extent, rim height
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
    m = SPEC["bowl"]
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
    R_top, R_bot, H = SPEC["cup"]["rim_radius"], SPEC["cup"]["foot_radius"], SPEC["cup"]["height"]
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
    m = SPEC["bin"]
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


def solid_props(pieces, mass, minus=()):
    """Mass, CoM, inertia about the CoM of a solid = union(pieces) - union(minus) (each list non-overlapping) with
    `mass` spread uniformly."""
    vol = sum(p.volume for p in pieces) - sum(p.volume for p in minus)
    rho = mass / vol
    m, mc, I0 = 0.0, np.zeros(3), np.zeros((3, 3))
    parts = [(p, 1.0) for p in pieces] + [(p, -1.0) for p in minus]
    for p, sgn in parts:
        q = p.copy()
        q.density = rho
        m += sgn * q.mass
        mc += sgn * q.mass * q.center_mass
        r = q.center_mass
        I0 += sgn * (q.moment_inertia + q.mass * (r @ r * np.eye(3) - np.outer(r, r)))   # about the origin
    com = mc / m
    return m, com, I0 - m * (com @ com * np.eye(3) - np.outer(com, com))


def frustum(r0, r1, z0, z1, n):
    return trimesh.convex.convex_hull(np.vstack([loop3(circle(r0, n), z0), loop3(circle(r1, n), z1)]))


def make_vial():
    """LabXprt 50 mL conical centrifuge tube, empty (specs.yaml). Origin = the cone tip (bottom centre), z = axis.
    It cannot stand on a flat surface: it stands only in the rack, held by its cone in the rack's seat.
    Collision: the cone in 2 bands, the body in 6, the cap in 2 (MuJoCo: one contact per convex pair; a pad needs several
    pieces under it, BRIEF T4). Mass: a 0.875 mm PP shell (body) + a hollow cap, CoM from those (empty tube)."""
    v = SPEC["vial"]
    L, L_tube, r_b, r_i, r_c = v["length"], v["length_no_cap"], v["body_od"] / 2, v["body_id"] / 2, v["cap_od"] / 2
    h_cone, r_tip, h_cap = v["cone_length"], v["tip_diameter"] / 2, v["cap_height"]
    z_cap = L - h_cap                                   # cap skirt (bottom of the cap)
    n = 16
    k = 1 / math.cos(math.pi / n)       # circumscribed 16-gons: the faces touch the true circle (jaw width, rack seat height)
    bands = np.linspace(h_cone, z_cap, 7)
    r_mid = r_tip + (r_b - r_tip) / 2
    pieces = [frustum(k * r_tip, k * r_mid, 0.0, h_cone / 2, n), frustum(k * r_mid, k * r_b, h_cone / 2, h_cone, n)]
    pieces += [prism(circle(k * r_b, n), z0, z1) for z0, z1 in zip(bands[:-1], bands[1:])]
    pieces += [prism(circle(k * r_c, n), z_cap, z_cap + h_cap / 2), prism(circle(k * r_c, n), z_cap + h_cap / 2, L)]
    nv = 48
    body = loft([loop3(circle(r_tip, nv), 0.0), loop3(circle(r_b, nv), h_cone), loop3(circle(r_b, nv), z_cap)],
                cap_first=True, cap_last=True)
    cap = prism(circle(r_c, nv), z_cap, L)
    visual = trimesh.util.concatenate([body, cap])
    # mass model: body shell (outer - inner, wall (OD - ID) / 2, open at the rim) + cap (1.2 mm wall, 1.5 mm top)
    w = r_b - r_i
    outer = [frustum(r_tip, r_b, 0.0, h_cone, 32), prism(circle(r_b, 32), h_cone, L_tube)]
    inner = [frustum(max(r_tip - w, 1e-4), r_i, w, h_cone, 32), prism(circle(r_i, 32), h_cone, L_tube)]
    m_body, c_body, I_body = solid_props(outer, v["mass"] - v["cap_mass"], inner)
    m_cap, c_cap, I_cap = solid_props([prism(circle(r_c, 32), z_cap, L)], v["cap_mass"],
                                      [prism(circle(r_c - 0.0012, 32), z_cap, L - 0.0015)])
    com = (m_body * c_body + m_cap * c_cap) / (m_body + m_cap)
    I = sum(Ip + mp * ((cp - com) @ (cp - com) * np.eye(3) - np.outer(cp - com, cp - com))
            for mp, cp, Ip in ((m_body, c_body, I_body), (m_cap, c_cap, I_cap)))
    meta = dict(size=[2 * r_c, 2 * r_c, L], length=L, length_no_cap=L_tube, body_radius=r_b, body_inner_radius=r_i,
                body_length=z_cap, cap_radius=r_c, cap_height=h_cap, cone_length=h_cone, tip_radius=r_tip,
                cone_half_angle_deg=round(math.degrees(math.atan((r_b - r_tip) / h_cone)), 2), cap_mass=v["cap_mass"],
                self_standing=False, source="assets/specs.yaml (LabXprt 50 mL product drawing)",
                material="polypropylene body wrapped in off-white paper tape (opaque), blue screw cap, empty",
                visuals=[dict(mesh="vial_body.obj", colour_rgb=list(v["colour_body"]),
                              **({"transparency": v["body_transparency"]} if v.get("body_transparency") else {})),
                         dict(mesh="vial_cap.obj", colour_rgb=list(v["colour_cap"]))])
    return visual, pieces, meta, {"vial_body.obj": body, "vial_cap.obj": cap}, (com, I)


def rack_slices(m, z):
    """Closed loops of the section of mesh m at height z: list of (N x 2) point sets (unordered), no shapely needed."""
    seg = trimesh.intersections.mesh_plane(m, [0, 0, 1], [0, 0, z])
    if len(seg) == 0:
        return []
    pts = np.round(seg.reshape(-1, 3)[:, :2], 7)
    uniq, inv = np.unique(pts, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    par = np.arange(len(uniq))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in inv.reshape(-1, 2):
        par[find(a)] = find(b)
    roots = np.array([find(i) for i in range(len(uniq))])
    return [uniq[roots == r] for r in np.unique(roots)]


def simplify(z, r, tol):
    """Douglas-Peucker on the profile r(z): indices of the kept samples."""
    def dp(i, j):
        if j <= i + 1:
            return [i]
        t = (z[i + 1:j] - z[i]) / (z[j] - z[i])
        err = np.abs(r[i + 1:j] - (r[i] + t * (r[j] - r[i])))
        k = int(np.argmax(err))
        return dp(i, i + 1 + k) + dp(i + 1 + k, j) if err[k] > tol else [i]
    return dp(0, len(z) - 1) + [len(z) - 1]


def make_rack():
    """The real rack from its STL (specs.yaml): visual = the STL in metres, origin moved to the bottom centre.
    Collision: MuJoCo collides with the convex hull of each mesh, so the holes are rebuilt from convex pieces: each hole's
    cell (the square quadrant around it) x 16 azimuth segments x height bands of the hole profile r(z) measured from STL
    sections (Douglas-Peucker, 0.3 mm). Hole polygons circumscribe the measured circles (exact at the segment middles,
    where a tube touches them)."""
    v = SPEC["rack"]
    m = trimesh.load(OBJ_DIR / "rack" / v["stl"])
    m.apply_scale(v["stl_unit"])
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    S, H = float(m.extents[0]), float(m.extents[2])
    # hole centres + profile from sections
    Ls = rack_slices(m, H / 2)
    holes = sorted([(L.min(0) + L.max(0)) / 2 for L in Ls if np.ptp(L[:, 0]) < 0.8 * S], key=lambda c: (-c[0], -c[1]))
    zs, prof = [], []
    for z in np.arange(0.00025, H - 0.0001, 0.0001):
        Ls = [L for L in rack_slices(m, z) if np.ptp(L[:, 0]) < 0.8 * S
              and np.linalg.norm((L.min(0) + L.max(0)) / 2 - holes[0]) < 0.002]
        if Ls:                                          # (a section exactly through a vertex ring can come back empty)
            zs.append(z)
            prof.append(float(np.linalg.norm(Ls[0] - holes[0], axis=1).mean()))
    zs, prof = np.array(zs), np.array(prof)
    zs = np.concatenate([[0.0], zs, [H]])
    prof = np.concatenate([[prof[0]], prof, [prof[-1]]])
    j = int(np.argmax(np.diff(prof)))                  # the step: top of the conical seat -> shelf -> bore
    keep = simplify(zs, prof, 0.0003)
    # fewer bands: drop breakpoints whose chord only UNDER-fills the material (hole wider, <= 3 mm) where no tube
    # touches it: the through hole under the seat and the entry flare above the bore; the seat and the bore stay exact
    bore_r = float(np.median(prof[j + 1:][prof[j + 1:] < prof[j + 1] + 0.0002]))
    i = 1
    while i < len(keep) - 1:
        a0, a1 = keep[i - 1], keep[i + 1]
        z, r = zs[a0:a1 + 1], prof[a0:a1 + 1]
        under = prof[a0] + (z - zs[a0]) / (zs[a1] - zs[a0]) * (prof[a1] - prof[a0]) - r
        touch = ((z > zs[j] - 0.002) & (r < bore_r + 0.0002))       # seat edge + bore
        if under.min() > -1e-5 and under.max() < 0.003 and not (under[touch] > 0.0002).any():
            keep.pop(i)
        else:
            i += 1
    zb, rb = zs[keep], prof[keep]
    n = 16
    a = np.arange(n) * 2 * math.pi / n                  # polygon vertices at k * 22.5 deg (the cell corners at 45 deg)
    pitch = float(abs(holes[0][0] - holes[-1][0]))
    pieces = []
    for hx, hy in holes:
        d = (pitch / 2) / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
        sq = np.column_stack([hx + d * np.cos(a), hy + d * np.sin(a)])
        for (z0, r0), (z1, r1) in zip(zip(zb[:-1], rb[:-1]), zip(zb[1:], rb[1:])):
            k = 1 / math.cos(math.pi / n)                   # circumscribed polygon
            c0 = np.column_stack([hx + k * r0 * np.cos(a), hy + k * r0 * np.sin(a)])
            c1 = np.column_stack([hx + k * r1 * np.cos(a), hy + k * r1 * np.sin(a)])
            pieces += segment_pieces([loop3(sq, z0), loop3(sq, z1), loop3(c1, z1), loop3(c0, z0)])
    # seat: the conical part of the profile and the shelf where it ends (where a conical tube rests)
    dr = np.gradient(prof, zs)
    cone = (zs < zs[j] - 0.0015) & (dr > 0.3) & (dr < 1.5)
    zc, rc = zs[cone], prof[cone]
    slope = float(np.polyfit(zc, rc, 1)[0])
    meta = dict(size=[round(S, 5), round(float(m.extents[1]), 5), round(H, 5)],
                holes=[[round(float(x), 5), round(float(y), 5)] for x, y in holes], pitch=round(pitch, 5),
                hole_radius=round(bore_r, 5), through_hole_radius=round(float(prof[1]), 5),
                seat=dict(half_angle_deg=round(math.degrees(math.atan(slope)), 2), top_radius=round(float(prof[j]), 5),
                          top_z=round(float(zs[j]), 5),
                          note="conical seat (r grows with z) up to top_radius at top_z, then a flat shelf out to the bore"),
                profile=[[round(float(z), 5), round(float(r), 5)] for z, r in zip(zb, rb)],
                source=f"assets/rack/{v['stl']} (exact STL, mm -> m, origin moved to the bottom centre)",
                material="3D-printed, pale yellow")
    return m, pieces, meta


def make_dish():
    """Beige moulded-paper tray (specs.yaml "dish"): rounded square, walls sloping out from the bottom to the rim, and the
    yellow paper base (specs.yaml dish.base) lying centred on its floor: its own visual mesh + colour (`visuals`) and a
    collision piece, so a tube on the dish rests on the base. model.json `floor` = top of what a tube rests on (paper
    floor + base); `paper_floor` = the floor alone."""
    v = SPEC["dish"]
    S, H, t, tf, rc = v["size"], v["height"], v["wall"], v["floor"], v["corner_radius"]
    flare = (S - v["bottom"]) / 2
    nc = 4
    ns = (int((S - 2 * rc) / 0.025), int((S - 2 * rc) / 0.025))
    ob = offset_rr(S / 2 - flare, S / 2 - flare, rc, 0, nc, ns)
    ot = offset_rr(S / 2, S / 2, rc, 0, nc, ns)
    it = offset_rr(S / 2 - t, S / 2 - t, rc, -t, nc, ns)
    ib = offset_rr(S / 2 - flare - t, S / 2 - flare - t, rc, -t, nc, ns)
    loops = [loop3(ob, 0.0), loop3(ot, H), loop3(it, H), loop3(ib, tf)]
    pieces = [prism(ob, 0.0, tf)] + segment_pieces(loops)
    shell = trimesh.util.concatenate([loft(loops, closed=True), pieces[0]])
    b = v["base"]
    base = prism(rounded_rect(b["size"] / 2, b["size"] / 2, b["corner_radius"], nc), tf, tf + b["thickness"])
    pieces.append(base)
    visual = trimesh.util.concatenate([shell, base])
    meta = dict(size=[S, S, H], floor=round(tf + b["thickness"], 5), paper_floor=tf, wall=t, flare=round(flare, 5),
                bottom=v["bottom"], inner_floor=[round(v["bottom"] - 2 * t, 5)] * 2, corner_radius=rc,
                lift_on_tray=v["lift_on_tray"],
                base=dict(size=b["size"], thickness=b["thickness"], corner_radius=b["corner_radius"], top=round(tf + b["thickness"], 5),
                          colour_rgb=list(b["colour"]), note="yellow paper insert, centred, square to the dish"),
                source="assets/specs.yaml", material="beige moulded paper, yellow paper base",
                visuals=[dict(mesh="dish_shell.obj", colour_rgb=list(v["colour"])),
                         dict(mesh="dish_base.obj", colour_rgb=list(b["colour"]))])
    base_visual = base.copy()                # a thin slab: per-face vertices, so its (smooth) vertex normals are the face
    base_visual.unmerge_vertices()           # normals (shared ones tilt the top ~45 deg and the sim renders it dark)
    return visual, pieces, meta, {"dish_shell.obj": shell, "dish_base.obj": base_visual}


def make_tray():
    """Black serving tray (specs.yaml "tray"): floor + vertical side walls, rounded corners."""
    v = SPEC["tray"]
    (L, W), H, t, tf, rc = v["size"], v["height"], v["wall"], v["floor"], v["corner_radius"]
    nc = 5
    ns = (int((L - 2 * rc) / 0.06), int((W - 2 * rc) / 0.06))
    o = offset_rr(L / 2, W / 2, rc, 0, nc, ns)
    i = offset_rr(L / 2 - t, W / 2 - t, rc, -t, nc, ns)
    loops = [loop3(o, 0.0), loop3(o, H), loop3(i, H), loop3(i, tf)]
    pieces = [prism(o, 0.0, tf)] + segment_pieces(loops)
    visual = trimesh.util.concatenate([loft(loops, closed=True), pieces[0]])
    meta = dict(size=[L, W, H], floor=tf, wall=t, corner_radius=rc, inner=[L - 2 * t, W - 2 * t],
                source="assets/specs.yaml", material="black plastic")
    return visual, pieces, meta


def write_obj(path, m, normals):
    """normals: True (smooth, per vertex), "face" (flat, one per face: sharp-edged meshes without duplicating vertices)
    or False."""
    m = m.copy()
    lines = [f"# {path.name}: generated by assets/gen_assets.py (metres)\n"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in m.vertices]
    if normals == "face":
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in m.face_normals]
        lines += [f"f {a + 1}//{k + 1} {b + 1}//{k + 1} {c + 1}//{k + 1}\n" for k, (a, b, c) in enumerate(m.faces)]
    elif normals:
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
    if name == "tray":                       # boxy: per-face vertices, so the vertex normals are the face normals
        visual = visual.copy()
        visual.unmerge_vertices()
    write_obj(d / f"{name}.obj", visual, normals="face" if name == "rack" else True)
    for fn, m in (made[3] if len(made) > 3 else {}).items():     # extra visuals (one material each, e.g. vial cap)
        write_obj(d / fn, m, normals=True)
    for i, p in enumerate(pieces):
        write_obj(d / "collision" / f"{name}_c{i:02d}.obj", p, normals=False)
    # mass properties from the convex pieces (overlaps at segment joints are tiny)
    vol = sum(p.volume for p in pieces)
    rho = MASS[name] / vol
    dens = [rho] * len(pieces)
    m_tot = sum(dn * p.volume for dn, p in zip(dens, pieces))
    com = sum(dn * p.volume * p.center_mass for dn, p in zip(dens, pieces)) / m_tot
    I = np.zeros((3, 3))
    for dn, p in zip(dens, pieces):
        p.density = dn
        r = p.center_mass - com
        I += p.moment_inertia + p.mass * (r @ r * np.eye(3) - np.outer(r, r))
    if len(made) > 4:       # the object's own mass model (vial: an empty PP shell + cap, not the solid collision pieces)
        com, I = made[4]
    lo, hi = visual.bounds
    meta = dict(name=name, generator="assets/gen_assets.py",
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
    ap.add_argument("--out", default=str(OBJ_DIR))
    ap.add_argument("--objects", default=",".join(OBJECTS))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    for name in a.objects.split(","):
        m = build(name, out)
        print(f"{name}: bbox {np.round(np.subtract(m['bbox_max'], m['bbox_min']), 3)} m, "
              f"{m['mass']} kg, {len(m['collision'])} convex pieces, watertight visual {m['visual_watertight']}")


if __name__ == "__main__":
    main()
