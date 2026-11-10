#!/usr/bin/env python3
"""Static check (quick tier): the vial-scene object models (assets/{vial,rack,dish,tray}) match the
real objects within 1 mm. Measures the generated meshes, not model.json alone. The expected numbers are the user's
(2026-11-09: LabXprt 50 mL tube drawing, rack STL, tray sizes), typed here independently of vial_scene.yaml.
numpy + pyyaml only (host python).

  python3 tools/tests/check_vial_assets.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from assets import ASSETS  # noqa: E402
M = str(ASSETS)
TOL = 0.001
fails = []


def obj_v(path):
    with open(path) as f:
        return np.array([[float(x) for x in ln.split()[1:4]] for ln in f if ln.startswith("v ")])


def meta(name):
    return json.load(open(os.path.join(M, name, "model.json")))


def pieces(name):
    return [obj_v(os.path.join(M, name, c)) for c in meta(name)["collision"]]


def check(label, got, want, tol=TOL):
    if isinstance(want, bool):
        ok, txt = bool(got) == want, str(bool(got))
    else:
        got, want = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
        ok = got.shape == want.shape and bool(np.all(np.abs(got - want) <= tol))
        txt = f"{np.round(got * 1000, 2).tolist()} mm (want {np.round(want * 1000, 2).tolist()})"
    print(f"{'ok  ' if ok else 'FAIL'} {label}: {txt}")
    if not ok:
        fails.append(label)


def extent(V):
    return V.max(0) - V.min(0)


def radius_at(V, z0, z1):
    """Max radial distance from the z axis of the vertices with z0 < z < z1."""
    s = V[(V[:, 2] > z0) & (V[:, 2] < z1)]
    return float(np.hypot(s[:, 0], s[:, 1]).max())


# --- tube: LabXprt 50 mL (cap OD 34.79, body OD 29.15, ID 27.4, 119.5 with the cap, 116.34 without) -------------------
vm = meta("vial")
body, cap = obj_v(os.path.join(M, "vial", "vial_body.obj")), obj_v(os.path.join(M, "vial", "vial_cap.obj"))
allv = np.vstack([body, cap])
check("tube length with cap (visual)", allv[:, 2].max() - allv[:, 2].min(), 0.1195)
check("tube cap OD (visual)", 2 * radius_at(cap, 0, 1), 0.03479)
check("tube body OD (visual, above the cone)", 2 * radius_at(body, 0.012, 0.11), 0.02915)
check("tube body ID (model.json)", 2 * vm["body_inner_radius"], 0.0274)
check("tube length without cap (model.json)", vm["length_no_cap"], 0.11634)
check("tube bottom is conical (radius 1 mm over the tip < body)", radius_at(body, -1, 0.001) < 0.8 * vm["body_radius"], True)
cv = np.vstack(pieces("vial"))
k = np.cos(np.pi / 16)          # collision = circumscribed 16-gons: faces at the true radius
check("tube collision extent (faces)", extent(cv) * [k, k, 1], [0.03479, 0.03479, 0.1195])
check("tube mass 12-13 g", 0.012 <= vm["mass"] <= 0.013, True)

# --- rack: the STL (mm) -> metres, origin at the bottom centre -----------------------------------------------------------
rm = meta("rack")
with open(os.path.join(M, "rack", "centrifuge_vial_rack_v6.stl"), "rb") as f:
    f.read(80)
    n = int(np.frombuffer(f.read(4), np.uint32)[0])
    tri = np.frombuffer(f.read(50 * n), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
S = tri["v"].reshape(-1, 3).astype(float) * 0.001
S -= [(S[:, 0].min() + S[:, 0].max()) / 2, (S[:, 1].min() + S[:, 1].max()) / 2, S[:, 2].min()]
rv = obj_v(os.path.join(M, "rack", "rack.obj"))
check("rack visual extent = STL extent", extent(rv), extent(S))
check("rack size 120 x 120 x 79", extent(rv), [0.12, 0.12, 0.079])
mid = S[(S[:, 2] > 0.03) & (S[:, 2] < 0.05)]                   # bore vertices, per quadrant
holes = []
for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
    q = mid[(np.sign(mid[:, 0]) == sx) & (np.sign(mid[:, 1]) == sy)]
    q = q[np.hypot(q[:, 0] - sx * 0.03, q[:, 1] - sy * 0.03) < 0.025]
    c = (q[:, :2].min(0) + q[:, :2].max(0)) / 2
    holes.append(c)
    check(f"rack hole ({sx:+d},{sy:+d}) bore radius (STL) vs model.json", np.hypot(*(q[:, :2] - c).T).mean(), rm["hole_radius"])
check("rack hole centres (model.json vs STL)", np.array(rm["holes"]), np.array(holes))
check("rack pitch 60 mm", rm["pitch"], 0.06)
rc = pieces("rack")
check("rack collision extent", extent(np.vstack(rc)), extent(S))
# the holes are open in the collision model (MuJoCo: convex hull per piece): no collision vertex inside any bore
inside = 0
for V in rc:
    for hx, hy in rm["holes"]:
        bore = (np.hypot(V[:, 0] - hx, V[:, 1] - hy) < rm["hole_radius"] - 0.0005) & (V[:, 2] > rm["seat"]["top_z"] + 0.001)
        inside += int(bore.sum())
check("rack collision vertices inside the bores", inside, 0, 0)

# --- beige trays ("dish"): 150 x 150 outer, 25 mm deep, bottom 5 mm over the black tray floor -----------------------------
dm = meta("dish")
check("dish size 150 x 150 x 25 (visual)", extent(obj_v(os.path.join(M, "dish", "dish.obj"))), [0.15, 0.15, 0.025])
check("dish collision extent", extent(np.vstack(pieces("dish"))), [0.15, 0.15, 0.025])
check("dish lift over the black tray floor", dm["lift_on_tray"], 0.005)

# --- black tray: 450 x 350 outer, 25 mm side walls ----------------------------------------------------------------------
tm = meta("tray")
tv = obj_v(os.path.join(M, "tray", "tray.obj"))
check("tray size 350 (x) x 450 (y) x 25 (visual)", extent(tv), [0.35, 0.45, 0.025])
check("tray collision extent", extent(np.vstack(pieces("tray"))), [0.35, 0.45, 0.025])

# --- beige trays fit on the black tray's floor (rims may overhang the walls: they are above the 25 mm wall top) ---------
import yaml  # noqa: E402
lay = yaml.safe_load(open(os.path.join(M, "vial_scene.yaml")))["dish_layout"]
half_in = np.array(tm["inner"]) / 2
for n, (u, v, _) in lay.items():
    ok = abs(u) + dm["bottom"] / 2 <= half_in[0] and abs(v) + dm["bottom"] / 2 <= half_in[1]
    check(f"{n} bottom inside the black tray floor", ok, True)

print(f"VIAL_ASSETS {'PASS' if not fails else 'FAIL'} ({len(fails)} failed{': ' + ', '.join(fails) if fails else ''})")
sys.exit(1 if fails else 0)
