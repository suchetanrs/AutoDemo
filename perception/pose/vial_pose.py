"""Task D: vial scene from perception only: tubes (by their opaque caps), the 2x2 rack and its slots, the dishes, the tray.

Inputs as perception/pose/grasp_pose.py: a capture dir (<cam>/{color.png, depth, camera_info.json}) and instance masks
from the segmenter (<masks>/<cam>/{cap_1.., rack, dish_1.., tray}_mask.png, PROMPTS / INSTANCES below), plus the known
meshes in perception/object_models/{vial,rack,dish,tray}. Never reads <capture>/gt/ or any sim object pose.

The tube body is clear: real depth drops out or reads through it, so nothing here uses body pixels. Method:
  1. clouds per mask and camera (depth -> colour pixel -> eroded mask -> world, grasp_pose helpers); table plane
     (RANSAC) from the scene camera outside every mask;
  2. caps: per (camera, mask) the top band of the cloud (5 mm under its 95th-percentile height) -> centre = circle fit of
     that band (mean if the fit is implausible); observations within 2 cm in xy are one cap (all cameras fused).
     Upright or lying (V2: tubes are laid flat on the dishes) from the cap height above its support (table, or the dish
     floor under it): cap top = r_cap (1 + cos t) + (L - r_cap) sin t for an axis tilt t from horizontal, inverted on a grid;
     tubes in a rack slot are upright. Upright: bottom centre = (cap centre xy, cap top - tube length). Lying: axis
     direction in xy = the short horizontal extent of the cap cloud (a lying cap is 35 mm across, 13 mm along the axis),
     the body's side = more depth points along that side above the support (sim depth sees the clear body; real depth
     mostly not), else the side toward the nearest dish centre; axis r_cap over the support;
  3. rack: its cloud without the points near a cap (tube bodies), PCA box -> planar ICP of the rack mesh on the table
     plane (x, y, yaw; 4-fold symmetric) -> the 4 hole centres = slots, occupied by the cap within 2 cm;
  4. dishes: one cloud per dish mask (scene camera; wrist masks only if the scene camera has none), points above the
     dish height (a tube standing in it) dropped, yaw-grid + planar ICP of the dish mesh on the tray (base from its inner
     floor) -> centre, yaw, footprint (refitted without the points along a lying tube); a dish whose inner floor holds a
     tube (upright: its cap; lying: its centre) is occupied;
  5. tray: PCA box + planar ICP of the tray mesh (planning-scene obstacle).
Names are positional, stable for a static scene: slots rack_{far,near}_{left,right} (far = +x, left = +y), dishes
dish_far / dish_near_left / dish_near_right (any other count: dish_1.. by x), tubes vial_<slot> / vial_in_<dish> /
vial_on_table_<k>.

  from perception.pose.vial_pose import estimate, PROMPTS, INSTANCES
  r = estimate(capture_dir, masks_dir)   # {"vials": [...], "rack": {...}, "dishes": [...], "tray": {...}, "table_z"}
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from perception.pose import grasp_pose as gp

PROMPTS = {"cap": ["blue cap"], "rack": ["yellow foam rack"], "dish": ["square paper dish"], "tray": ["black tray"]}
INSTANCES = {"cap": 6, "dish": 3}
# real scene camera (zoom=True): caps re-segmented in a 4x crop above the rack, dishes in a 2x crop of the tray
ZOOM = [("cap", "rack", {}), ("dish", "tray", dict(pad=(0.05, 0.05, 0.05, 0.05), scale=2.0))]
CAP_MERGE = 0.02            # cap observations closer than this in xy are one cap
SLOT_TOL = 0.02             # cap centre within this of a hole centre -> the slot holds that tube
MIN_PTS = {"cap": 12, "rack": 150, "dish": 150, "tray": 300}
LYING_MAX_DEG = 20.0        # axis tilt from horizontal below which a tube counts as lying


def load_instance_masks(masks, cam, h, w):
    """<masks>/<cam>/<key>_mask.png -> {key: bool HxW} (keys cap_1, rack, dish_2, ...)."""
    d = os.path.join(masks, cam)
    out = {}
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith("_mask.png"):
            m = np.array(Image.open(os.path.join(d, f)).convert("L")) > 127
            if m.shape == (h, w):
                out[f[:-len("_mask.png")]] = m
    return out


def kind(key):
    return key.rsplit("_", 1)[0] if key.rsplit("_", 1)[-1].isdigit() else key


class VialScene:
    """Clouds per (camera, mask key) + the table plane."""

    def __init__(self, capture, masks, scene_cam="cam_335lg"):
        self.scene_cam = scene_cam
        self.obs = []                    # (cam, key, world points)
        self.free = np.zeros((0, 3))     # scene camera points outside every cap mask (body-side evidence of lying tubes)
        floor = None
        for c in gp.capture_cams(capture):
            cam = gp.load_cam(capture, c)
            h, w = cam["color_hw"]
            ms = gp.exclusive_masks(load_instance_masks(masks, c, h, w))
            P, uv = gp.depth_points(cam)
            Pw = gp.to_world(cam, P)
            any_mask = np.zeros(len(P), bool)
            for key, m in ms.items():
                any_mask |= ndimage.binary_dilation(m, iterations=6)[uv[:, 1], uv[:, 0]]
                er = ndimage.binary_erosion(m, iterations=1 if kind(key) == "cap" else gp.ERODE_PX)
                sel = er[uv[:, 1], uv[:, 0]]
                if sel.sum() >= MIN_PTS[kind(key)]:
                    self.obs.append((c, key, Pw[sel]))
            if c == scene_cam:
                capm = np.zeros(len(P), bool)
                for key, m in ms.items():
                    if kind(key) == "cap":
                        capm |= ndimage.binary_dilation(m, iterations=3)[uv[:, 1], uv[:, 0]]
                F = Pw[~capm & np.isfinite(Pw).all(1)]
                self.free = F[:: max(1, len(F) // 60000)]
                L = gp.LIGHTBOX
                fl = (~any_mask & (Pw[:, 0] > L["x"][0]) & (Pw[:, 0] < L["x"][1]) & (Pw[:, 1] > L["y"][0])
                      & (Pw[:, 1] < L["y"][1]) & (np.abs(Pw[:, 2]) < 0.05))
                floor = Pw[fl]
        self.floor = gp.fit_plane(floor) if floor is not None and len(floor) > 500 else None

    def table_z(self, x, y):
        if self.floor is None:
            return 0.0
        n, d = self.floor["normal"], self.floor["d"]
        return float(-(n[0] * x + n[1] * y + d) / n[2])

    def of(self, k, cams=None):
        return [(c, key, P) for c, key, P in self.obs if kind(key) == k and (cams is None or c in cams)]


def yaw_T(x, y, z, yaw):
    return gp.T_xyz_yaw(x, y, z, yaw)


def footprint_inside(T, half, xy, shrink=0.0):
    d = T[:3, :3].T @ np.array([xy[0] - T[0, 3], xy[1] - T[1, 3], 0.0])
    return bool(abs(d[0]) <= half[0] - shrink and abs(d[1]) <= half[1] - shrink)


def caps(sc):
    """-> [{xy, top_z, n_points, views}] (fused over cameras)."""
    found = []
    for c, key, P in sc.of("cap"):
        P = P[np.isfinite(P).all(1)]
        if len(P) < MIN_PTS["cap"]:
            continue
        ext = np.percentile(P[:, :2], 98, axis=0) - np.percentile(P[:, :2], 2, axis=0)
        if ext.max() > 0.06:                          # not a cap (a mask over the rack / several caps)
            continue
        top = float(np.percentile(P[:, 2], 95))
        band = P[P[:, 2] > top - 0.005]
        if len(band) < 6:
            continue
        ctr, r = gp.fit_circle(band[:, :2]) if len(band) >= 15 else (band[:, :2].mean(0), 0.0)
        if not (0.008 < r < 0.03) or np.linalg.norm(ctr - band[:, :2].mean(0)) > 0.015:
            ctr = band[:, :2].mean(0)
        found.append(dict(xy=ctr, top_z=top, n=len(P), view=f"{c}:{key}:{len(P)}", P=P))
    merged = []
    for f in sorted(found, key=lambda f: -f["n"]):
        for m in merged:
            if np.linalg.norm(m["xy"] - f["xy"]) < CAP_MERGE:
                m["obs"].append(f)
                break
        else:
            merged.append(dict(xy=f["xy"], obs=[f]))
    out = []
    for m in merged:
        w = np.array([o["n"] for o in m["obs"]], float)
        xy = (np.array([o["xy"] for o in m["obs"]]) * w[:, None]).sum(0) / w.sum()
        top = float((np.array([o["top_z"] for o in m["obs"]]) * w).sum() / w.sum())
        out.append(dict(xy=xy, top_z=top, n_points=int(w.sum()), views=[o["view"] for o in m["obs"]],
                        P=np.vstack([o["P"] for o in m["obs"]])))
    return out


def tilt_from_cap(h_top, r_cap, L):
    """Axis tilt from horizontal [deg] of a tube (length L) resting on a support whose cap top is h_top above it (model
    in the module docstring; 0 = lying, 90 = upright)."""
    t = np.radians(np.arange(0.0, 90.01, 0.5))
    f = r_cap * (1 + np.cos(t)) + (L - r_cap) * np.sin(t)
    return float(np.degrees(t[np.argmin(np.abs(f - h_top))]))


def lying_axis(c, sc, dish_list, L, cap_h):
    """Unit xy direction from the cap of a lying tube toward its bottom, how it was found, and whether that rests on
    evidence (cap extent or body points; False = a guess)."""
    P = c["P"][:, :2] - c["P"][:, :2].mean(0)
    ev, V = np.linalg.eigh(np.cov(P.T)) if len(P) >= 8 else (np.ones(2), np.eye(2))
    if ev[0] > 0 and math.sqrt(ev[1] / ev[0]) > 1.4:
        cand, how = [V[:, 0], -V[:, 0]], "cap extent"
    else:                                         # cap seen end-on / too few points: try 12 directions
        cand = [np.array([math.cos(a), math.sin(a)]) for a in np.radians(np.arange(0, 360, 30))]
        how = "12 directions"
    support = c["top_z"] - 2 * c["r_cap"]
    counts = []
    for d in cand:
        rel = sc.free[:, :2] - c["xy"]
        s = rel @ d
        perp = np.abs(rel @ np.array([-d[1], d[0]]))
        counts.append(int(np.sum((s > 0.012) & (s < L - cap_h) & (perp < 0.016) & (sc.free[:, 2] > support + 0.008))))
    best = int(np.argmax(counts))
    rest = [n for i, n in enumerate(counts) if i != best]
    if counts[best] >= 20 and counts[best] >= 2 * max(rest + [0]):
        return cand[best], f"{how} + body points {counts}", True
    if dish_list:                                 # no body evidence: the body lies toward the nearest dish centre
        dc = min((np.array(d["T_obj"])[:2, 3] for d in dish_list), key=lambda x: np.linalg.norm(x - c["xy"]))
        if np.linalg.norm(dc - c["xy"]) < 0.15:
            to = (dc - c["xy"]) / max(np.linalg.norm(dc - c["xy"]), 1e-6)
            if how == "12 directions":
                return to, "toward the dish centre (guess)", False
            return max(cand, key=lambda d: d @ to), f"{how} + toward the dish centre", True
    return cand[best], f"{how} (weak: body points {counts})", how == "cap extent"


def rack(sc, cap_list):
    obs = sc.of("rack")
    if not obs:
        return dict(ok=False, error="rack not detected")
    P = np.vstack([P for _, _, P in obs])
    for c in cap_list:                                # tube bodies sticking out of the holes
        P = P[np.linalg.norm(P[:, :2] - c["xy"], axis=1) > 0.022]
    if len(P) < MIN_PTS["rack"]:
        return dict(ok=False, error=f"too few rack points ({len(P)})")
    P = gp.clean_cloud(P)
    mdl = gp.model("rack")
    T, st = fit_planar(P, mdl, sc.table_z(*P[:, :2].mean(0)))
    yaw_deg = (math.degrees(gp.yaw_of(T[:3, :3])) + 45) % 90 - 45
    T = yaw_T(T[0, 3], T[1, 3], T[2, 3], math.radians(yaw_deg))
    holes = [T @ np.array([hx, hy, 0, 1.0]) for hx, hy in mdl.meta["holes"]]
    names = slot_names([h[:2] for h in holes])
    slots = []
    for name, h in zip(names, holes):
        occ = [c for c in cap_list if np.linalg.norm(c["xy"] - h[:2]) < SLOT_TOL]
        slots.append(dict(name=name, xy=h[:2].round(4).tolist(), occupied=bool(occ)))
    return dict(ok=True, T_obj=T.round(6).tolist(), pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4),
                z=round(float(T[2, 3]), 4), yaw_deg=round(yaw_deg, 2)), size=mdl.meta["size"], fit=st,
                n_points=int(len(P)), views=[f"{c}:{k}:{len(p)}" for c, k, p in obs], slots=slots)


def fit_planar(P, mdl, z0, ctr=None):
    """Planar mesh fit (x, y, yaw, base at z0): coarse grid (yaw 5 deg, +-2 cm, around the PCA centre) -> ICP from the
    2 best distinct starts (a cloud with parts missing, e.g. the rack around the tubes, biases the PCA centre)."""
    P = P[:: max(1, len(P) // 6000)]
    ctr = gp.pca_box(P)[0] if ctr is None else ctr
    best = None
    for _, T0 in gp.grid_hypotheses(P, mdl, ctr, z0, n=2):
        T, st = gp.icp_planar(P, mdl, T0)
        if best is None or st["trunc_mean_mm"] < best[1]["trunc_mean_mm"]:
            best = (T, st)
    return best


def slot_names(xys):
    """far (+x) / near, left (+y) / right, from the world positions of the 4 holes."""
    xys = [np.asarray(v) for v in xys]
    order = sorted(range(len(xys)), key=lambda i: -xys[i][0])
    names = [None] * len(xys)
    for row, idx in (("far", order[:2]), ("near", order[2:])):
        for side, i in zip(("left", "right"), sorted(idx, key=lambda i: -xys[i][1])):
            names[i] = f"rack_{row}_{side}"
    return names


def dishes(sc, cap_list, avoid=()):
    """avoid: [(p0, p1)] axis segments of lying tubes: their points are not the dish."""
    mdl = gp.model("dish")
    obs = sc.of("dish", cams=[sc.scene_cam]) or sc.of("dish")
    # the verifier labels a dish crop holding a lying tube's blue cap "cap" (sim 2026-11-06): dish-sized cap masks are dishes
    for c, key, P in sc.of("cap", cams=[sc.scene_cam]):
        ext = np.percentile(P[:, :2], 98, axis=0) - np.percentile(P[:, :2], 2, axis=0)
        if 0.08 < ext.max() < 0.22:
            obs.append((c, key, P))
    H = mdl.meta["size"][2]
    lift = gp.model("tray").meta["floor"] + mdl.meta["lift_on_tray"]      # dish bottom over the table
    out = []
    for c, key, P in obs:
        z_tab = sc.table_z(*P[:, :2].mean(0))
        P = P[P[:, 2] < z_tab + lift + H + 0.003]    # a tube standing in the dish is not the dish
        for p0, p1 in avoid:
            P = P[seg_dist(P, p0, p1) > 0.02]
        if len(P) < MIN_PTS["dish"]:
            continue
        P = gp.clean_cloud(P)
        ctr, _, ext = gp.pca_box(P)
        if not (0.08 < max(ext) < 0.22):              # a mask over two dishes, or a sliver
            continue
        T, st = fit_planar(P, mdl, float(np.percentile(P[:, 2], 97)) - H, ctr)
        # base height from the inner floor (the thin rim: base from the 97th percentile came out 4-5 mm low)
        loc = np.abs((P[:, :2] - T[:2, 3]) @ T[:2, :2])
        fl = P[(loc < np.array(mdl.meta["inner_floor"]) / 2 - 0.015).all(1), 2]
        if len(fl) >= 50:
            T[2, 3] = float(np.percentile(fl, 25)) - mdl.meta["floor"]
        yaw_deg = (math.degrees(gp.yaw_of(T[:3, :3])) + 45) % 90 - 45
        T = yaw_T(T[0, 3], T[1, 3], T[2, 3], math.radians(yaw_deg))
        if any(np.linalg.norm(np.array(d["T_obj"])[:2, 3] - T[:2, 3]) < 0.05 for d in out):
            continue
        out.append(dict(T_obj=T.round(6).tolist(), pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4),
                        z=round(float(T[2, 3]), 4), yaw_deg=round(yaw_deg, 2)), size=mdl.meta["size"],
                        inner_floor=mdl.meta["inner_floor"], fit=st, n_points=int(len(P)), views=[f"{c}:{key}:{len(P)}"]))
    names = dish_names([np.array(d["T_obj"])[:2, 3] for d in out])
    for d, n in zip(out, names):
        T = np.array(d["T_obj"])
        held = [c for c in cap_list if footprint_inside(T, np.array(d["inner_floor"]) / 2, c["xy"])]
        d.update(name=n, occupied=bool(held))
    return sorted(out, key=lambda d: d["name"])


def seg_dist(P, p0, p1):
    """Distance of each point of P to the segment p0-p1."""
    d = p1 - p0
    t = np.clip((P - p0) @ d / max(d @ d, 1e-9), 0, 1)
    return np.linalg.norm(P - (p0 + t[:, None] * d), axis=1)


def dish_names(xys):
    if len(xys) != 3:
        order = sorted(range(len(xys)), key=lambda i: -xys[i][0])
        return [f"dish_{order.index(i) + 1}" for i in range(len(xys))]
    far = max(range(3), key=lambda i: xys[i][0])
    rest = sorted((i for i in range(3) if i != far), key=lambda i: -xys[i][1])
    names = [None] * 3
    names[far], names[rest[0]], names[rest[1]] = "dish_far", "dish_near_left", "dish_near_right"
    return names


def tray(sc):
    obs = sc.of("tray", cams=[sc.scene_cam]) or sc.of("tray")
    if not obs:
        return dict(ok=False, error="tray not detected")
    c, key, P = max(obs, key=lambda o: len(o[2]))
    z_tab = sc.table_z(*P[:, :2].mean(0))
    P = gp.clean_cloud(P[P[:, 2] < z_tab + 0.03])
    mdl = gp.model("tray")
    T, st = fit_planar(P, mdl, z_tab)
    yaw_deg = (math.degrees(gp.yaw_of(T[:3, :3])) + 90) % 180 - 90       # 2-fold symmetric
    T = yaw_T(T[0, 3], T[1, 3], T[2, 3], math.radians(yaw_deg))
    return dict(ok=True, T_obj=T.round(6).tolist(), pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4),
                z=round(float(T[2, 3]), 4), yaw_deg=round(yaw_deg, 2)),
                size=mdl.meta["size"], fit=st, n_points=int(len(P)), views=[f"{c}:{key}:{len(P)}"])


def estimate(capture, masks):
    """The vial scene of one capture (see the module docstring)."""
    t0 = time.time()
    sc = VialScene(capture, masks)
    vm = gp.model("vial").meta
    L, cap_h, r_cap = vm["length"], vm["cap_height"], vm["cap_radius"]
    cl = caps(sc)
    rk = rack(sc, cl)
    ds = dishes(sc, cl)
    tr = tray(sc)
    slots = {}
    for c in cl:
        c["r_cap"] = r_cap
        near = [s for s in rk.get("slots", []) if np.linalg.norm(np.array(s["xy"]) - c["xy"]) < SLOT_TOL] if rk.get("ok") \
            else []
        slots[id(c)] = near[0]["name"] if near else None
    # pose of every tube: upright, or lying (cap height over its support: the dish floor under the cap, else the table)
    floor = gp.model("dish").meta["floor"]
    for c in cl:
        under = next((d for d in ds if footprint_inside(np.array(d["T_obj"]), np.array(d["size"][:2]) / 2, c["xy"])), None)
        support = (np.array(under["T_obj"])[2, 3] + floor) if under else sc.table_z(*c["xy"])
        c["tilt"] = 90.0 if slots[id(c)] else tilt_from_cap(c["top_z"] - support, r_cap, L)
        c["lying"] = c["tilt"] < LYING_MAX_DEG
        if c["lying"]:
            d, c["axis_from"], c["axis_known"] = lying_axis(c, sc, ds, L, cap_h)
            ctr = np.array([c["xy"][0], c["xy"][1], c["top_z"] - r_cap])
            z = -np.array([d[0], d[1], 0.0])                  # tube z: bottom -> cap
            x = np.cross([0.0, 0.0, 1.0], z)
            T = np.eye(4)
            T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            T[:3, 3] = ctr - z * (L - cap_h / 2)
            c["T"] = T
        else:
            c["T"] = yaw_T(c["xy"][0], c["xy"][1], c["top_z"] - L, 0.0)
    avoid = [(c["T"][:3, 3], c["T"][:3, 3] + c["T"][:3, 2] * L) for c in cl if c["lying"]]
    if avoid:                                       # refit the dishes without the lying tubes' points
        ds = dishes(sc, cl, avoid) or ds
    vials, k_table = [], 0
    for c in sorted(cl, key=lambda c: (-c["xy"][0], -c["xy"][1])):
        T, xy = c["T"], c["xy"]
        ctr = (T @ np.array([0, 0, L / 2, 1.0]))[:3]
        # what must be inside a dish's inner floor: a lying tube's centre when its axis rests on evidence, else its cap
        key_xy = ctr[:2] if c["lying"] and c.get("axis_known") else xy
        slot = slots[id(c)]
        dish = next((d["name"] for d in ds if footprint_inside(np.array(d["T_obj"]), np.array(d["inner_floor"]) / 2,
                                                                key_xy)), None)
        if slot:
            loc, name = "rack", f"vial_{slot}"
        elif dish:
            loc, name = "dish", f"vial_in_{dish}"
        else:
            k_table += 1
            loc, name = "table", f"vial_on_table_{k_table}"
        vials.append(dict(name=name, location=loc, slot=slot, dish=dish, T_obj=T.round(6).tolist(),
                          pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4), z=round(float(T[2, 3]), 4)),
                          centre=ctr.round(4).tolist(), lying=bool(c["lying"]), tilt_deg=round(c["tilt"], 1),
                          axis_from=c.get("axis_from"), cap_top_z=round(c["top_z"], 4), n_points=c["n_points"],
                          views=c["views"]))
    for d in ds:
        d["occupied"] = any(v["dish"] == d["name"] for v in vials)
    z_tab = sc.table_z(*(np.array(rk["T_obj"])[:2, 3] if rk.get("ok") else (0.5, 0.0)))
    return dict(vials=vials, rack=rk, dishes=ds, tray=tr, table_z=round(z_tab, 4),
                floor=None if sc.floor is None else dict(normal=sc.floor["normal"].round(5).tolist(), d=round(sc.floor["d"], 5)),
                runtime_s=round(time.time() - t0, 3))
