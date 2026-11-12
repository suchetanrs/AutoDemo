"""Scene relations from posed meshes and the adapters that turn the estimator's output
(perception/pose/estimator.estimate_capture) into the scene facts the perception node publishes on /perception/scene
(results + relations; the schema execution/ and tasks/ read).

Generic relations (posed meshes + model.json only): inside (a point in another object's opening volume), on_top_of
(support), tilt / lying (up axis vs world z), holes (model.json `holes` of a holder), receptacle floor (model.json
`inner_floor`). Object roles come from objects.yaml (`role`: container | holder | receptacle | support; none = item).
The output keys ("results"[obj], "vials" / "rack" / "dishes" / "tray") are the existing schema; names are positional
(slot_names / dish_names).
"""
from __future__ import annotations

import math

import numpy as np

from perception.pose import estimator as est

LYING_MAX_DEG = 20.0        # up axis within this of horizontal = lying
SLOT_TOL = 0.02             # an item's axis within this of a hole centre = in that hole
SUPPORT_LO, SUPPORT_HI = 0.005, 0.02   # A on B: A's lowest point from B's base - 5 mm to B's top + 2 cm


def plane_z(floor, x, y):
    """Height of the table plane {normal, d} (estimator _meta["floor"]) at x, y; None without a plane."""
    if not floor:
        return None
    n, d = floor["normal"], floor["d"]
    return float(-(n[0] * x + n[1] * y + d) / n[2])


def T_of(r):
    return np.array(r["T_obj"], float)


def mdl_of(r):
    return est.mesh(r["model"])


def world_point(r, p):
    T = T_of(r)
    return T[:3, :3] @ np.asarray(p, float) + T[:3, 3]


def centre(r):
    return world_point(r, mdl_of(r).centre)


def local(r, xyz):
    T = T_of(r)
    return T[:3, :3].T @ (np.asarray(xyz, float) - T[:3, 3])


def lowest_z(r):
    T, m = T_of(r), mdl_of(r)
    return float((m.V @ T[:3, :3].T + T[:3, 3])[:, 2].min())


def footprint_has(r, xyz, half=None, shrink=0.0):
    """xyz inside r's mesh footprint (local x, y within the bbox, or within +-half)."""
    m = mdl_of(r)
    d = local(r, xyz)
    lo, hi = (m.lo[:2], m.hi[:2]) if half is None else (-np.asarray(half), np.asarray(half))
    return bool(np.all(d[:2] >= lo + shrink) and np.all(d[:2] <= hi - shrink))


def inside(r_item, r_box):
    """The item's mesh centre is inside the box's mesh volume (local bbox), e.g. an object in the bin."""
    m = mdl_of(r_box)
    d = local(r_box, centre(r_item))
    return bool(np.all(d >= m.lo) and np.all(d <= m.hi))


def on_top_of(a, b):
    """A rests on B: A has the smaller footprint, A's centre is over B's footprint, A's lowest point lies between B's
    base - 5 mm and B's top + 2 cm."""
    ma, mb = mdl_of(a), mdl_of(b)
    if np.prod(ma.size[:2]) >= np.prod(mb.size[:2]) or not footprint_has(b, centre(a)):
        return None
    z_lo, Tb = lowest_z(a), T_of(b)
    top_b = float((mb.V @ Tb[:3, :3].T + Tb[:3, 3])[:, 2].max())
    if Tb[2, 3] - SUPPORT_LO <= z_lo <= top_b + SUPPORT_HI:
        return dict(subject_xy=centre(a)[:2].round(4).tolist(), subject_low_z=round(z_lo, 4), object_top_z=round(top_b, 4))
    return None


def tilt(r, specs):
    return est.tilt_deg(T_of(r), specs[r["object"]].get("up_axis", "z"))


def pose_dict(T, yaw=True):
    d = dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4), z=round(float(T[2, 3]), 4))
    if yaw:
        d["yaw_deg"] = round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 2)
    return d


def slot_names(xys):
    """Positional names of a holder's 4 holes: far (+x) / near, left (+y) / right."""
    xys = [np.asarray(v) for v in xys]
    order = sorted(range(len(xys)), key=lambda i: -xys[i][0])
    names = [None] * len(xys)
    for row, idx in (("far", order[:2]), ("near", order[2:])):
        for side, i in zip(("left", "right"), sorted(idx, key=lambda i: -xys[i][1])):
            names[i] = f"rack_{row}_{side}"
    return names


def dish_names(xys):
    """Positional names of the receptacles: 3 -> far / near_left / near_right, else dish_<k> by decreasing x."""
    if len(xys) != 3:
        order = sorted(range(len(xys)), key=lambda i: -xys[i][0])
        return [f"dish_{order.index(i) + 1}" for i in range(len(xys))]
    far = max(range(3), key=lambda i: xys[i][0])
    rest = sorted((i for i in range(3) if i != far), key=lambda i: -xys[i][1])
    names = [None] * 3
    names[far], names[rest[0]], names[rest[1]] = "dish_far", "dish_near_left", "dish_near_right"
    return names


def instances(res, obj):
    return [r for k, r in res.items() if not k.startswith("_") and r.get("ok") and r["object"] == obj]


# ---------------------------------------------------------------- table scene -> /perceive "results" + "relations"
def table_results(res, specs, objects, floor=None):
    """{obj: pose dict (+ drop_point for a container; in_bin, supported_by, supports for items)}, relations [{subject,
    relation, object, evidence}]. No grasps here: execution/ computes its own grasp candidates from T_obj."""
    out = {}
    for obj in objects:
        r = res.get(obj)
        if not r or not r.get("ok"):
            out[obj] = dict(object=obj, ok=False, error=(r or {}).get("error", f"{obj} not found"),
                            views=(r or {}).get("views", []), n_points=(r or {}).get("n_points", 0))
            continue
        T, m = T_of(r), mdl_of(r)
        tz = plane_z(floor, T[0, 3], T[1, 3])
        tz = lowest_z(r) if tz is None else tz
        d = dict(object=obj, ok=True, T_obj=T.round(6).tolist(), pose=pose_dict(T), tilt_deg=round(tilt(r, specs), 2),
                 table_z=round(tz, 4), base_above_table=round(float(T[2, 3]) - tz, 4),
                 size=[round(float(v), 4) for v in m.meta.get("size", m.size)], confidence=r["score"],
                 mask_score=r.get("mask_score"), mask_iou=r.get("mask_iou"),
                 n_points=r["n_points"], views=r["views"], runtime_s=r.get("runtime_s"),
                 fit=r.get("icp"), init=dict(sources=r.get("sources")), hypotheses=r.get("hypotheses", [])[:5])
        if specs[obj].get("role") == "container":
            d["drop_point"] = world_point(r, [0, 0, m.meta.get("rim_height", m.hi[2])]).round(4).tolist()
            d["opening"] = m.meta.get("inner_top", m.size[:2].tolist())
        out[obj] = d
    boxes = [o for o in objects if specs[o].get("role") == "container" and out[o]["ok"]]
    items = [o for o in objects if not specs[o].get("role") and out[o]["ok"]]
    for o in [o for o in objects if not specs[o].get("role")]:
        out[o]["in_bin"] = (any(inside(res[o], res[b]) for b in boxes) if out[o]["ok"] and boxes else None)
    rel = []
    free = [o for o in items if not out[o].get("in_bin")]
    for a in free:
        for b in free:
            ev = on_top_of(res[a], res[b]) if a != b else None
            if ev:
                ev["subject_base_above_table"] = out[a]["base_above_table"]
                rel.append(dict(subject=a, relation="on_top_of", object=b, evidence=ev))
    for o in [o for o in objects if not specs[o].get("role")]:
        out[o]["supported_by"] = [r["object"] for r in rel if r["subject"] == o]
        out[o]["supports"] = [r["subject"] for r in rel if r["object"] == o]
    return out, rel


# ---------------------------------------------------------------- vials scene -> /perceive_vials "results"
def vials_results(res, specs, objects, floor=None):
    """{vials[], rack{slots}, racks[], dishes[], tray, table_z} from the posed instances. Roles: holder (holes = slots),
    receptacle (inner_floor = dish), support (tray), items = objects without a role. Several holders: racks rack_1.. by
    decreasing y (slots rack_<k>_far_left ...), rack = rack_1; one holder: rack (slots rack_far_left ...) as before."""
    role = {o: specs[o].get("role") for o in objects}
    items = [r for o in objects if not role[o] for r in instances(res, o)]
    holders = [r for o in objects if role[o] == "holder" for r in instances(res, o)]
    recs = [r for o in objects if role[o] == "receptacle" for r in instances(res, o)]
    supports = [r for o in objects if role[o] == "support" for r in instances(res, o)]

    def axis_xy_at(r, z):
        """Where the item's up axis crosses height z (its centre xy when the axis is near horizontal)."""
        T = T_of(r)
        a = T[:3, :3] @ est.axis_vec(specs[r["object"]].get("up_axis", "z"))
        p = T[:3, 3]
        if abs(a[2]) < 0.3:
            return centre(r)[:2]
        return (p + a * (z - p[2]) / a[2])[:2]

    racks, slot_of = [], {}
    holders = sorted(holders, key=lambda h: -centre(h)[1])           # several holders: rack_1 = left-most (+y)
    for j, h in enumerate(holders):
        T, m = T_of(h), mdl_of(h)
        hname = "rack" if len(holders) == 1 else f"rack_{j + 1}"
        holes = [world_point(h, [hx, hy, m.hi[2]]) for hx, hy in m.meta.get("holes", [])]
        names = slot_names([p[:2] for p in holes]) if len(holes) == 4 else [f"slot_{i + 1}" for i in range(len(holes))]
        slots = []
        for name, p in zip(names, holes):
            name = hname + name[len("rack"):] if name.startswith("rack_") else f"{hname}_{name}"
            occ = [i for i, r in enumerate(items) if i not in slot_of and tilt(r, specs) >= LYING_MAX_DEG
                   and np.linalg.norm(axis_xy_at(r, p[2]) - p[:2]) < SLOT_TOL]
            for i in occ:
                slot_of[i] = name
            slots.append(dict(name=name, xy=p[:2].round(4).tolist(), occupied=bool(occ)))
        racks.append(dict(ok=True, name=hname, T_obj=T.round(6).tolist(), pose=pose_dict(T), size=m.meta.get("size", m.size.tolist()),
                          n_points=h["n_points"], views=h["views"], slots=slots, score=h["score"],
                          mask_score=h.get("mask_score"), mask_iou=h.get("mask_iou"), fit=h.get("icp")))
    rack = racks[0] if racks else dict(ok=False, error="holder not detected")
    dishes = []
    for d in recs:
        T, m = T_of(d), mdl_of(d)
        dishes.append(dict(T_obj=T.round(6).tolist(), pose=pose_dict(T), size=m.meta.get("size", m.size.tolist()),
                           inner_floor=m.meta.get("inner_floor", m.size[:2].tolist()), n_points=d["n_points"], views=d["views"],
                           score=d["score"],
                           mask_score=d.get("mask_score"), mask_iou=d.get("mask_iou"), fit=d.get("icp"), _r=d))
    for dd, n in zip(dishes, dish_names([np.array(dd["T_obj"])[:2, 3] for dd in dishes])):
        dd["name"] = n
    vials, k_table = [], 0
    order = sorted(range(len(items)), key=lambda i: (-centre(items[i])[0], -centre(items[i])[1]))
    for i in order:
        r = items[i]
        T, m = T_of(r), mdl_of(r)
        ctr = centre(r)
        tl = tilt(r, specs)
        slot = slot_of.get(i)
        dish = next((dd["name"] for dd in dishes if footprint_has(dd["_r"], ctr, half=np.array(dd["inner_floor"]) / 2)), None)
        if slot:
            loc, name = "rack", f"vial_{slot}"
        elif dish:
            loc, name = "dish", f"vial_in_{dish}"
        else:
            k_table += 1
            loc, name = "table", f"vial_on_table_{k_table}"
        top = world_point(r, m.hi[2] * est.axis_vec(specs[r["object"]].get("up_axis", "z")))
        vials.append(dict(name=name, location=loc, slot=slot, dish=dish, T_obj=T.round(6).tolist(), pose=pose_dict(T, yaw=False),
                          centre=ctr.round(4).tolist(), lying=bool(tl < LYING_MAX_DEG), tilt_deg=round(tl, 1), axis_from="pose",
                          cap_top_z=round(float(top[2]), 4), n_points=r["n_points"], views=r["views"], score=r["score"],
                          mask_score=r.get("mask_score"), mask_iou=r.get("mask_iou")))
    for dd in dishes:
        dd["occupied"] = any(v["dish"] == dd["name"] for v in vials)
        dd["on_support"] = any(footprint_has(s, centre(dd["_r"])) for s in supports)
        dd.pop("_r")
    tray = dict(ok=False, error="support not detected")
    if supports:
        s = supports[0]
        T, m = T_of(s), mdl_of(s)
        tray = dict(ok=True, T_obj=T.round(6).tolist(), pose=pose_dict(T), size=m.meta.get("size", m.size.tolist()),
                    n_points=s["n_points"], views=s["views"], score=s["score"],
                    mask_score=s.get("mask_score"), mask_iou=s.get("mask_iou"), fit=s.get("icp"))
    ref = np.array(rack["T_obj"])[:2, 3] if rack.get("ok") else (0.5, 0.0)
    tz = plane_z(floor, *ref)
    return dict(vials=vials, rack=rack, racks=racks, dishes=sorted(dishes, key=lambda d: d["name"]), tray=tray,
                table_z=round(tz if tz is not None else 0.0, 4), floor=floor,
                runtime_s=round(sum(float((res.get("_meta") or {}).get("per_object", {}).get(o, {}).get("s", 0.0)) for o in objects), 3))
