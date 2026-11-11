#!/usr/bin/env python3
"""Offline pose plan for the wrist-cam captures: ~28 joint configurations per arm from which the arm's wrist camera sees >= 4
desk tags at 15-40 cm, from varied heights / tilts / wrist rolls; collision-checked against the desk, the lightbox walls,
the other arm at HOME and itself (point samples of our URDF's collision meshes); poses ordered to keep travel short,
start + end at HOME; every joint-space segment is collision-checked too (the rig's FollowJointTrajectory interpolates
joints linearly).

  python3 calibration/plan.py [--per-arm 28] [--out calibration/poses.yaml] [--tags-from CAPTURE_DIR]

Tag positions: tags.yaml `nominal` (data/apriltag/placement.*); with --tags-from, the tag poses seen by the head cam in a
capture (head views; per-tag PnP with the URDF head-cam pose) replace the nominal ones (re-plan after the user placed the sheets).
"""
import argparse
import json
import math
import os

import numpy as np
import yaml
from scipy.spatial import cKDTree

import model as m

DESK_MARGIN = 0.03        # every moving collision point this far above the desk
TCP_MIN = 0.08            # TCP this far above the desk
WALLS = dict(x=(-0.40, 0.96), y=(-0.945, 0.76), z=(0.0, 0.75))   # lightbox inner (rig_geometry.json) minus 3 cm (elbows reach x -0.23 at HOME)
STAND = (-0.30, -0.15, -0.09, 0.07, 1.0)   # head-cam stand keep-out box (x0, x1, y0, y1, top z), camera at (-0.217, -0.024, 0.923)
OTHER_ARM = 0.05          # clearance to the other arm (at HOME)
SELF = 0.010              # self clearance (pairs already closer than 2 cm at HOME/zero are skipped, like SRDF adjacent pairs)
JOINT_MARGIN = 0.12       # rad inside the URDF limits
JOINT_BOX = np.array([1.3, 1.2, 1.2, 1.6, 1.3, 1.6])   # max |q - HOME| per joint (keeps wrist roll + steps moderate)
VIEW = dict(dmin=0.12, dmax=0.42, max_incidence=60.0, min_edge_px=18.0, border_px=25.0)
# Objects that may stay on the desk (--objects; last known, placement.png; off by default: user cleared the desk for CAL): keep 3 cm above.
OBJECTS = [(0.41, 0.77, -0.345, 0.115, 0.06), (0.49, 0.605, 0.21, 0.34, 0.13)]


class Collision:
    def __init__(self, C, n=350, seed=0):
        rng = np.random.default_rng(seed)
        self.C = C
        rig = C.rig
        self.groups = {}
        for a in m.ARMS:
            frames = [f"{a}_base_link"] + [f"{a}_link{i}" for i in range(1, 7)]
            pts = [[] for _ in frames]
            for ln, el in rig.links.items():
                if not (ln.startswith(a) or ln.startswith(m.WRIST_CAM[a] + "_")):
                    continue
                g = frames.index(rig.body_of(ln)) if rig.body_of(ln) in frames else None
                if ln == f"{a}_base_link":
                    g = 0
                if ln.endswith("gripper_link1") or ln.endswith("gripper_link2"):
                    g = 6
                if g is None:
                    continue
                for c in el.findall("collision"):
                    geo, o = c.find("geometry"), c.find("origin")
                    To = pk_tf(o)
                    if geo.find("mesh") is not None:
                        V = np.unique(m.pk.read_stl(m.pk.mesh_path(geo.find("mesh").get("filename"))).round(4), axis=0)
                        V = V[rng.choice(len(V), min(n * (8 if g == 6 else 1), len(V)), replace=False)]
                    elif geo.find("box") is not None:
                        s = np.array([float(v) for v in geo.find("box").get("size").split()])
                        V = (rng.random((150, 3)) - 0.5) * s           # surface samples: one axis snapped to a face
                        ax = rng.integers(3, size=150)
                        V[np.arange(150), ax] = np.sign(V[np.arange(150), ax]) * s[ax] / 2
                    else:
                        continue
                    V = V @ To[:3, :3].T + To[:3, 3]
                    Tg = m.inv(C.T0[frames[g]]) @ C.T0[ln]        # fingers CLOSED (the arms' state after start-up)
                    pts[g].append(V @ Tg[:3, :3].T + Tg[:3, 3])
            self.groups[a] = [np.vstack(p) if p else np.zeros((0, 3)) for p in pts]
        self.rest = {a: np.vstack(self.world(a, m.HOME)) for a in m.ARMS}
        self.rest_tree = {a: cKDTree(self.rest[a]) for a in m.ARMS}
        self.pairs = {}
        for a in m.ARMS:
            ok = []
            for i in range(7):
                for j in range(i + 2, 7):
                    d = min(self._d(self.world(a, q)[i], self.world(a, q)[j]) for q in (m.HOME, np.zeros(6)))
                    if d > 0.02:
                        ok.append((i, j))
            self.pairs[a] = ok

    @staticmethod
    def _d(A, B):
        return float(cKDTree(B).query(A, k=1)[0].min()) if len(A) and len(B) else 1.0

    def world(self, a, q):
        Ts = [self.C.base[a]] + self.C.links(a, q)
        return [P @ T[:3, :3].T + T[:3, 3] for P, T in zip(self.groups[a], Ts)]

    def check(self, a, q, desk_z, objects=True, tcp_min=TCP_MIN):
        """-> (ok, reason, clearances dict)."""
        lo, hi = self.C.lim[a][:, 0] + JOINT_MARGIN, self.C.lim[a][:, 1] - JOINT_MARGIN
        if np.any(q < lo) or np.any(q > hi) or np.any(np.abs(q - m.HOME) > JOINT_BOX):
            return False, "joint limit", {}
        W = self.world(a, q)
        mv = np.vstack(W[1:])
        tcp = (self.C.T_gb(a, q) @ self.C.tcp[a])[:3, 3]
        if tcp[2] < desk_z + tcp_min:
            return False, "tcp low", {}
        zmin = mv[:, 2].min() - desk_z
        if zmin < DESK_MARGIN:
            return False, "desk", {}
        for k, (lo_, hi_) in WALLS.items():
            c = "xyz".index(k)
            if mv[:, c].min() < lo_ or mv[:, c].max() > hi_:
                return False, "wall", {}
        for x0, x1, y0, y1, zt in [STAND] + (OBJECTS if objects else []):
            if True:
                inside = (mv[:, 0] > x0 - 0.03) & (mv[:, 0] < x1 + 0.03) & (mv[:, 1] > y0 - 0.03) & (mv[:, 1] < y1 + 0.03)
                if np.any(mv[inside, 2] < zt + 0.03):
                    return False, "object", {}
        o = "right" if a == "left" else "left"
        d_other = float(self.rest_tree[o].query(mv, k=1)[0].min())
        if d_other < OTHER_ARM:
            return False, "other arm", {}
        d_self = min((self._d(W[i], W[j]) for i, j in self.pairs[a]), default=1.0)
        if d_self < SELF:
            return False, "self", {}
        return True, "", dict(tcp_z=float(tcp[2] - desk_z), z_min=float(zmin), other=d_other, self=d_self)


def pk_tf(o):
    if o is None:
        return np.eye(4)
    f = lambda s: [float(v) for v in s.split()] if s else [0.0, 0.0, 0.0]
    return m.pk.tf(f(o.get("xyz")), f(o.get("rpy")))


def finger_hull(C, coll, a, info):
    """Image mask (uint8, 255 = own gripper: fingers open + closed, gripper base, mount) of the wrist cam (static)."""
    import cv2
    K, D = m.cam_KD(info)
    w, h = info["width"], info["height"]
    border = np.array([[u, v] for u in np.linspace(0, w - 1, 30) for v in (0, h - 1)] +
                      [[u, v] for u in (0, w - 1) for v in np.linspace(0, h - 1, 20)])
    lim = np.abs(m.undistort(border, K, D)).max(0) * 1.1          # normalized extent of the image (+10 %)
    T_c_l6 = m.inv(C.gb[a] @ C.cam[a])
    P = coll.groups[a][6] @ T_c_l6[:3, :3].T + T_c_l6[:3, 3]
    P = P[P[:, 2] > 0.005]
    P = P[(np.abs(P[:, 0] / P[:, 2]) < lim[0]) & (np.abs(P[:, 1] / P[:, 2]) < lim[1])]
    mask = np.zeros((h, w), np.uint8)
    for u, v in m.project(P, K, D):
        if -50 < u < w + 50 and -50 < v < h + 50:
            cv2.circle(mask, (int(round(u)), int(round(v))), 14, 255, -1)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))


def visible(T_wc, tagsT, sizes, info, hull=None, view=VIEW):
    """[(id, dist, incidence deg, min edge px)] of tags fully visible."""
    import cv2
    K, D = m.cam_KD(info)
    Tcw = m.inv(T_wc)
    out = []
    for tid, Tt in tagsT.items():
        Pw = m.tag_corners(sizes[tid]) @ Tt[:3, :3].T + Tt[:3, 3]
        Pc = Pw @ Tcw[:3, :3].T + Tcw[:3, 3]
        if np.any(Pc[:, 2] < 0.05):
            continue
        ctr = Pc.mean(0)
        d = float(np.linalg.norm(ctr))
        n = Tcw[:3, :3] @ Tt[:3, 2]
        inc = math.degrees(math.acos(max(-1, min(1, -n @ ctr / d))))
        if not (view["dmin"] <= d <= view["dmax"]) or inc > view["max_incidence"]:
            continue
        uv = m.project(Pc, K, D)
        b = view["border_px"]
        if np.any(uv < b) or np.any(uv[:, 0] > info["width"] - b) or np.any(uv[:, 1] > info["height"] - b):
            continue
        if hull is not None and any(hull[int(v), int(u)] for u, v in uv):
            continue
        edge = min(np.linalg.norm(uv[i] - uv[(i + 1) % 4]) for i in range(4))
        if edge < view["min_edge_px"]:
            continue
        out.append((tid, d, inc, float(edge)))
    return out


def look_at(c, p, roll):
    z = (p - c) / np.linalg.norm(p - c)
    ref = np.cross([0, 0, 1.0], z)
    ref = ref / np.linalg.norm(ref) if np.linalg.norm(ref) > 1e-6 else np.array([0, 1.0, 0])
    x = ref * math.cos(roll) + np.cross(z, ref) * math.sin(roll)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = c
    return T


def tags_from_head(capture, C, tags):
    """Tag world poses from the head-cam views of a capture (per-tag IPPE PnP with the URDF head-cam pose, averaged)."""
    import cv2
    cams, views = m.load_capture(capture)
    K, D = m.cam_KD(cams[m.HEAD_CAM])
    acc = {}
    for v in views:
        if v["cam"] != m.HEAD_CAM:
            continue
        for tid, uv in m.detect_view(capture, v, set(tags["size"])).items():
            n = m.undistort(uv, K, D)
            ok, rv, tv = cv2.solvePnP(m.tag_corners(tags["size"][tid]), n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                acc.setdefault(tid, []).append(C.head @ m.se3(np.r_[rv.ravel(), tv.ravel()]))
    out = {}
    for tid, Ts in acc.items():
        T = Ts[0].copy()
        T[:3, 3] = np.median([t[:3, 3] for t in Ts], 0)
        out[tid] = T
    return out


def plan_arm(a, C, coll, tagsT, sizes, info, n_pick, n_cand, rng, desk_z, objects, min_tags):
    base = C.base[a][:3, 3]
    reach = [t for t, T in tagsT.items() if np.linalg.norm(T[:2, 3] - base[:2]) < 0.62]
    hull = finger_hull(C, coll, a, info)
    cand, reasons = [], {}
    seeds = [m.HOME]
    home_cam = C.T_gb(a, m.HOME) @ C.cam[a]
    for k in range(n_cand):
        p = tagsT[reach[rng.integers(len(reach))]][:3, 3] + np.r_[rng.uniform(-0.05, 0.05, 2), 0]
        d, tilt = rng.uniform(0.16, 0.40), math.radians(rng.uniform(0, 45))
        az0 = math.atan2(base[1] - p[1], base[0] - p[0])
        az = az0 + math.radians(rng.uniform(-110, 110))
        c = p + d * np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        T_wc = look_at(c, p, math.radians(rng.uniform(-180, 180)))
        T_wc = min((T_wc @ m.rz(r) for r in (0, math.pi)), key=lambda T: m.pk.rot_err_deg(T[:3, :3], home_cam[:3, :3]))
        T_gb = T_wc @ m.inv(C.cam[a])
        best = None
        for s in [m.HOME] + [seeds[i] for i in rng.choice(len(seeds), min(3, len(seeds)), replace=False)]:
            q, ep, er = C.ik(a, T_gb, s)
            if ep < 2e-4 and er < 0.1:
                best = q
                break
        if best is None:
            reasons["ik"] = reasons.get("ik", 0) + 1
            continue
        ok, why, clr = coll.check(a, best, desk_z, objects)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        T_wc = C.T_gb(a, best) @ C.cam[a]
        vis = visible(T_wc, tagsT, sizes, info, hull)
        if len(vis) < min_tags:
            reasons["tags"] = reasons.get("tags", 0) + 1
            continue
        seeds.append(best)
        zc = T_wc[:3, 2]
        cand.append(dict(q=best, T_wc=T_wc, vis=vis, clr=clr, tilt=math.degrees(math.acos(-zc[2])),
                         height=float(T_wc[2, 3] - desk_z)))
    if not cand:
        raise SystemExit(f"{a}: no feasible view ({reasons})")
    # farthest-point selection over camera position, view axis, image roll (via the camera x axis) and joints
    F = np.array([np.r_[c["T_wc"][:3, 3] / 0.08, c["T_wc"][:3, 2] * 2.0, c["T_wc"][:3, 0] * 1.0, c["q"] / 0.35] for c in cand])
    pick = [int(np.argmax([len(c["vis"]) for c in cand]))]
    dmin = np.linalg.norm(F - F[pick[0]], axis=1)
    while len(pick) < min(n_pick, len(cand)):
        score = dmin * (1 + 0.05 * np.array([len(c["vis"]) for c in cand]))
        i = int(np.argmax(score))
        pick.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(F - F[i], axis=1))
    sel = [cand[i] for i in pick]
    return order_and_connect(a, C, coll, sel, desk_z, objects), dict(candidates=n_cand, feasible=len(cand), rejected=reasons)


def seg_ok(a, coll, q0, q1, desk_z, objects):
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / 0.04)))
    return all(coll.check(a, q0 + (q1 - q0) * s, desk_z, objects, tcp_min=0.05)[0] for s in np.linspace(0, 1, n + 1)[1:-1])


def order_and_connect(a, C, coll, sel, desk_z, objects):
    W = np.array([1.5, 1.5, 1.2, 1.0, 1.0, 0.7])
    dist = lambda p, q: float(np.max(np.abs(p - q) * W))
    Q = [c["q"] for c in sel]
    left, route, cur = list(range(len(Q))), [], m.HOME
    while left:                                   # nearest neighbour from HOME
        i = min(left, key=lambda k: dist(cur, Q[k]))
        route.append(i)
        left.remove(i)
        cur = Q[i]
    pts = lambda r: [m.HOME] + [Q[i] for i in r] + [m.HOME]
    cost = lambda r: sum(dist(p, q) for p, q in zip(pts(r)[:-1], pts(r)[1:]))
    improved = True
    while improved:                               # 2-opt
        improved = False
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                r2 = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                if cost(r2) < cost(route) - 1e-9:
                    route, improved = r2, True
    seq, cur = [], m.HOME
    for i in route:
        q = Q[i]
        if seg_ok(a, coll, cur, q, desk_z, objects):
            seq.append(dict(sel[i], capture=True))
        elif seg_ok(a, coll, cur, m.HOME, desk_z, objects) and seg_ok(a, coll, m.HOME, q, desk_z, objects):
            seq += [dict(q=m.HOME.copy(), capture=False), dict(sel[i], capture=True)]
        else:
            continue                              # unreachable without a planner: drop
        cur = q
    if not seg_ok(a, coll, cur, m.HOME, desk_z, objects):
        seq.append(dict(q=m.HOME.copy(), capture=False))  # (straight back is checked again in capture's dry run)
    return seq


def stats(a, seq, tagsT, vmax, settle):
    caps = [s for s in seq if s["capture"]]
    pts = [m.HOME] + [s["q"] for s in seq] + [m.HOME]
    dq = [np.abs(q1 - q0) for q0, q1 in zip(pts[:-1], pts[1:])]
    T = sum(max(3.0, d.max() / vmax) for d in dq) + len(caps) * settle
    q = np.array([s["q"] for s in caps])
    per_tag = {}
    for s in caps:
        for t in s["vis"]:
            per_tag[t[0]] = per_tag.get(t[0], 0) + 1
    ntags = [len(s["vis"]) for s in caps]
    d = [t[1] for s in caps for t in s["vis"]]
    roll = [math.degrees(math.atan2(s["T_wc"][2, 0], s["T_wc"][2, 1])) for s in caps]   # world-up direction in the image
    roll_bins = len({int((r + 180) // 45) % 8 for r in roll})
    return dict(poses=len(caps), waypoints=len(seq), tags_per_view=[int(min(ntags)), float(np.mean(ntags)), int(max(ntags))],
                tag_dist_m=[round(min(d), 3), round(float(np.median(d)), 3), round(max(d), 3)],
                cam_height_m=[round(min(s["height"] for s in caps), 3), round(max(s["height"] for s in caps), 3)],
                cam_tilt_deg=[round(min(s["tilt"] for s in caps), 1), round(max(s["tilt"] for s in caps), 1)],
                image_roll_45deg_bins_of_8=roll_bins,
                joint_range_rad=[round(float(v), 3) for v in np.ptp(q, 0)],
                tcp_z_min_m=round(min(s["clr"]["tcp_z"] for s in caps), 3),
                min_clear_m=dict(desk=round(min(s["clr"]["z_min"] for s in caps), 3),
                                 other_arm=round(min(s["clr"]["other"] for s in caps), 3),
                                 self=round(min(s["clr"]["self"] for s in caps), 3)),
                max_joint_step_rad=round(float(max(x.max() for x in dq)), 3),
                total_travel_rad=round(float(sum(x.sum() for x in dq)), 2), est_duration_s=round(T),
                views_per_tag={int(k): v for k, v in sorted(per_tag.items())},
                tags_never_seen=sorted(int(t) for t in tagsT if t not in per_tag))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-arm", type=int, default=28)
    ap.add_argument("--candidates", type=int, default=1500)
    ap.add_argument("--min-tags", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=list(m.ARMS))
    ap.add_argument("--objects", action="store_true", help="add keep-out boxes for the rack + black tray (desk not cleared)")
    ap.add_argument("--tags-from", help="capture dir with head-cam views: use the detected tag poses instead of the nominal ones")
    ap.add_argument("--vmax", type=float, default=0.15, help="rad/s, as capture.py moves")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(m.HERE, "poses.yaml"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    C, tags = m.Chains(), m.load_tags()
    tagsT = m.nominal_tags(tags)
    if a.tags_from:
        seen = tags_from_head(a.tags_from, C, tags)
        print(f"tags from {a.tags_from}: {len(seen)} seen by the head cam, {len(tagsT) - len(seen)} kept nominal")
        tagsT.update(seen)
    coll = Collision(C)
    cams = m.nominal_cameras()
    out = dict(generated_by="calibration/plan.py", seed=a.seed, tags_source=a.tags_from or "tags.yaml nominal",
               home=[float(v) for v in m.HOME], vmax=a.vmax, desk_z=tags["desk_z"], objects_keepout=a.objects,
               limits=dict(desk_margin=DESK_MARGIN, tcp_min=TCP_MIN, other_arm=OTHER_ARM, self=SELF, joint_margin=JOINT_MARGIN,
                           walls=WALLS, view=VIEW), arms={})
    for arm in a.arms:
        seq, info = plan_arm(arm, C, coll, tagsT, tags["size"], cams[m.WRIST_CAM[arm]], a.per_arm, a.candidates, rng,
                             tags["desk_z"], a.objects, a.min_tags)
        st = stats(arm, seq, tagsT, a.vmax, 3.0)
        st.update(info)
        print(arm, yaml.safe_dump(json.loads(json.dumps(st, default=float)), default_flow_style=None, width=150))
        out["arms"][arm] = dict(stats=st, sequence=[
            dict(q=[round(float(v), 5) for v in s["q"]], capture=bool(s["capture"]),
                 **({"tags": [int(t[0]) for t in s["vis"]], "cam_height": round(s["height"], 3), "tilt_deg": round(s["tilt"], 1)}
                    if s["capture"] else {})) for s in seq])
    with open(a.out, "w") as f:
        f.write("# GENERATED by calibration/plan.py (offline pose plan for capture.py). Joint values = commands [rad], joints 1-6.\n")
        yaml.safe_dump(out, f, default_flow_style=None, sort_keys=False, width=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
