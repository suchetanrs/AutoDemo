#!/usr/bin/env python3
"""Hover check of a calibration (laptop side): plan TCP hovers over desk-tag corners with the CALIBRATED model, then evaluate
the rig's hover capture (hover_rig.py) with the head cam (gripper silhouette vs the tag corner) and the wrist cam.

  python3 calibration/hover.py plan RESULT.yaml --arm left|right [--heights 0.03 0.015] [--n 7] [--out plan_<arm>.json]
  python3 calibration/hover.py eval RESULT.yaml CAPTURE_DIR [--out DIR]

Target: a tag corner c (fitted sheet pose); fingers straight down, closed; the FINGERTIPS (gripper_base z 0.138, 18 mm below
the tcp frame) h above c, i.e. tcp = c + (0, 0, h + 0.018). Commanded joints = IK on the calibrated chain (q_true), converted
to reported joints: q_true = q_rep + offset + c_sag * tau_gravity(q_rep) (fixed point). Every pose + joint-linear segment is
checked with plan.py's Collision on the calibrated chain (desk >= --desk-low at the hovers, 3 cm elsewhere; other arm at HOME;
self; walls; head-cam stand), the fingers must be visible from the head cam and >= 1 tag from the wrist cam at the low hover.
"""
import argparse
import copy
import json
import math
import os

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

import model as m
import plan as pl

TIP = 0.138 - 0.120          # fingertip below the tcp frame [m] (gripper_link1/2 meshes end at gripper_base z 0.138)
SAG_J = [2, 3]


def T_of(v):
    return m.pk.tf(v["xyz"], v["rpy"])


class Calib:
    """The calibrated rig from a fit.py calib_result.yaml (optionally with extra kinematic corrections)."""

    def __init__(self, path, C=None):
        self.y = y = yaml.safe_load(open(path))
        C = C or m.Chains(y.get("urdf", m.pk.URDF) if os.path.exists(y.get("urdf", "")) else m.pk.URDF)
        self.C0 = C
        Cc = copy.copy(C)
        Cc.base, Cc.cam, Cc.org, Cc.tcp = dict(C.base), dict(C.cam), dict(C.org), dict(C.tcp)
        self.tool = {a: np.zeros(3) for a in m.ARMS}
        Cc.head = T_of(y["head_cam"]["value"])
        if isinstance(y["left"].get("base"), dict):
            Cc.base["left"] = T_of(y["left"]["base"]["value"])
        self.off, self.sag = {}, {}
        for a in m.ARMS:
            self.off[a] = np.array(y[a]["joint_offsets_rad"]["value"])
            g = y[a].get("gravity_compliance")
            self.sag[a] = np.array(g["rad_per_Nm"]) if g else np.zeros(2)
            Cc.cam[a] = T_of(y[a]["wrist_cam"]["value"])
            kin = y[a].get("joint_origin_corrections")
            if kin:
                org = list(C.org[a])
                for k in range(6):
                    d = kin.get(f"joint{k + 1}")
                    if d:
                        org[k] = org[k] @ m.se3(np.r_[np.radians(d["rot_deg"]), 0.0, np.array(d["xyz_mm"]) * 1e-3])
                Cc.org[a] = org
            t = y[a].get("tool_offset")
            if t:
                Cc.tcp[a] = Cc.tcp[a].copy()
                Cc.tcp[a][:3, 3] += np.array(t["xyz_mm"]) * 1e-3   # tcp moves with the fingertips (cam unchanged)
                self.tool[a] = np.array(t["xyz_mm"]) * 1e-3
        self.C = Cc
        tags = m.load_tags()
        self.tags = tags
        self.tagT = {}
        for n, s in tags["sheets"].items():
            if n in y["tags"]:
                Ts = T_of(y["tags"][n]["value"])
                for tid, T in s["T_sheet_tag"].items():
                    self.tagT[tid] = Ts @ T
        self.sheet_of = {tid: n for n, s in tags["sheets"].items() for tid in s["ids"]}

    def corners(self, tid):
        T = self.tagT[tid]
        return m.tag_corners(self.tags["size"][tid]) @ T[:3, :3].T + T[:3, 3]

    def q_true(self, a, qr):
        qr = np.asarray(qr, float)
        q = qr + self.off[a]
        q[SAG_J] += self.sag[a] * self.C0.tau(a, qr)[SAG_J]
        return q

    def q_rep(self, a, qt):
        qt = np.asarray(qt, float)
        qr = qt - self.off[a]
        for _ in range(20):
            qr = qt - self.off[a] - np.r_[0, 0, self.sag[a] * self.C0.tau(a, qr)[SAG_J], 0, 0]
        return qr

    def tcp(self, a, qr):
        return self.C.T_gb(a, self.q_true(a, qr)) @ self.C.tcp[a]

    def T_wc(self, a, qr):
        return self.C.T_gb(a, self.q_true(a, qr)) @ self.C.cam[a]


def tcp_down(p, yaw):
    """tcp frame (z = approach = world down, x = jaw opening at yaw) at p."""
    z = np.array([0, 0, -1.0])
    x = np.array([math.cos(yaw), math.sin(yaw), 0])
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = p
    return T


# ---- head-cam visibility of the fingers ---------------------------------------------------------------------------------
def finger_points(C, a, n=1500, seed=0):
    """Points on the closed fingers in the gripper_base frame."""
    rng = np.random.default_rng(seed)
    out = []
    for ln in (f"{a}_gripper_link1", f"{a}_gripper_link2"):
        for c in C.rig.links[ln].findall("collision"):
            V = m.pk.read_stl(m.pk.mesh_path(c.find("geometry").find("mesh").get("filename")))
            V = V[rng.choice(len(V), min(n, len(V)), replace=False)]
            Tg = m.inv(C.T0[f"{a}_gripper_base"]) @ C.T0[ln]
            out.append(V @ Tg[:3, :3].T + Tg[:3, 3])
    P = np.vstack(out)
    return P[P[:, 2] > 0.105]                  # the lower 3.3 cm (the part the head-cam measurement uses)


def head_visible(C, coll, a, q_true, fp, info):
    """Fraction of finger points not hidden (in the head cam) by the rest of either arm (other arm at HOME)."""
    K, D = m.cam_KD(info)
    Tcw = m.inv(C.head)
    Tgb = C.T_gb(a, q_true)
    F = fp @ Tgb[:3, :3].T + Tgb[:3, 3]
    W = coll.world(a, q_true)
    O = np.vstack(W[:6] + [coll.rest["right" if a == "left" else "left"]])
    # gripper body (group 6) minus the fingers: points above the finger root (gripper_base z < 0.0615 + 0.01)
    g6 = W[6]
    g6_local = (g6 - Tgb[:3, 3]) @ Tgb[:3, :3]
    O = np.vstack([O, g6[g6_local[:, 2] < 0.065]])
    Fc, Oc = F @ Tcw[:3, :3].T + Tcw[:3, 3], O @ Tcw[:3, :3].T + Tcw[:3, 3]
    uf, uo = m.project(Fc, K, D), m.project(Oc, K, D)
    tree = cKDTree(uo)
    hid = 0
    for k, nb in enumerate(tree.query_ball_point(uf, 4.0)):
        if nb and np.min(Oc[nb, 2]) < Fc[k, 2] - 0.01:
            hid += 1
    inside = np.all((uf > 5) & (uf < [info["width"] - 5, info["height"] - 5]), 1).mean()
    return float(1 - hid / len(F)) * float(inside)


# ---- plan ---------------------------------------------------------------------------------------------------------------
def plan_cmd(a):
    cal = Calib(a.result)
    C = cal.C
    coll = pl.Collision(C)
    cams = m.nominal_cameras()
    arm, other = a.arm, ("right" if a.arm == "left" else "left")
    fp = finger_points(C, arm)
    hull = pl.finger_hull(C, coll, arm, cams[m.WRIST_CAM[arm]])
    desk_z = float(np.median([T[2, 3] for tid, T in cal.tagT.items() if cal.sheet_of[tid].startswith("BOARD")]))
    print(f"desk (board tags) z {desk_z:.4f} in the calibrated world")
    boards = {"left": ["BOARD_B", "BOARD_A"], "right": ["BOARD_C", "BOARD_A"]}[arm]
    cand = []
    for tid, T in cal.tagT.items():
        if cal.sheet_of[tid] not in boards:
            continue
        for k, c in enumerate(cal.corners(tid)):
            if a.targets and f"{tid}:{k}" not in a.targets:
                continue
            cand.append((tid, k, c))
    home_q = m.HOME

    def check_pose(qt, desk_margin, tcp_min):
        old = pl.DESK_MARGIN
        pl.DESK_MARGIN = desk_margin
        try:
            return coll.check(arm, qt, desk_z, objects=False, tcp_min=tcp_min)
        finally:
            pl.DESK_MARGIN = old

    def seg(q0, q1, desk_margin):
        n = max(2, int(np.ceil(np.abs(q1 - q0).max() / 0.02)))
        return all(check_pose(q0 + (q1 - q0) * s, desk_margin, 0.0)[0] for s in np.linspace(0, 1, n + 1)[1:-1])

    feas = []
    rng = np.random.default_rng(0)
    for tid, k, c in cand:
        opts = []
        for yaw in np.radians(np.arange(-180, 180, 15)):
            sol = []
            seed = home_q
            for h in [0.08] + list(a.heights):
                Tt = tcp_down(c + [0, 0, h + TIP], yaw)
                q, ep, er = C.ik(arm, Tt, seed, frame="tcp")
                if ep > 2e-4 or er > 0.1:
                    q, ep, er = C.ik(arm, Tt, home_q, frame="tcp")
                if ep > 2e-4 or er > 0.1:
                    break
                ok, why, clr = check_pose(q, 0.03 if h >= 0.08 else a.desk_low, 0.0)
                if not ok:
                    break
                sol.append((h, q, clr))
                seed = q
            if len(sol) < 1 + len(a.heights):
                continue
            q_lo = sol[-1][1]
            vis = head_visible(C, coll, arm, q_lo, fp, cams[m.HEAD_CAM])
            if vis < 0.55:
                continue
            T_wc = C.T_gb(arm, q_lo) @ C.cam[arm]
            wv = pl.visible(T_wc, cal.tagT, cal.tags["size"], cams[m.WRIST_CAM[arm]], hull,
                            dict(pl.VIEW, dmin=0.04, min_edge_px=12.0, max_incidence=70.0))
            if len(wv) < 1:
                continue
            cost = float(np.abs((sol[0][1] - home_q) * [1, 1, 1, 1, 1, 0.5]).sum()) - 2.0 * vis
            opts.append(dict(tid=tid, corner=k, c=c, yaw=yaw, sol=sol, vis=vis, wrist_tags=[t[0] for t in wv], cost=cost))
        if opts:
            best = min(opts, key=lambda o: o["cost"])
            if a.alt_yaw:                          # best option with the jaw yaw >= alt_yaw deg away from the default one
                far = [o for o in opts if abs((math.degrees(o["yaw"] - best["yaw"]) + 180) % 360 - 180) >= a.alt_yaw]
                best = min(far, key=lambda o: o["cost"]) if far else None
            if best:
                feas.append(best)
    print(f"{arm}: {len(feas)} feasible corners of {len(cand)}")
    if not feas:
        raise SystemExit("no feasible target")
    # spread: farthest point in xy, at least 2 per board, start with the most-outer corner of the first board
    P = np.array([f["c"][:2] for f in feas])
    sh = [cal.sheet_of[f["tid"]] for f in feas]
    first = boards[0]
    i0 = max((i for i in range(len(feas)) if sh[i] == first), key=lambda i: np.linalg.norm(P[i] - P.mean(0)))
    pick = [i0]
    dmin = np.linalg.norm(P - P[i0], axis=1)
    while len(pick) < min(a.n, len(feas)):
        cnt = {b: sum(sh[i] == b for i in pick) for b in boards}
        bonus = np.array([0.03 if cnt.get(s, 0) < 2 else 0 for s in sh])
        i = int(np.argmax(dmin + bonus))
        pick.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(P - P[i], axis=1))
    # order: nearest neighbour from HOME in joint space of the pre-pose
    sel = [feas[i] for i in pick]
    order, cur = [], home_q
    while sel:
        j = min(range(len(sel)), key=lambda j: np.abs(sel[j]["sol"][0][1] - cur).max())
        order.append(sel.pop(j))
        cur = order[-1]["sol"][0][1]
    steps, cur = [], np.array(home_q)
    for t in order:
        pre = t["sol"][0][1]
        if not seg(cur, pre, 0.03):
            if seg(cur, home_q, 0.03) and seg(np.array(home_q), pre, 0.03):
                steps.append(dict(label="home", q_true=list(home_q), capture=False, home=True))
            else:
                print(f"skip target tag {t['tid']} corner {t['corner']}: no free joint-linear path")
                continue
        ok = True
        prev = pre
        for h, q, clr in t["sol"][1:]:
            ok &= seg(prev, q, a.desk_low)
            prev = q
        if not ok:
            print(f"skip target tag {t['tid']} corner {t['corner']}: descent path collides")
            continue
        lab = f"{arm}_t{t['tid']}c{t['corner']}"
        steps.append(dict(label=f"{lab}_pre", q_true=pre.tolist(), capture=False))
        for h, q, clr in t["sol"][1:]:
            steps.append(dict(label=f"{lab}_h{int(round(h * 1000))}", q_true=q.tolist(), capture=True, height=h, tid=int(t["tid"]),
                              corner=int(t["corner"]), c=t["c"].tolist(), yaw_deg=round(math.degrees(t["yaw"]), 1),
                              head_vis=round(t["vis"], 2), wrist_tags=[int(x) for x in t["wrist_tags"]],
                              clear=dict(desk=round(clr["z_min"], 4), other=round(clr["other"], 4), self=round(clr["self"], 4))))
        steps.append(dict(label=f"{lab}_pre", q_true=pre.tolist(), capture=False))
        cur = pre
    if not seg(cur, np.array(home_q), 0.03):
        print("WARNING: last pre -> HOME segment not free; route via a raised pose needed")
    steps.append(dict(label="home", q_true=list(home_q), capture=False, home=True))
    for s in steps:
        s["q_cmd"] = (list(home_q) if s.get("home") else cal.q_rep(arm, s["q_true"]).tolist())
    out = dict(generated_by="calibration/hover.py plan", result=os.path.abspath(a.result), arm=arm, home=list(home_q),
               heights=a.heights, tip_below_tcp=TIP, desk_z=desk_z, desk_low=a.desk_low, steps=steps)
    json.dump(out, open(a.out or f"hover_plan_{arm}.json", "w"), indent=1)
    for s in steps:
        if s["capture"]:
            print(f"  {s['label']:22s} c=({s['c'][0]:.3f},{s['c'][1]:.3f},{s['c'][2]:.3f}) yaw {s['yaw_deg']:6.1f} head_vis {s['head_vis']:.2f} "
                  f"wrist tags {s['wrist_tags']} desk clr {s['clear']['desk'] * 100:.1f} cm other {s['clear']['other'] * 100:.1f} cm")
    print("wrote", a.out or f"hover_plan_{arm}.json", f"({len(steps)} steps)")


# ---- eval ---------------------------------------------------------------------------------------------------------------
def gripper_points(C, a, n=4000, seed=1):
    """Dense points on the gripper (base + closed fingers + camera mount) in the gripper_base frame, with a 'finger' flag."""
    rng = np.random.default_rng(seed)
    P, F = [], []
    for ln, el in C.rig.links.items():
        if C.rig.body_of(ln) != f"{a}_link6" and not ln.startswith(m.WRIST_CAM[a]) and ln not in (f"{a}_gripper_link1", f"{a}_gripper_link2"):
            continue
        for c in el.findall("collision") + el.findall("visual"):
            g = c.find("geometry").find("mesh")
            if g is None:
                continue
            V = m.pk.read_stl(m.pk.mesh_path(g.get("filename"))).reshape(-1, 3, 3)
            # area-weighted surface samples
            A = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)
            k = rng.choice(len(V), n, p=A / A.sum())
            u, v = rng.random(n), rng.random(n)
            f = u + v > 1
            u[f], v[f] = 1 - u[f], 1 - v[f]
            S = V[k, 0] + u[:, None] * (V[k, 1] - V[k, 0]) + v[:, None] * (V[k, 2] - V[k, 0])
            o = c.find("origin")
            S = S @ pl.pk_tf(o)[:3, :3].T + pl.pk_tf(o)[:3, 3]
            Tg = m.inv(C.T0[f"{a}_gripper_base"]) @ C.T0[ln]
            P.append(S @ Tg[:3, :3].T + Tg[:3, 3])
            F.append(np.full(n, "gripper_link" in ln))
            break
    return np.vstack(P), np.concatenate(F)


def load_img(d, files):
    ims = [cv2.imread(os.path.join(d, f)).astype(np.float32) for f in files]
    return np.mean(ims, 0)


def head_measure(cal, a, view, ref, img, K, D, gp, gflag, dbg=None):
    """Gripper shift in the head image (silhouette of the calibrated model vs |img - ref|), corrected by the tag-corner
    shift (observed vs calibrated head-cam projection) -> (dx, dy) on the horizontal plane at the fingertip [m] + info."""
    C = cal.C
    qr = np.array(view["q"][a])
    Tgb = C.T_gb(a, cal.q_true(a, qr))
    Pw = gp @ Tgb[:3, :3].T + Tgb[:3, 3]
    Tcw = m.inv(C.head)
    uv = m.project(Pw @ Tcw[:3, :3].T + Tcw[:3, 3], K, D)
    tid, k = view["target"]["tid"], view["target"]["corner"]
    c_w = cal.corners(tid)[k]
    c_pred = m.project((c_w @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    det = m.detect(cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY), set(cal.tagT), m.HEAD_UPSCALE)
    dl = []
    for t, uvt in det.items():                 # local head-cam shift: observed - predicted corners of tags within 12 cm
        W = cal.corners(t)
        near = np.linalg.norm(W[:, :2] - c_w[:2], axis=1) < 0.12
        if near.any():
            pr = m.project(W @ Tcw[:3, :3].T + Tcw[:3, 3], K, D)
            dl += list((uvt - pr)[near])
    if len(dl) < 4:
        return None
    delta = np.median(dl, 0)
    c_obs = c_pred + delta
    # model mask (fingers + lower gripper) in the image, shifted by delta
    h, w = ref.shape[:2]
    low = gp[:, 2] > 0.04                      # lower gripper (gripper_base z > 4 cm: fingers + the jaw housing)
    uv = uv[low]
    fu = uv
    x0, y0 = np.floor(fu.min(0) - 25).astype(int)
    x1, y1 = np.ceil(fu.max(0) + 25).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    # observed silhouette: colour difference
    dif = np.abs(img - ref).max(2)
    win = dif[y0:y1, x0:x1]
    obs = (win > 40).astype(np.uint8)
    obs = cv2.morphologyEx(obs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    obs = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m0 = np.zeros_like(obs)
    for u_, v_ in uv + delta - [x0, y0]:
        if 0 <= u_ < x1 - x0 and 0 <= v_ < y1 - y0:
            m0[int(v_), int(u_)] = 1
    m0 = cv2.dilate(m0, np.ones((31, 31), np.uint8))
    ncc, lab = cv2.connectedComponents(obs)
    keep = [i for i in range(1, ncc) if (m0[lab == i]).any()]
    obs = np.isin(lab, keep).astype(np.uint8)

    S4, PAD = 4, 30                            # model mask rendered once at 4x on a padded canvas, shifted by slicing
    hh, ww = y1 - y0, x1 - x0
    big = np.zeros(((hh + 2 * PAD) * S4, (ww + 2 * PAD) * S4), np.uint8)
    p = (uv + delta - [x0 - PAD, y0 - PAD] + 0.5) * S4 - 0.5
    p = p[(p[:, 0] > -10) & (p[:, 1] > -10) & (p[:, 0] < big.shape[1] + 10) & (p[:, 1] < big.shape[0] + 10)]
    for u_, v_ in p:
        cv2.circle(big, (int(round(u_)), int(round(v_))), 2 * S4, 1, -1)
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, np.ones((5 * S4, 5 * S4), np.uint8))
    obs4 = cv2.resize(obs, (ww * S4, hh * S4), interpolation=cv2.INTER_NEAREST).astype(bool)
    n_obs = obs4.sum()

    def render4(shift):
        du, dv = int(round(shift[0] * S4)), int(round(shift[1] * S4))
        return big[PAD * S4 - dv:PAD * S4 - dv + hh * S4, PAD * S4 - du:PAD * S4 - du + ww * S4].astype(bool)

    def render(shift):
        return cv2.resize(render4(shift).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) > 0

    best = None
    for rng_, st in ((24, 1.0), (1.5, 0.25)):
        c0 = np.zeros(2) if best is None else best[1]
        for du in np.arange(-rng_, rng_ + 1e-9, st):
            for dv in np.arange(-rng_, rng_ + 1e-9, st):
                sh = c0 + [du, dv]
                mk = render4(sh)
                inter = float(np.count_nonzero(mk & obs4))
                iou = inter / max(float(mk.sum() + n_obs - inter), 1)
                if best is None or iou > best[0]:
                    best = (iou, sh)
    iou, s = best
    # px shift -> horizontal metric shift at the fingertip
    tip = Tgb @ np.r_[0, 0, 0.138, 1]
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(3)
        e[j] = 1e-3
        p0 = m.project(((tip[:3]) @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
        p1 = m.project(((tip[:3] + e) @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
        J[:, j] = (p1 - p0) / 1e-3
    dxy = np.linalg.solve(J, s)
    # z sensitivity (px per m of a vertical error) for reporting the xy/z coupling
    p0 = m.project((tip[:3] @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    pz = m.project(((tip[:3] + [0, 0, 1e-3]) @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    xy_per_z = np.linalg.solve(J, (pz - p0) / 1e-3)
    if dbg is not None:
        vis = img.copy().astype(np.uint8)
        mk = render(s).astype(np.uint8)
        crop = vis[y0:y1, x0:x1]
        crop[obs > 0] = (0.5 * crop[obs > 0] + [0, 0, 120]).astype(np.uint8)
        cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(crop, cnt, -1, (0, 255, 0), 1)
        m0 = render(np.zeros(2)).astype(np.uint8)
        cnt0, _ = cv2.findContours(m0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(crop, cnt0, -1, (255, 128, 0), 1)
        cv2.circle(vis, tuple(int(round(v)) for v in c_obs), 3, (0, 0, 255), -1)
        big = cv2.resize(vis[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(dbg, big)
    return dict(shift_px=s.tolist(), delta_px=delta.tolist(), iou=iou, n_delta=len(dl), dxy_mm=(dxy * 1e3).tolist(),
                xy_per_z_mm_per_mm=xy_per_z.tolist(), px_per_mm=float(np.sqrt(abs(np.linalg.det(J))) / 1e3))


def arm_points(C, a, n=3000, seed=2):
    """Surface samples of the whole arm (visual meshes) per body: {body frame name: (N, 3) in that frame}; fingers closed,
    expressed in gripper_base like the gripper. Bodies: <a>_link1..6 and <a>_gripper_base (incl. fingers + wrist camera)."""
    rng = np.random.default_rng(seed)
    out = {}
    bodies = [f"{a}_link{i}" for i in range(1, 6)]
    for ln, el in C.rig.links.items():
        if not (ln.startswith(a + "_") or ln.startswith(m.WRIST_CAM[a] + "_")):
            continue
        b = C.rig.body_of(ln)
        if ln in (f"{a}_gripper_link1", f"{a}_gripper_link2") or b == f"{a}_link6" or ln.startswith(m.WRIST_CAM[a]):
            b = f"{a}_gripper_base"
        elif b not in bodies:
            continue
        for c in el.findall("visual"):
            g = c.find("geometry").find("mesh")
            if g is None:
                continue
            V = m.pk.read_stl(m.pk.mesh_path(g.get("filename"))).reshape(-1, 3, 3)
            A = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)
            k = rng.choice(len(V), n, p=A / A.sum())
            u, v = rng.random(n), rng.random(n)
            f = u + v > 1
            u[f], v[f] = 1 - u[f], 1 - v[f]
            S = V[k, 0] + u[:, None] * (V[k, 1] - V[k, 0]) + v[:, None] * (V[k, 2] - V[k, 0])
            o = c.find("origin")
            S = S @ pl.pk_tf(o)[:3, :3].T + pl.pk_tf(o)[:3, 3]
            Tg = m.inv(C.T0[b]) @ C.T0[ln]
            out.setdefault(b, []).append(S @ Tg[:3, :3].T + Tg[:3, 3])
    return {b: np.vstack(v) for b, v in out.items()}


def head_measure_edge(cal, a, view, ref, img, K, D, ap, dbg=None):
    """Like head_measure, but fits only the BOUNDARY of the whole-arm model silhouette near the fingers (where the outside is
    the desk) to the edges of |img - ref| (truncated distance transform, 2x resolution, 0.25 px grid)."""
    C = cal.C
    qr = np.array(view["q"][a])
    qt = cal.q_true(a, qr)
    L = C.links(a, qt)
    Tgb = L[-1] @ C.gb[a]
    Tcw = m.inv(C.head)
    W, isg = [], []
    for b, P in ap.items():
        T = Tgb if b.endswith("gripper_base") else L[int(b[-1]) - 1]
        if b.endswith("gripper_base"):
            P = P + cal.tool[a]
        W.append(P @ T[:3, :3].T + T[:3, 3])
        isg.append(np.full(len(P), b.endswith("gripper_base")))
    W, isg = np.vstack(W), np.concatenate(isg)
    uv = m.project(W @ Tcw[:3, :3].T + Tcw[:3, 3], K, D)
    tid, k = view["target"]["tid"], view["target"]["corner"]
    c_w = cal.corners(tid)[k]
    c_pred = m.project((c_w @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    det = m.detect(cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY), set(cal.tagT), m.HEAD_UPSCALE)
    dl = []
    for t, uvt in det.items():
        Wt = cal.corners(t)
        near = np.linalg.norm(Wt[:, :2] - c_w[:2], axis=1) < 0.12
        if near.any():
            dl += list((uvt - m.project(Wt @ Tcw[:3, :3].T + Tcw[:3, 3], K, D))[near])
    if len(dl) < 4:
        return None
    delta = np.median(dl, 0)
    uv = uv + delta
    tip = Tgb @ np.r_[np.array([0, 0, 0.138]) + cal.tool[a], 1]
    tip_uv = m.project((tip[:3] @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0] + delta
    h, w = ref.shape[:2]
    R = 70                                       # window half size [px] around the fingertip
    x0, y0 = int(max(tip_uv[0] - R, 0)), int(max(tip_uv[1] - R, 0))
    x1, y1 = int(min(tip_uv[0] + R, w)), int(min(tip_uv[1] + R * 0.6, h))
    S2, PAD = 2, 40
    hh, ww = y1 - y0, x1 - x0
    mk = np.zeros(((hh + 2 * PAD) * S2, (ww + 2 * PAD) * S2), np.uint8)
    p = (uv - [x0 - PAD, y0 - PAD] + 0.5) * S2 - 0.5
    sel = (p[:, 0] > -20) & (p[:, 1] > -20) & (p[:, 0] < mk.shape[1] + 20) & (p[:, 1] < mk.shape[0] + 20)
    for u_, v_ in p[sel]:
        cv2.circle(mk, (int(round(u_)), int(round(v_))), 3 * S2, 1, -1)
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7 * S2, 7 * S2), np.uint8))
    cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnt:
        return None
    B = np.vstack([c.reshape(-1, 2) for c in cnt]).astype(float)
    B = (B + 0.5) / S2 - 0.5 - PAD               # window pixels
    B = B[(B[:, 0] > 2) & (B[:, 1] > 2) & (B[:, 0] < ww - 3) & (B[:, 1] < hh - 3)]
    dif = np.abs(img - ref).max(2)[y0:y1, x0:x1]
    obs = (dif > 40).astype(np.uint8)
    obs = cv2.morphologyEx(obs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    obs = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    obs2 = cv2.resize(obs, (ww * S2, hh * S2), interpolation=cv2.INTER_NEAREST)
    edge = cv2.morphologyEx(obs2, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    dt = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 3) / S2
    TR = 6.0

    def cost(sh):
        q = (B + sh + 0.5) * S2 - 0.5
        mx = cv2.remap(dt, q[:, 0].astype(np.float32).reshape(1, -1), q[:, 1].astype(np.float32).reshape(1, -1),
                       cv2.INTER_LINEAR, borderValue=TR).ravel()
        return float(np.mean(np.minimum(mx, TR) ** 2))
    best = None
    for rng_, st in ((20, 1.0), (1.5, 0.25)):
        c0 = np.zeros(2) if best is None else best[1]
        for du in np.arange(-rng_, rng_ + 1e-9, st):
            for dv in np.arange(-rng_, rng_ + 1e-9, st):
                sh = c0 + [du, dv]
                cst = cost(sh)
                if best is None or cst < best[0]:
                    best = (cst, sh)
    cst, s_ = best
    inl = float(np.mean(cv2.remap(dt, ((B + s_ + 0.5) * S2 - 0.5)[:, 0].astype(np.float32).reshape(1, -1),
                                  ((B + s_ + 0.5) * S2 - 0.5)[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                                  borderValue=TR).ravel() < 1.5))
    J = np.zeros((2, 2))
    p0 = m.project((tip[:3] @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    for j in range(2):
        e = np.zeros(3)
        e[j] = 1e-3
        J[:, j] = (m.project(((tip[:3] + e) @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0] - p0) / 1e-3
    pz = m.project(((tip[:3] + [0, 0, 1e-3]) @ Tcw[:3, :3].T + Tcw[:3, 3])[None], K, D)[0]
    dxy = np.linalg.solve(J, s_)
    if dbg is not None:
        vis = img[y0:y1, x0:x1].copy().astype(np.uint8)
        vis[edge[::S2, ::S2] > 0] = (0, 0, 255)
        vis = cv2.resize(vis, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        for P_, col in ((B, (255, 128, 0)), (B + s_, (0, 255, 0))):
            for u_, v_ in (P_ + 0.5) * 4 - 0.5:
                cv2.circle(vis, (int(u_), int(v_)), 1, col, -1)
        cv2.circle(vis, tuple(int((v - o + 0.5) * 4) for v, o in zip(c_pred + delta, (x0, y0))), 5, (255, 0, 255), -1)
        cv2.circle(vis, tuple(int((v - o + 0.5) * 4) for v, o in zip(tip_uv + s_, (x0, y0))), 5, (0, 255, 255), 2)
        cv2.imwrite(dbg, vis)
    return dict(shift_px=s_.tolist(), delta_px=delta.tolist(), tip_obs_px=(tip_uv + s_).tolist(), cost=cst, inlier=inl, n_delta=len(dl), dxy_mm=(dxy * 1e3).tolist(),
                xy_per_z_mm_per_mm=np.linalg.solve(J, (pz - p0) / 1e-3).tolist(), px_per_mm=float(np.sqrt(abs(np.linalg.det(J))) / 1e3),
                iou=inl)


def wrist_measure(cal, a, view, d, K, D):
    """Detected tags in the wrist view vs the calibrated prediction: rms px + mm; and the target corner in the tcp frame
    from a PnP of the whole board (all its visible tags) with the calibrated wrist-cam pose."""
    qr = np.array(view["q"][a])
    T_wc = cal.T_wc(a, qr)
    Tcw = m.inv(T_wc)
    det = m.detect_view(d, view, set(cal.tagT))
    if not det:
        return None
    errs, P, N = [], [], []
    tid0 = view["target"]["tid"]
    sheet = cal.sheet_of[tid0]
    for tid, uv in det.items():
        W = cal.corners(tid)
        Pc = W @ Tcw[:3, :3].T + Tcw[:3, 3]
        pr = m.project(Pc, K, D)
        e = np.linalg.norm(pr - uv, axis=1)
        errs += list(zip(e, e * Pc[:, 2] / K[0, 0] * 1e3))
        if cal.sheet_of[tid] == sheet:
            P.append(cal.tagT[tid])
            N.append((tid, m.undistort(uv, K, D)))
    out = dict(n_tags=len(det), rms_px=float(np.sqrt(np.mean([e[0] ** 2 for e in errs]))),
               rms_mm=float(np.sqrt(np.mean([e[1] ** 2 for e in errs]))))
    if N:
        # board pose in the camera (all its visible tags), corner of the target in the camera -> tcp frame
        Ts = cal.tagT[tid0] @ np.eye(4)
        obj = np.vstack([m.tag_corners(cal.tags["size"][t]) @ (m.inv(Ts) @ cal.tagT[t])[:3, :3].T + (m.inv(Ts) @ cal.tagT[t])[:3, 3]
                         for t, _ in N])
        img = np.vstack([n for _, n in N])
        T0 = Tcw @ Ts
        rv0 = cv2.Rodrigues(T0[:3, :3])[0]
        ok, rv, tv = cv2.solvePnP(obj, img, np.eye(3), None, rv0, T0[:3, 3].reshape(3, 1).copy(), True, cv2.SOLVEPNP_ITERATIVE)
        Tct = m.se3(np.r_[rv.ravel(), tv.ravel()])
        c_cam = Tct @ np.r_[m.tag_corners(cal.tags["size"][tid0])[view["target"]["corner"]], 1]
        T_tcp = cal.tcp(a, qr)
        c_w_meas = T_wc @ c_cam                                # corner where the wrist cam sees it (world, calibrated)
        c_w = cal.corners(tid0)[view["target"]["corner"]]
        # corner in the tcp frame: measured (wrist cam) vs nominal target
        e_w = c_w_meas[:3] - c_w
        out.update(target_seen=tid0 in det, board_tags=len(N), corner_err_world_mm=(e_w * 1e3).tolist(),
                   tip_height_mm=float((T_tcp[2, 3] - TIP - c_w_meas[2]) * 1e3))
    return out


def eval_cmd(a):
    cal = Calib(a.result)
    cams, views = m.load_capture(a.capture)
    out = a.out or os.path.join(a.capture, "eval")
    os.makedirs(out, exist_ok=True)
    K, D = m.cam_KD(cams[m.HEAD_CAM])
    refs = [v for v in views if v.get("kind") == "ref" and v["cam"] == m.HEAD_CAM]
    heads = [v for v in views if v["cam"] == m.HEAD_CAM]
    bg = np.median([load_img(a.capture, v["images"]) for v in heads], 0) if a.bg == "median" else None
    gp = {}
    rows = []
    for v in views:
        if v.get("kind") != "hover":
            continue
        a_ = v["arm"]
        if a_ not in gp:
            gp[a_] = gripper_points(cal.C, a_)
        row = dict(q=list(v["q"][a_]), label=v["id"].split("_cam_")[0], yaw=v["target"]["yaw_deg"], arm=a_, height=v["target"]["height"], tid=v["target"]["tid"], corner=v["target"]["corner"])
        # (c) joints
        qc, qm = np.array(v["q_cmd"]), np.array(v["q"][a_])
        row["dq_cmd_meas_max_rad"] = float(np.abs(qc - qm).max())
        row["dq_first_max_rad"] = float(np.abs(qc - np.array(v["q_first"])).max()) if v.get("q_first") else None
        T_pred = cal.tcp(a_, qm)
        T_cmd = cal.tcp(a_, qc)
        tgt = np.array(v["target"]["c"]) + [0, 0, v["target"]["height"] + TIP]
        row["model_tcp_err_mm"] = ((T_pred[:3, 3] - tgt) * 1e3).tolist()        # tracking only (model at measured joints vs target)
        if v.get("q_first"):
            row["model_tcp_err_first_mm"] = ((cal.tcp(a_, np.array(v["q_first"]))[:3, 3] - tgt) * 1e3).tolist()
        # (a) head cam
        hv = next((x for x in views if x.get("kind") == "hover" and x["label"] == v["label"] and x["cam"] == m.HEAD_CAM), None)
        if v["cam"] == m.HEAD_CAM:
            ref = min(refs, key=lambda r: abs(r["stamp"] - v["stamp"]))
            refimg = bg if bg is not None else load_img(a.capture, ref["images"])
            if a.method == "edge":
                ap_ = gp.setdefault(("arm", a_), arm_points(cal.C, a_))
                hm = head_measure_edge(cal, a_, v, refimg, load_img(a.capture, v["images"]), K, D, ap_,
                                       dbg=os.path.join(out, f"{row['label']}_head.png"))
            else:
                hm = head_measure(cal, a_, v, refimg, load_img(a.capture, v["images"]), K, D,
                                  *gp[a_], dbg=os.path.join(out, f"{row['label']}_head.png"))
            if hm:
                # true tcp - target = model tcp(q_meas) - target + measured shift (model -> observed)
                hm["tcp_err_xy_mm"] = (np.array(row["model_tcp_err_mm"][:2]) + hm["dxy_mm"]).tolist()
            row["head"] = hm
            row["cam"] = "head"
        else:
            Kw, Dw = m.cam_KD(cams[v["cam"]])
            row["wrist"] = wrist_measure(cal, a_, v, a.capture, Kw, Dw)
            row["cam"] = "wrist"
        rows.append(row)
    json.dump(rows, open(os.path.join(out, "hover_eval.json"), "w"), indent=1)
    # merged table per label
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    lines = ["| arm | target | yaw | h mm | head dx,dy mm | head |e| mm | iou | wrist rms px/mm | wrist corner err xyz mm | tip h (wrist) mm | "
             "model err (tracking) mm | max dq cmd-meas rad |", "|" + "---|" * 12]
    summ = {}
    for lab in labels:
        rr = [r for r in rows if r["label"] == lab]
        h = next((r.get("head") for r in rr if r["cam"] == "head"), None)
        w = next((r.get("wrist") for r in rr if r["cam"] == "wrist"), None)
        r0 = rr[0]
        he = h and h["tcp_err_xy_mm"]
        lines.append(f"| {r0['arm']} | t{r0['tid']}c{r0['corner']} | {r0['yaw']:.0f} | {r0['height'] * 1000:.0f} | "
                     + (f"{he[0]:+.1f},{he[1]:+.1f} | {np.hypot(*he):.1f} | {h['iou']:.2f}" if h else "- | - | -") + " | "
                     + (f"{w['rms_px']:.1f}/{w['rms_mm']:.1f}" if w else "-") + " | "
                     + (", ".join(f"{e:+.1f}" for e in w["corner_err_world_mm"]) if w and "corner_err_world_mm" in w else "-") + " | "
                     + (f"{w['tip_height_mm']:.1f}" if w and "tip_height_mm" in w else "-") + " | "
                     + ", ".join(f"{e:+.1f}" for e in r0["model_tcp_err_mm"]) + f" | {r0['dq_cmd_meas_max_rad']:.4f} |")
        if h:
            summ.setdefault(r0["arm"], dict(head=[], wrist=[]))["head"].append(np.hypot(*he))
            summ[r0["arm"]].setdefault("head_model", []).append(np.hypot(*h["dxy_mm"]))
        if w and "corner_err_world_mm" in w:
            summ.setdefault(r0["arm"], dict(head=[], wrist=[]))["wrist"].append(np.hypot(*w["corner_err_world_mm"][:2]))
    lines.append("")
    for arm, s in summ.items():
        for k, v in s.items():
            if v:
                k = {"head": "head (true tcp - target, this run's commands)", "head_model": "head (true tcp - model(q_meas): model error)",
                     "wrist": "wrist (corner seen - model)"}[k]
                lines.append(f"{arm} {k}: rms {np.sqrt(np.mean(np.square(v))):.1f} mm, max {np.max(v):.1f} mm (n {len(v)})")
    open(os.path.join(out, "hover_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("result")
    p.add_argument("--arm", required=True, choices=m.ARMS)
    p.add_argument("--heights", type=float, nargs="+", default=[0.03, 0.015])
    p.add_argument("--n", type=int, default=7)
    p.add_argument("--desk-low", type=float, default=0.012)
    p.add_argument("--out")
    p.add_argument("--targets", nargs="*", help="restrict to these tag:corner targets")
    p.add_argument("--alt-yaw", type=float, default=0, help="pick a jaw yaw at least this far [deg] from the default choice")
    e = sp.add_parser("eval")
    e.add_argument("result")
    e.add_argument("capture")
    e.add_argument("--out")
    e.add_argument("--method", choices=["edge", "iou"], default="edge")
    e.add_argument("--bg", choices=["median", "ref"], default="ref", help="head-cam background: median of all head images or the HOME ref")
    a = ap.parse_args()
    plan_cmd(a) if a.cmd == "plan" else eval_cmd(a)


if __name__ == "__main__":
    main()
