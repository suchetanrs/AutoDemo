#!/usr/bin/env python3
"""Joint least-squares calibration from desk AprilTags (laptop side; numpy, scipy, cv2, yaml).

  python3 calibration/fit.py CAPTURE_DIR [CAPTURE_DIR ...] [--tag-model sheet|tag] [--out DIR] [--patch-dir DIR]

Unknowns (all from tag-corner reprojection in every view, robust soft-L1 loss):
  head cam cam_335lg colour optical pose in world (6) | left arm base pose (6) | joint zero offsets J2-J5 per arm (4+4) |
  gravity compliance of J3, J4 per arm (q_true = q_meas + offset + c * tau_gravity(q), 2+2) | wrist-cam colour optical pose on
  gripper_base per arm (6+6) | each sheet's 6D pose (rigid layout from tags.yaml, measured sizes) or each tag's (--tag-model tag).
Gauge (not observable from desk tags, fixed): world = the right arm base at its URDF mount (6); right J1 offset (rotates the
whole world about the right base z: fixed 0, i.e. it DEFINES world yaw); left J1 offset == left base yaw (folded into the base);
J6 offsets == wrist-cam roll about J6 (folded into the wrist-cam pose; the TCP jaw roll error therefore stays unknown).
Output: OUT/calib_result.yaml (values, deltas vs URDF, 1-sigma, residuals px + mm, observability), OUT/detections.json, and in
--patch-dir: calib_urdf_cameras_base.diff (cameras + left base) and calib_urdf_joint_offsets.diff (offsets as URDF joint origins;
alternative: driver re-zero, listed in the yaml) against --urdf (default: ours = the rig's tf_publisher URDF after RUF).
"""
import argparse
import difflib
import json
import math
import os
import re

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import model as m

FREE_OFF = [1, 2, 3, 4]        # joints 2..5 (0-based); J1 + J6 are gauge (see doc)
SAG_J = [2, 3]                 # joints 3, 4 (0-based)
KIN_J = [1, 2, 3, 4, 5]        # --kin: joint origins 2..6 get a small 5-dof correction (rx, ry, tx, ty, tz; rz = the offset)
KIN_SIGMA = np.array([0.01, 0.01, 0.005, 0.005, 0.005])   # prior 1-sigma [rad, m]: one sigma costs one pixel
TIP = np.array([0.0, 0.0, 0.138])  # head-cam tip observations (hover.py eval): the fingertip point in gripper_base
TIP_SIGMA_PX = 1.5                 # 1-sigma of a head-cam tip observation [px] (silhouette fit)
TOOL_SIGMA = np.array([0.005, 0.005, 0.005])   # --tool prior 1-sigma [m] (z: --tool-xy pins it to 0)


# ---- detections + initial tag poses ---------------------------------------------------------------------------------
def gather(dirs, tags, redetect):
    obs = []
    for d in dirs:
        cams, views = m.load_capture(d)
        cache = os.path.join(d, "detections.json")
        det = json.load(open(cache)) if os.path.exists(cache) and not redetect else {}
        changed = False
        for v in views:
            if v["id"] not in det:
                det[v["id"]] = {str(k): c.tolist() for k, c in m.detect_view(d, v, set(tags["size"])).items()}
                changed = True
            K, D = m.cam_KD(cams[v["cam"]])
            ids = sorted(int(k) for k in det[v["id"]])
            if not ids:
                continue
            uv = np.array([det[v["id"]][str(i)] for i in ids])
            obs.append(dict(dir=d, id=v["id"], cam=v["cam"], arm=v["arm"], q=v["q"], q_cmd=v.get("q_cmd"), ids=ids, uv=uv,
                            n=m.undistort(uv.reshape(-1, 2), K, D).reshape(-1, 4, 2), f=float(K[0, 0]), K=K, D=D))
        if changed:
            json.dump(det, open(cache, "w"))
    return obs


def pnp(o, i, size):
    """Tag pose in the camera from one view (IPPE, both solutions)."""
    k = o["ids"].index(i)
    ok, rvs, tvs, errs = cv2.solvePnPGeneric(m.tag_corners(size), o["n"][k], np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [m.se3(np.r_[r.ravel(), t.ravel()]) for r, t in zip(rvs, tvs)]


def init_bodies(obs, C, tags, bodies):
    """Start pose of every body from single-view PnP with the URDF cameras: head-cam views first (the arms are the
    uncalibrated part), then right wrist, then left wrist; IPPE flip resolved by 'tag normal up'; per-body medoid."""
    rank = {m.HEAD_CAM: 0, m.WRIST_CAM["right"]: 1, m.WRIST_CAM["left"]: 2}
    out = {}
    for name, b in bodies.items():
        best = None
        for o in sorted(obs, key=lambda o: rank[o["cam"]]):
            if best is not None and rank[o["cam"]] > best[0]:
                break
            Twc = C.head if o["arm"] is None else C.T_gb(o["arm"], o["q"][o["arm"]]) @ C.cam[o["arm"]]
            for i in set(o["ids"]) & set(b["T"]):
                Tw = max((Twc @ T for T in pnp(o, i, tags["size"][i])), key=lambda T: T[2, 2])
                best = best or (rank[o["cam"]], [])
                best[1].append(Tw @ m.inv(b["T"][i]))
        if best is None:
            continue
        Ts = best[1]
        cost = [sum(np.linalg.norm(A[:3, 3] - B[:3, 3]) + 0.05 * np.linalg.norm(A[:3, :3] - B[:3, :3]) for B in Ts) for A in Ts]
        out[name] = Ts[int(np.argmin(cost))]
    return out


# ---- problem ------------------------------------------------------------------------------------------------------------
class Problem:
    def __init__(self, obs, C, tags, bodies, body0, sag=True, kin=False, tips=(), tool=False, head_KD=None):
        self.C, self.tags, self.bodies, self.body0 = C, tags, bodies, body0
        self.tips, self.head_KD = list(tips), head_KD
        for t in self.tips:
            t["tau"] = C.tau(t["arm"], t["q"])
        self.tag_body = {i: n for n, b in bodies.items() if n in body0 for i in b["T"]}
        for o in obs:
            keep = [k for k, i in enumerate(o["ids"]) if i in self.tag_body]
            o["ids"], o["n"], o["uv"] = [o["ids"][k] for k in keep], o["n"][keep], o["uv"][keep]
        self.obs = [o for o in obs if o["ids"]]
        for o in self.obs:
            if o["arm"]:
                o["tau"] = C.tau(o["arm"], o["q"][o["arm"]])
        arms = sorted({o["arm"] for o in self.obs if o["arm"]})
        self.blocks, n = {}, 0

        def add(name, k):
            nonlocal n
            self.blocks[name] = slice(n, n + k)
            n += k
        if any(o["arm"] is None for o in self.obs):
            add("head", 6)
        for a in arms:
            if a == "left" and "right" in arms:
                add("base_left", 6)
            add(f"off_{a}", len(FREE_OFF))
            if sag:
                add(f"sag_{a}", len(SAG_J))
            add(f"cam_{a}", 6)
            if kin:
                add(f"kin_{a}", 5 * len(KIN_J))
            if tool and a in tool and any(t["arm"] == a for t in self.tips):
                add(f"tool_{a}", 3)
        for name in body0:
            add(f"body_{name}", 6)
        self.n, self.arms = n, arms
        self.scale = np.ones(n)                    # sag in rad / (N m) is ~1e-3: scale for the optimizer
        for a in arms:
            if f"sag_{a}" in self.blocks:
                self.scale[self.blocks[f"sag_{a}"]] = 1e-3

    def unpack(self, x):
        x = x * self.scale
        B, S = self.blocks, {}
        S["head"] = self.C.head @ m.se3(x[B["head"]]) if "head" in B else self.C.head
        for a in m.ARMS:
            S[f"base_{a}"] = self.C.base[a] @ m.se3(x[B[f"base_{a}"]]) if f"base_{a}" in B else self.C.base[a]
            off = np.zeros(6)
            if f"off_{a}" in B:
                off[FREE_OFF] = x[B[f"off_{a}"]]
            S[f"off_{a}"] = off
            S[f"sag_{a}"] = x[B[f"sag_{a}"]] if f"sag_{a}" in B else np.zeros(len(SAG_J))
            S[f"cam_{a}"] = self.C.cam[a] @ m.se3(x[B[f"cam_{a}"]]) if f"cam_{a}" in B else self.C.cam[a]
            org = list(self.C.org[a])
            if f"kin_{a}" in B:
                k = x[B[f"kin_{a}"]].reshape(-1, 5)
                for j, d in zip(KIN_J, k):
                    org[j] = org[j] @ m.se3([d[0], d[1], 0, d[2], d[3], d[4]])
            S[f"org_{a}"] = org
            S[f"tool_{a}"] = x[B[f"tool_{a}"]] if f"tool_{a}" in B else np.zeros(3)
        for name in self.body0:
            S[f"body_{name}"] = self.body0[name] @ m.se3(x[B[f"body_{name}"]])
        return S

    def q_true(self, S, o):
        a = o["arm"]
        q = np.array(o["q"][a]) + S[f"off_{a}"]
        q[SAG_J] += S[f"sag_{a}"] * o["tau"][SAG_J]
        return q

    def T_wc(self, S, o):
        if o["arm"] is None:
            return S["head"]
        a = o["arm"]
        return self.C.T_gb(a, self.q_true(S, o), S[f"base_{a}"], S[f"org_{a}"]) @ S[f"cam_{a}"]

    def corners_w(self, S, i):
        b = self.tag_body[i]
        T = S[f"body_{b}"] @ self.bodies[b]["T"][i]
        return m.tag_corners(self.tags["size"][i]) @ T[:3, :3].T + T[:3, 3]

    def residual(self, x, per_obs=False):
        S = self.unpack(x)
        r, rows = [], []
        for o in self.obs:
            Tcw = m.inv(self.T_wc(S, o))
            P = np.vstack([self.corners_w(S, i) for i in o["ids"]]) @ Tcw[:3, :3].T + Tcw[:3, 3]
            z = np.maximum(P[:, 2:], 1e-3)
            e = (P[:, :2] / z - o["n"].reshape(-1, 2)) * o["f"]
            r.append(e.ravel())
            rows.append((e, P[:, 2]))
        if per_obs:
            return rows
        for a in m.ARMS:                           # weak prior on the --kin corrections
            if f"kin_{a}" in self.blocks:
                r.append((x[self.blocks[f"kin_{a}"]].reshape(-1, 5) / KIN_SIGMA).ravel())
        r += self.tip_residual(S, x)
        return np.concatenate(r)

    def tip_res_px(self, S):
        """Head-cam fingertip observations: (predicted - observed) [px, undistorted pinhole x f] per tip."""
        out = []
        for t in self.tips:
            a = t["arm"]
            q = np.array(t["q"]) + S[f"off_{a}"]
            q[SAG_J] += S[f"sag_{a}"] * t["tau"][SAG_J]
            Tg = self.C.T_gb(a, q, S[f"base_{a}"], S[f"org_{a}"])
            p = Tg[:3, :3] @ (TIP + S[f"tool_{a}"]) + Tg[:3, 3]
            Tcw = m.inv(S["head"])
            P = Tcw[:3, :3] @ p + Tcw[:3, 3]
            out.append((P[:2] / P[2] - t["n"]) * t["f"])
        return out

    def tip_residual(self, S, x):
        r = [e / TIP_SIGMA_PX for e in self.tip_res_px(S)]
        for a in m.ARMS:
            if f"tool_{a}" in self.blocks:
                r.append(x[self.blocks[f"tool_{a}"]] / TOOL_SIGMA)
        return r

    def sparsity(self, active):
        rows = sum(8 * len(o["ids"]) for o in self.obs)
        kin = [b for b in self.blocks if b.startswith("kin_")]
        tools = [b for b in self.blocks if b.startswith("tool_")]
        nk = sum(self.blocks[b].stop - self.blocks[b].start for b in kin)
        A = lil_matrix((rows + nk + 2 * len(self.tips) + 3 * len(tools), self.n), dtype=int)
        rr = rows + nk
        for t in self.tips:
            a = t["arm"]
            for c in ("head", f"base_{a}", f"off_{a}", f"sag_{a}", f"kin_{a}", f"tool_{a}"):
                if c in self.blocks and c in active:
                    A[rr:rr + 2, self.blocks[c]] = 1
            rr += 2
        for b in tools:
            if b in active:
                for k, c in enumerate(range(self.blocks[b].start, self.blocks[b].stop)):
                    A[rr + k, c] = 1
            rr += 3
        rr = rows
        for b in kin:
            for c in range(self.blocks[b].start, self.blocks[b].stop):
                if b in active:
                    A[rr, c] = 1
                rr += 1
        r = 0
        for o in self.obs:
            cols = []
            if o["arm"] is None:
                cols.append("head")
            else:
                a = o["arm"]
                cols += [f"base_{a}", f"off_{a}", f"sag_{a}", f"cam_{a}", f"kin_{a}"]
            for i in o["ids"]:
                for c in cols + [f"body_{self.tag_body[i]}"]:
                    if c in self.blocks and c in active:
                        A[r:r + 8, self.blocks[c]] = 1
                r += 8
        return A

    def solve(self, x0, active, f_scale=1.5):
        idx = np.concatenate([np.arange(self.n)[self.blocks[b]] for b in self.blocks if b in active])
        A = self.sparsity(active)[:, idx]

        def fun(xa):
            x = x0.copy()
            x[idx] = xa
            return self.residual(x)
        res = least_squares(fun, x0[idx], jac_sparsity=A, loss="soft_l1", f_scale=f_scale, x_scale="jac",
                            max_nfev=200, xtol=1e-10, ftol=1e-10)
        x = x0.copy()
        x[idx] = res.x
        return x, res, idx


# ---- reporting ------------------------------------------------------------------------------------------------------------
def plain(v):
    """numpy scalars / arrays -> python (yaml.safe_dump)."""
    if isinstance(v, dict):
        return {plain(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    return v


def r6(T):
    xyz, rpy = m.xyz_rpy(T)
    return dict(xyz=[round(v, 6) for v in xyz], rpy=[round(v, 6) for v in rpy],
                rpy_deg=[round(math.degrees(v), 3) for v in rpy])


def delta(T, T0):
    """Change vs the URDF: translation [mm] in the parent frame and rotation [deg]."""
    d, r = m.pose_err(T, T0)
    return dict(dxyz_mm=[round(float(v) * 1e3, 2) for v in T[:3, 3] - T0[:3, 3]], dist_mm=round(d, 2), rot_deg=round(r, 3))


def sigma6(cov, sl, scale):
    s = np.sqrt(np.maximum(np.diag(cov)[sl], 0)) * scale[sl]
    return dict(rot_deg=[round(math.degrees(v), 4) for v in s[:3]], xyz_mm=[round(v * 1e3, 3) for v in s[3:]])


def set_origin(text, joint, T):
    i = text.index(f'<joint name="{joint}"')
    j = text.index("</joint>", i)
    xyz, rpy = m.xyz_rpy(T)
    new = f'<origin rpy="{" ".join(f"{v:.9g}" for v in rpy)}" xyz="{" ".join(f"{v:.9g}" for v in xyz)}" />'
    seg = re.sub(r"<origin\b[^>]*/>", lambda _: new, text[i:j], count=1)
    return text[:i] + seg + text[j:]


def write_patches(urdf, S, C, P, patch_dir, prefix="calib_urdf"):
    rig = C.rig
    T0 = C.T0
    src = open(urdf).read()
    t = src
    if "head" in P.blocks:
        t = set_origin(t, "cam_335lg_link_joint", S["head"] @ m.inv(m.inv(T0["cam_335lg_link"]) @ T0["cam_335lg_color"]))
    if "base_left" in P.blocks:
        t = set_origin(t, "left_world_joint", S["base_left"] @ m.inv(m.inv(T0["left_world"]) @ T0["left_base_link"]))
    for a in P.arms:
        cam = m.WRIST_CAM[a]
        T_gb_mount = m.inv(T0[f"{a}_gripper_base"]) @ T0[f"{a}_wrist_camera_mount"]
        T_link_col = m.inv(T0[f"{cam}_link"]) @ T0[f"{cam}_color"]
        t = set_origin(t, f"{cam}_link_joint", m.inv(T_gb_mount) @ S[f"cam_{a}"] @ m.inv(T_link_col))
    t2 = t
    for a in P.arms:
        for k in range(6):
            if abs(S[f"off_{a}"][k]) > 0 or not np.allclose(S[f"org_{a}"][k], C.org[a][k]):
                t2 = set_origin(t2, f"{a}_joint{k + 1}", S[f"org_{a}"][k] @ m.rz(S[f"off_{a}"][k]))
    t3 = t2
    for a in P.arms:
        if f"tool_{a}" in P.blocks:
            To = C.rig.joints[f"{a}_tcp_joint"]["origin"].copy()
            To[:3, 3] += S[f"tool_{a}"]            # tool offset is in gripper_base = the tcp joint's parent
            t3 = set_origin(t3, f"{a}_tcp_joint", To)
    os.makedirs(patch_dir, exist_ok=True)
    names = []
    for fn, a_, b_ in ((f"{prefix}_cameras_base.diff", src, t), (f"{prefix}_joint_offsets.diff", t, t2),
                       (f"{prefix}_tcp.diff", t2, t3)):
        if fn.endswith("_tcp.diff") and t3 == t2:
            continue
        d = difflib.unified_diff(a_.splitlines(True), b_.splitlines(True), "a/bimanual_rig.urdf", "b/bimanual_rig.urdf")
        p = os.path.join(patch_dir, fn)
        open(p, "w").write("".join(d))
        names.append(p)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--tag-model", choices=["sheet", "tag"], default="sheet")
    ap.add_argument("--tags", default=os.path.join(m.HERE, "tags.yaml"))
    ap.add_argument("--urdf", default=m.pk.URDF, help="URDF the chains come from and the patches are made against")
    ap.add_argument("--no-sag", action="store_true")
    ap.add_argument("--kin", action="store_true", help="also fit small 5-dof corrections of joint origins 2-6 (weak prior)")
    ap.add_argument("--redetect", action="store_true")
    ap.add_argument("--head-tips", nargs="*", default=[], help="hover.py eval dirs (hover_eval.json + ../cameras.json): head-cam "
                    "fingertip observations as extra residuals (ties the gripper itself to the world)")
    ap.add_argument("--tool-arms", nargs="+", default=list(m.ARMS), help="arms that get a --tool offset")
    ap.add_argument("--tool-xy", action="store_true", help="--tool with z pinned to 0 (head-cam tips couple z with xy)")
    ap.add_argument("--tool", action="store_true", help="fit a fingertip offset in gripper_base per arm (prior 5 mm; needs --head-tips)")
    ap.add_argument("--holdout", type=int, default=0, help="hold out every K-th wrist-cam view; report its prediction error")
    ap.add_argument("--out", default=None, help="default: <first capture>/fit")
    ap.add_argument("--patch-dir", default=None, help="default: OUT")
    ap.add_argument("--patch-urdf", default=None, help="URDF text to diff against (e.g. the rig's tf_publisher bimanual_rig.urdf; "
                    "same joint names); default --urdf")
    a = ap.parse_args()
    out = a.out or os.path.join(a.captures[0], "fit")
    os.makedirs(out, exist_ok=True)
    C, tags = m.Chains(a.urdf), m.load_tags(a.tags)
    if a.tag_model == "sheet":
        bodies = {n: dict(name=n, T=s["T_sheet_tag"]) for n, s in tags["sheets"].items()}
    else:
        bodies = {f"tag{i}": dict(name=f"tag{i}", T={i: np.eye(4)}) for i in tags["size"]}
    obs = gather(a.captures, tags, a.redetect)
    print(f"{len(obs)} views with tags, {sum(len(o['ids']) for o in obs)} tag detections "
          f"({ {c: sum(o['cam'] == c for o in obs) for c in (m.HEAD_CAM, *m.WRIST_CAM.values())} })")
    held = []
    if a.holdout:
        arm_obs = [o for o in obs if o["arm"] and not o["id"].startswith("head")]
        held = arm_obs[a.holdout - 1::a.holdout]
        obs = [o for o in obs if o not in held]
        print(f"holding out {len(held)} wrist views")
    body0 = init_bodies(obs, C, tags, bodies)
    if a.tool_xy:
        a.tool = True
        TOOL_SIGMA[2] = 1e-5
    tips = []
    for d in a.head_tips:
        cams_h = json.load(open(os.path.join(os.path.dirname(os.path.abspath(d.rstrip("/"))), "cameras.json")))
        Kh, Dh = m.cam_KD(cams_h[m.HEAD_CAM])
        for r in json.load(open(os.path.join(d, "hover_eval.json"))):
            h = r.get("head")
            if r["cam"] == "head" and h and h.get("inlier", 0) >= 0.3 and "tip_obs_px" in h:
                tips.append(dict(arm=r["arm"], q=r["q"], label=r["label"], f=float(Kh[0, 0]),
                                 n=m.undistort(np.array(h["tip_obs_px"]), Kh, Dh)[0]))
    if tips:
        print(f"{len(tips)} head-cam tip observations ({ {x: sum(t['arm'] == x for t in tips) for x in m.ARMS} })")
    P = Problem(obs, C, tags, bodies, body0, sag=not a.no_sag, kin=a.kin, tips=tips, tool=a.tool_arms if a.tool else ())
    if "right" not in P.arms and P.arms:
        print("WARNING: no right-arm views: world gauge then = the left base at its URDF pose")
    x = np.zeros(P.n)
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate([e.ravel() for e, _ in P.residual(x, True)]) ** 2)))
    print(f"start rms {rms(x):.2f} px")
    x, _, _ = P.solve(x, [b for b in P.blocks if b.startswith("body_")] + (["head"] if "head" in P.blocks else []))
    print(f"stage 1 (tags + head cam) rms {rms(x):.2f} px")
    x, res, _ = P.solve(x, list(P.blocks))
    print(f"stage 2 (all) rms {rms(x):.2f} px")
    # outliers: tag observations with rms > max(2.5 px, 5 x median)
    per = [float(np.sqrt(np.mean(e[k * 4:k * 4 + 4] ** 2))) for (e, z), o in zip(P.residual(x, True), P.obs) for k in range(len(o["ids"]))]
    lim = max(2.5, 5 * float(np.median(per)))
    dropped = []
    for (e, z), o in zip(P.residual(x, True), P.obs):
        keep = [k for k in range(len(o["ids"])) if np.sqrt(np.mean(e[k * 4:k * 4 + 4] ** 2)) <= lim]
        dropped += [(o["id"], o["ids"][k]) for k in range(len(o["ids"])) if k not in keep]
        o["ids"], o["n"], o["uv"] = [o["ids"][k] for k in keep], o["n"][keep], o["uv"][keep]
    P.obs = [o for o in P.obs if o["ids"]]
    if dropped:
        x, res, _ = P.solve(x, list(P.blocks))
        print(f"stage 3 ({len(dropped)} outlier tag observations dropped, > {lim:.1f} px) rms {rms(x):.2f} px")
    S = P.unpack(x)

    # covariance (Gauss-Newton, robust weights folded in the jac), per-block sigmas, correlations of robot parameters
    J = res.jac.toarray() if hasattr(res.jac, "toarray") else res.jac
    dof = max(1, J.shape[0] - J.shape[1])
    s2 = float(np.sum(res.fun ** 2) / dof)
    cov = np.linalg.pinv(J.T @ J) * s2
    robot = [b for b in P.blocks if not b.startswith("body_")]
    ridx = np.concatenate([np.arange(P.n)[P.blocks[b]] for b in robot]) if robot else np.zeros(0, int)
    names = []
    for b in robot:
        k = P.blocks[b].stop - P.blocks[b].start
        lab = (["rx", "ry", "rz", "tx", "ty", "tz"] if k == 6 else
               [f"J{j + 1}.{c}" for j in KIN_J for c in ("rx", "ry", "tx", "ty", "tz")] if b.startswith("kin") else
               [f"J{j + 1}" for j in (FREE_OFF if b.startswith("off") else SAG_J)])
        names += [f"{b}.{l}" for l in lab]
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    corr = cov / np.outer(sd, sd)
    high = sorted(((abs(corr[i, j]), names[a_], names[b_]) for a_, i in enumerate(ridx) for b_, j in enumerate(ridx) if b_ > a_
                   and abs(corr[i, j]) > 0.9), reverse=True)

    # residuals per camera, px and mm (px x depth / f)
    resid = {}
    tag_rms = {}
    for (e, z), o in zip(P.residual(x, True), P.obs):
        px = np.linalg.norm(e, axis=1)
        mm = px * z / o["f"] * 1e3
        r = resid.setdefault(o["cam"], dict(px=[], mm=[]))
        r["px"] += px.tolist()
        r["mm"] += mm.tolist()
        for k, i in enumerate(o["ids"]):
            tag_rms.setdefault(i, []).append(float(np.sqrt(np.mean(px[k * 4:k * 4 + 4] ** 2))))
    resid = {c: dict(n_corners=len(v["px"]), rms_px=round(float(np.sqrt(np.mean(np.square(v["px"])))), 3),
                     p95_px=round(float(np.percentile(v["px"], 95)), 3), rms_mm=round(float(np.sqrt(np.mean(np.square(v["mm"])))), 3))
             for c, v in resid.items()}

    # command-vs-measured lag (controller sag) per joint vs gravity torque, from the capture logs
    lag = {}
    for a_ in P.arms:
        rows = [(np.array(o["q_cmd"][a_]) - np.array(o["q"][a_]), C.tau(a_, o["q"][a_])) for o in obs
                if o["arm"] == a_ and o.get("q_cmd")]
        if len(rows) >= 3:
            E, Tq = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            lag[a_] = {}
            for j in (1, 2, 3):
                A_ = np.c_[np.ones(len(rows)), Tq[:, j]]
                (c0, c1), *_ = np.linalg.lstsq(A_, E[:, j], rcond=None)
                lag[a_][f"joint{j + 1}"] = dict(mean_rad=round(float(E[:, j].mean()), 4), max_abs_rad=round(float(np.abs(E[:, j]).max()), 4),
                                                fit_rad=round(float(c0), 4), fit_rad_per_Nm=round(float(c1), 5))

    hold = None
    if held:
        for o in held:
            keep = [k for k, i in enumerate(o["ids"]) if i in P.tag_body]
            o["ids"], o["n"], o["uv"] = [o["ids"][k] for k in keep], o["n"][keep], o["uv"][keep]
            o["tau"] = C.tau(o["arm"], o["q"][o["arm"]])
        held = [o for o in held if o["ids"]]
        Ph = Problem.__new__(Problem)
        Ph.__dict__.update(P.__dict__)
        Ph.obs = held
        hold = {}
        x0 = np.zeros(P.n)
        for lab, xx in (("urdf", x0), ("fit", x)):
            px, mm = [], []
            for (e, z), o in zip(Ph.residual(xx, True), held):
                d = np.linalg.norm(e, axis=1)
                px += d.tolist()
                mm += (d * z / o["f"] * 1e3).tolist()
            hold[lab] = dict(rms_px=round(float(np.sqrt(np.mean(np.square(px)))), 3), rms_mm=round(float(np.sqrt(np.mean(np.square(mm)))), 3),
                             p95_mm=round(float(np.percentile(mm, 95)), 3), max_mm=round(float(np.max(mm)), 3))
        hold = dict(views=len(held), corners=int(sum(4 * len(o["ids"]) for o in held)), **hold,
                    note="urdf = URDF robot + cameras with the fitted tag poses; fit = all fitted values")
        print("held-out:", hold)
    tip_rep = None
    if P.tips:
        e = np.array(P.tip_res_px(S))
        S0 = P.unpack(np.zeros(P.n))
        tip_rep = dict(n=len(P.tips), rms_px=round(float(np.sqrt(np.mean(np.sum(e ** 2, 1)))), 3),
                       per_arm={x: round(float(np.sqrt(np.mean(np.sum(e[[t["arm"] == x for t in P.tips]] ** 2, 1)))), 3)
                                for x in m.ARMS if any(t["arm"] == x for t in P.tips)}, sigma_px=TIP_SIGMA_PX)
        print("head-cam tips:", tip_rep)
    cs = P.scale
    R = dict(head_tips=tip_rep, captures=a.captures, urdf=a.urdf, tag_model=a.tag_model, tags=a.tags,
             views=len(P.obs), tag_observations=int(sum(len(o["ids"]) for o in P.obs)), outliers_dropped=len(dropped),
             rms_px=round(rms(x), 3), residuals=resid, params=P.n, holdout=hold)
    if "head" in P.blocks:
        R["head_cam"] = dict(frame=f"world -> {m.HEAD_CAM}_color (optical)", value=r6(S["head"]), vs_urdf=delta(S["head"], C.head),
                             sigma=sigma6(cov, P.blocks["head"], cs))
    for a_ in m.ARMS:
        e = {}
        if f"base_{a_}" in P.blocks:
            e["base"] = dict(frame=f"world -> {a_}_base_link", value=r6(S[f"base_{a_}"]), vs_urdf=delta(S[f"base_{a_}"], C.base[a_]),
                             sigma=sigma6(cov, P.blocks[f"base_{a_}"], cs),
                             note="includes the left J1 zero offset (base yaw == J1 offset)")
        elif a_ == "right":
            e["base"] = "fixed (defines world)"
        if f"off_{a_}" in P.blocks:
            sl = P.blocks[f"off_{a_}"]
            e["joint_offsets_rad"] = dict(value=[round(float(v), 5) for v in S[f"off_{a_}"]],
                                          deg=[round(math.degrees(v), 3) for v in S[f"off_{a_}"]],
                                          sigma_deg=[0.0] + [round(math.degrees(v), 4) for v in sd[sl]] + [0.0],
                                          meaning="q_true = q_reported + offset; J1, J6 fixed 0 (gauge, folded into base yaw / wrist-cam roll)")
        if f"kin_{a_}" in P.blocks:
            sl = P.blocks[f"kin_{a_}"]
            e["joint_origin_corrections"] = dict(
                meaning="--kin: origin_i <- origin_i @ T(rx, ry, 0; tx, ty, tz) for joints 2-6 (prior 1-sigma 0.57 deg / 5 mm)",
                **{f"joint{j + 1}": dict(rot_deg=[round(math.degrees(v), 3) for v in x[sl].reshape(-1, 5)[k][:2]],
                                         xyz_mm=[round(v * 1e3, 2) for v in x[sl].reshape(-1, 5)[k][2:]],
                                         sigma_rot_deg=[round(math.degrees(v), 3) for v in sd[sl].reshape(-1, 5)[k][:2]],
                                         sigma_xyz_mm=[round(v * 1e3, 2) for v in sd[sl].reshape(-1, 5)[k][2:]])
                   for k, j in enumerate(KIN_J)})
        if f"sag_{a_}" in P.blocks:
            sl = P.blocks[f"sag_{a_}"]
            c = S[f"sag_{a_}"]
            tau_home = C.tau(a_, m.HOME)
            e["gravity_compliance"] = dict(joints=[f"joint{j + 1}" for j in SAG_J], rad_per_Nm=[round(float(v), 6) for v in c],
                                           sigma=[round(float(v), 6) for v in sd[sl] * cs[sl]],
                                           at_home_rad=[round(float(c[k] * tau_home[j]), 5) for k, j in enumerate(SAG_J)],
                                           meaning="extra joint deflection NOT seen by the encoder (vision), = c * gravity torque")
        if a_ in lag:
            e["command_lag"] = dict(meaning="q_cmd - q_meas after settling (controller sag, encoder side)", **lag[a_])
        if f"tool_{a_}" in P.blocks:
            sl = P.blocks[f"tool_{a_}"]
            e["tool_offset"] = dict(frame=f"{a_}_gripper_base", xyz_mm=[round(float(v) * 1e3, 2) for v in x[sl]],
                                    sigma_mm=[round(float(v) * 1e3, 2) for v in sd[sl]],
                                    meaning="fingertip/tcp offset vs the URDF in gripper_base (head-cam tips); the wrist cam is NOT moved")
        if f"cam_{a_}" in P.blocks:
            e["wrist_cam"] = dict(frame=f"{a_}_gripper_base -> {m.WRIST_CAM[a_]}_color (optical)", value=r6(S[f"cam_{a_}"]),
                                  vs_urdf=delta(S[f"cam_{a_}"], C.cam[a_]), sigma=sigma6(cov, P.blocks[f"cam_{a_}"], cs),
                                  note="includes the J6 zero offset (roll about J6)")
        if e:
            R[a_] = e
    R["tags"] = {n: dict(value=r6(S[f"body_{n}"]), rms_px=round(float(np.sqrt(np.mean(np.square(
        sum((tag_rms.get(i, []) for i in bodies[n]["T"]), []) or [0])))), 3)) for n in P.body0}
    R["tag_rms_px"] = {int(i): round(float(np.sqrt(np.mean(np.square(v)))), 3) for i, v in sorted(tag_rms.items())}
    R["observability"] = dict(
        gauge_fixed=["world = right arm base at its URDF mount (6 dof)", "right J1 offset = 0 (defines world yaw)",
                     "left J1 offset folded into left base yaw", "J6 offsets folded into wrist-cam roll (TCP jaw roll not observable)"],
        not_modelled=["link lengths / joint axis directions (URDF values)", "camera intrinsics (camera_info)",
                      "J2/J5 compliance"],
        high_correlations=[dict(r=round(float(c), 3), a=p, b=q) for c, p, q in high[:15]],
        n_residuals=int(J.shape[0]), n_params=int(J.shape[1]))
    # proposed values in measured.yaml terms
    T0 = C.T0
    meas = {}
    if "head" in P.blocks:
        Tl = S["head"] @ m.inv(m.inv(T0["cam_335lg_link"]) @ T0["cam_335lg_color"])
        meas["scene_camera"] = dict(link_xyz=r6(Tl)["xyz"], link_rpy=r6(Tl)["rpy"], link_rpy_deg=r6(Tl)["rpy_deg"])
    if "base_left" in P.blocks:
        meas["arm_base"] = dict(left=dict(xyz=r6(S["base_left"])["xyz"], rpy=r6(S["base_left"])["rpy"]))
    wc = {}
    for a_ in P.arms:
        cam = m.WRIST_CAM[a_]
        Tm = m.inv(m.inv(T0[f"{a_}_gripper_base"]) @ T0[f"{a_}_wrist_camera_mount"]) @ S[f"cam_{a_}"] @ \
            m.inv(m.inv(T0[f"{cam}_link"]) @ T0[f"{cam}_color"])
        wc[a_] = dict(camera=cam, link_xyz=r6(Tm)["xyz"], link_rpy=r6(Tm)["rpy"])
    if wc:
        meas["wrist_cameras"] = wc
    meas["joint_offsets"] = {a_: [round(float(v), 5) for v in S[f"off_{a_}"]] for a_ in P.arms}
    R["proposed_measured_yaml"] = meas
    R["patches"] = write_patches(a.patch_urdf or a.urdf, S, C, P, a.patch_dir or out,
                                 "calib_rig_urdf" if a.patch_urdf else "calib_urdf")
    R["driver_rezero"] = {a_: dict(add_to_reported_rad=[round(float(v), 5) for v in S[f"off_{a_}"]]) for a_ in P.arms}
    with open(os.path.join(out, "calib_result.yaml"), "w") as f:
        f.write("# GENERATED by calibration/fit.py. Poses: xyz [m], rpy [rad] (URDF fixed-axis), sigma = 1-sigma.\n")
        yaml.safe_dump(plain(R), f, default_flow_style=None, sort_keys=False, width=140)
    np.save(os.path.join(out, "x.npy"), x)
    R = plain(R)
    print(yaml.safe_dump({k: R[k] for k in ("rms_px", "residuals") if k in R}, default_flow_style=None, width=140))
    for k in ("head_cam", "left", "right"):
        if k in R:
            print(k, yaml.safe_dump(R[k], default_flow_style=None, width=140))
    print("wrote", os.path.join(out, "calib_result.yaml"), "and", R["patches"])
    return R, S, P


if __name__ == "__main__":
    main()
