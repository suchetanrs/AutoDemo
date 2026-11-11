#!/usr/bin/env python3
"""Offline synthetic test of fit.py: renders a fake capture (capture.py's folder format) from our URDF with KNOWN injected
errors, runs fit.py on it and compares the recovered values with the truth.

  python3 calibration/synth.py [--out DIR] [--plan calibration/poses.yaml] [--tag-model sheet|tag] [--seed 0]

Rendering: every pixel's ray (2x2 supersampled, through the camera_info distortion incl. the 305g rational model) hits the
tag sheets (A4 pages with the tags.yaml layout and measured sizes; perturbed placement); the own gripper region of the wrist
cams is painted dark (plan.py's mask); blur 0.7 px, noise 2.5 grey levels, JPEG q90 (the rig streams JPEG). Head cam: 5 images
at HOME, wrist cams: 3 images per plan pose + HOME. Joint logs: q_meas = q_cmd + command lag (0.0028 rad/Nm x gravity torque).
Truth: q_true = q_meas + offset + c * tau(q_meas) (the fit's model).
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

import model as m

INJECT = dict(   # the task's example errors (+ smaller ones on every other parameter)
    off_left=[0.010, 0.030, -0.010, 0.008, -0.006, 0.0],    # J1 +0.01 (folds into the left base yaw), J2 +0.03
    off_right=[0.0, -0.006, 0.005, -0.004, 0.007, -0.010],  # J1 must be 0 (defines world); J6 -0.01 (folds into cam roll)
    base_left=[0.004, -0.005, 0.009, 0.012, -0.010, 0.013],  # rotvec [rad] (~0.6 deg), xyz [m] (~2 cm)
    head=[0.010, -0.012, 0.008, 0.006, -0.005, 0.006],       # ~1 deg, ~1 cm (camera frame)
    cam_left=[0.006, -0.008, 0.010, 0.003, -0.003, 0.0025],  # ~0.8 deg, ~5 mm
    cam_right=[-0.007, 0.005, -0.009, -0.0025, 0.003, -0.003],
    sag_left=[0.0020, 0.0040], sag_right=[0.0015, 0.0030],   # rad / N m on J3, J4 (~0.012 / 0.005 rad at HOME)
)
# real-rig-sized errors (CAL1 home check: left wrist cam 41 mm / 8.1 deg, right 42 mm / 1.8 deg vs the URDF head cam)
INJECT_LARGE = dict(INJECT, off_left=[0.02, 0.05, -0.04, 0.03, -0.03, 0.03], off_right=[0.0, -0.02, 0.02, -0.015, 0.02, -0.02],
                    base_left=[0.01, -0.01, 0.02, 0.02, -0.02, 0.01], head=[0.02, -0.015, 0.02, 0.025, -0.02, 0.01],
                    cam_left=[0.08, -0.10, 0.06, 0.015, -0.02, 0.015], cam_right=[-0.02, 0.025, -0.02, -0.02, 0.02, -0.015])
LAG = 0.0028


class Renderer:
    def __init__(self, tags, sheets_T, cams, masks):
        self.tags, self.sheets_T, self.cams, self.masks, self.rays = tags, sheets_T, cams, masks, {}
        self.bits = {i: cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), i, 8, borderBits=1)
                     > 127 for i in tags["size"]}

    def ray(self, cam):
        if cam not in self.rays:
            c = self.cams[cam]
            K, D = m.cam_KD(c)
            u, v = np.meshgrid(np.arange(c["width"] * 2) / 2 - 0.25, np.arange(c["height"] * 2) / 2 - 0.25)
            n = m.undistort(np.c_[u.ravel(), v.ravel()], K, D)
            self.rays[cam] = np.c_[n, np.ones(len(n))]
        return self.rays[cam]

    def render(self, cam, T_wc, rng):
        c = self.cams[cam]
        H2, W2 = c["height"] * 2, c["width"] * 2
        d = self.ray(cam)
        yy, xx = np.mgrid[0:H2, 0:W2]
        img = (150 + 12 * np.sin(xx / 97.0) * np.cos(yy / 61.0)).ravel()
        Tcw = m.inv(T_wc)
        for name, sh in self.tags["sheets"].items():
            Tc = Tcw @ self.sheets_T[name]
            H = np.c_[Tc[:3, 0], Tc[:3, 1], Tc[:3, 3]]
            s = d @ np.linalg.inv(H).T
            ok = s[:, 2] > 1e-9
            uv = np.full((len(d), 2), 1e9)
            uv[ok] = s[ok, :2] / s[ok, 2:]
            board = len(sh["ids"]) > 1
            w, h = (0.210, 0.297) if board else (0.210, 0.1485)
            f = self.tags["size"][sh["ids"][0]] / (0.045 if board else 0.080)
            page = ok & (np.abs(uv[:, 0]) < w * f / 2) & (np.abs(uv[:, 1]) < h * f / 2)
            img[page] = 225
            for i, Tt in sh["T_sheet_tag"].items():
                sz = self.tags["size"][i]
                tu, tv = uv[page, 0] - Tt[0, 3], uv[page, 1] - Tt[1, 3]
                ins = (np.abs(tu) < sz / 2) & (np.abs(tv) < sz / 2)
                col = np.clip(((tu[ins] + sz / 2) / sz * 8).astype(int), 0, 7)
                row = np.clip(((sz / 2 - tv[ins]) / sz * 8).astype(int), 0, 7)
                vals = np.where(self.bits[i][row, col], 225, 25)
                idx = np.flatnonzero(page)[ins]
                img[idx] = vals
        img = img.reshape(H2, W2)
        img = img.reshape(c["height"], 2, c["width"], 2).mean((1, 3))
        if cam in self.masks:
            img[self.masks[cam] > 0] = 45
        img = img * (0.9 + 0.2 * np.linspace(0, 1, c["width"])[None, :])
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def truth_model(C, inj):
    T = dict(head=C.head @ m.se3(inj["head"]), base_left=C.base["left"] @ m.se3(inj["base_left"]), base_right=C.base["right"])
    for a in m.ARMS:
        T[f"cam_{a}"] = C.cam[a] @ m.se3(inj[f"cam_{a}"])
        T[f"off_{a}"] = np.array(inj[f"off_{a}"])
        T[f"sag_{a}"] = np.array(inj[f"sag_{a}"])
    return T


def cam_pose(C, Tr, arm, q_meas):
    q = np.array(q_meas) + Tr[f"off_{arm}"]
    q[[2, 3]] += Tr[f"sag_{arm}"] * C.tau(arm, q_meas)[[2, 3]]
    return C.T_gb(arm, q, Tr[f"base_{arm}"]) @ Tr[f"cam_{arm}"], q


def make(out, plan_path, seed, inj=INJECT, frames=(5, 3)):
    import plan as pl
    rng = np.random.default_rng(seed)
    C, tags = m.Chains(), m.load_tags()
    cams = m.nominal_cameras()
    coll = pl.Collision(C)
    masks = {m.WRIST_CAM[a]: pl.finger_hull(C, coll, a, cams[m.WRIST_CAM[a]]) for a in m.ARMS}
    sheets_T = {}
    for n, sh in tags["sheets"].items():               # placement error vs nominal: +-1 cm, +-3 deg yaw, ~0.4 deg tilt
        p = np.r_[rng.normal(0, 0.004, 2), rng.normal(0, 0.05), rng.normal(0, 0.01, 2), rng.normal(0, 0.0005)]
        sheets_T[n] = sh["T_nominal"] @ m.se3(p)
    Tr = truth_model(C, inj)
    R = Renderer(tags, sheets_T, cams, masks)
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    views = []

    def add(vid, cam, arm, Twc, q, q_cmd, n):
        files = []
        for k in range(n):
            f = f"img/{vid}_{cam}_{k}.jpg"
            open(os.path.join(out, f), "wb").write(R.render(cam, Twc, rng))
            files.append(f)
        views.append(dict(id=f"{vid}_{cam}", cam=cam, arm=arm, images=files, q=q, q_cmd=q_cmd, stamp=0.0))

    lagged = lambda a, q: [float(v) for v in np.array(q) + LAG * C.tau(a, q)]
    q_home = {a: lagged(a, m.HOME) for a in m.ARMS}
    add("head0", m.HEAD_CAM, None, Tr["head"], q_home, None, frames[0])
    for a in m.ARMS:
        add("head0", m.WRIST_CAM[a], a, cam_pose(C, Tr, a, q_home[a])[0], q_home, None, frames[0])
    P = yaml.safe_load(open(plan_path))
    for a in m.ARMS:
        k = 0
        for s in P["arms"][a]["sequence"]:
            if not s["capture"]:
                continue
            k += 1
            qm_ = lagged(a, s["q"])
            add(f"{a}{k:02d}", m.WRIST_CAM[a], a, cam_pose(C, Tr, a, qm_)[0], {a: qm_, ("right" if a == "left" else "left"): q_home[a]},
                {a: s["q"]}, frames[1])
    json.dump(cams, open(os.path.join(out, "cameras.json"), "w"), indent=1)
    json.dump(views, open(os.path.join(out, "views.json"), "w"), indent=1)
    yaml.safe_dump(dict(inject={k: list(map(float, v)) for k, v in inj.items()}, seed=seed,
                        sheets={n: T.tolist() for n, T in sheets_T.items()}),
                   open(os.path.join(out, "truth.yaml"), "w"), default_flow_style=None)
    return C, Tr, sheets_T, P


def compare(C, Tr, sheets_T, S, P, plan):
    o6 = lambda a: C.org[a][5]
    rows = {}
    rows["head cam"] = m.pose_err(S["head"], Tr["head"])
    # left base incl. J1 offset (gauge fold): compare link1's frame at q1 = 0
    L1 = lambda base, off: base @ C.org["left"][0] @ m.rz(off)
    rows["left base (+J1 fold)"] = m.pose_err(L1(S["base_left"], S["off_left"][0]), L1(Tr["base_left"], Tr["off_left"][0]))
    for a in m.ARMS:
        # wrist cam incl. J6 offset fold: compare link5 -> camera at q6 = 0
        W = lambda off6, cam: o6(a) @ m.rz(off6) @ C.gb[a] @ cam
        rows[f"{a} wrist cam (+J6 fold)"] = m.pose_err(W(S[f"off_{a}"][5], S[f"cam_{a}"]), W(Tr[f"off_{a}"][5], Tr[f"cam_{a}"]))
    off = {a: [round(math.degrees(S[f"off_{a}"][j] - Tr[f"off_{a}"][j]), 4) for j in range(1, 5)] for a in m.ARMS}
    sag = {a: [round(float(v), 5) for v in S[f"sag_{a}"] - Tr[f"sag_{a}"]] for a in m.ARMS}
    sheets = {n: m.pose_err(S[f"body_{n}"], T) for n, T in sheets_T.items() if f"body_{n}" in S} if any(
        k.startswith("body_BOARD") for k in S) else {}
    # TCP position error over the plan poses (true model vs fitted model, same measured joints)
    tcp = []
    for a in m.ARMS:
        for s in plan["arms"][a]["sequence"]:
            qm_ = np.array(s["q"])
            qt = qm_ + Tr[f"off_{a}"]
            qt[[2, 3]] += Tr[f"sag_{a}"] * C.tau(a, qm_)[[2, 3]]
            qf = qm_ + S[f"off_{a}"]
            qf[[2, 3]] += S[f"sag_{a}"] * C.tau(a, qm_)[[2, 3]]
            Tt = C.T_gb(a, qt, Tr[f"base_{a}"]) @ C.tcp[a]
            Tf = C.T_gb(a, qf, S[f"base_{a}"]) @ C.tcp[a]
            tcp.append(np.linalg.norm(Tt[:3, 3] - Tf[:3, 3]) * 1e3)
    return dict(pose_errors_mm_deg={k: [round(v[0], 3), round(v[1], 4)] for k, v in rows.items()},
                joint_offset_err_deg_J2_J5=off, sag_err_rad_per_Nm=sag,
                sheet_errors_mm_deg={k: [round(v[0], 3), round(v[1], 4)] for k, v in sheets.items()},
                tcp_pos_err_mm=dict(max=round(float(max(tcp)), 3), rms=round(float(np.sqrt(np.mean(np.square(tcp)))), 3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/calib_synth")
    ap.add_argument("--plan", default=os.path.join(m.HERE, "poses.yaml"))
    ap.add_argument("--tag-model", default="sheet", choices=["sheet", "tag"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="keep the rendered capture in --out (only re-fit)")
    ap.add_argument("--large", action="store_true", help="real-rig-sized injected errors (INJECT_LARGE)")
    a = ap.parse_args()
    if a.reuse:
        C = m.Chains()
        Tr = truth_model(C, INJECT_LARGE if a.large else INJECT)
        rng = np.random.default_rng(a.seed)
        tags = m.load_tags()
        sheets_T = {}
        for n, sh in tags["sheets"].items():
            p = np.r_[rng.normal(0, 0.004, 2), rng.normal(0, 0.05), rng.normal(0, 0.01, 2), rng.normal(0, 0.0005)]
            sheets_T[n] = sh["T_nominal"] @ m.se3(p)
        plan = yaml.safe_load(open(a.plan))
    else:
        C, Tr, sheets_T, plan = make(a.out, a.plan, a.seed, INJECT_LARGE if a.large else INJECT)
    import fit
    sys.argv = ["fit.py", a.out, "--tag-model", a.tag_model, "--out", os.path.join(a.out, f"fit_{a.tag_model}"), "--redetect"]
    R, S, P = fit.main()
    res = compare(C, Tr, sheets_T, S, P, plan)
    res["rms_px"] = R["rms_px"]
    res["residuals"] = R["residuals"]
    print("\n=== synthetic recovery (fit - truth) ===")
    res = fit.plain(res)
    print(yaml.safe_dump(res, default_flow_style=None, sort_keys=False, width=140))
    yaml.safe_dump(res, open(os.path.join(a.out, f"fit_{a.tag_model}", "synth_compare.yaml"), "w"), default_flow_style=None,
                   sort_keys=False, width=140)


if __name__ == "__main__":
    main()
