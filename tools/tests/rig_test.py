#!/usr/bin/env python3
"""PASS/FAIL test of the bimanual PiperX rig world (worlds/piperx_rig.sdf).

Drives a paused gz sim from outside over gz transport (the same interface task 3
uses) and checks:
  a) arm base and camera poses (sim truth from /piperx/state, read off the ECM)
     against the expanded rig URDF (forward kinematics at the sim's joint values),
     <= 2 cm / 2 deg; camera intrinsics (camera_info) against
     rig_description/cameras.yaml: resolution exact, implied HFOV <= 2 deg,
     principal point <= 2 px;
  b) both arms hold the home pose: tcp drift < 1 cm over 10 s;
  c) joint targets per arm reach < 0.05 rad, gripper open/close < 5 mm;
  d) saves RGB / depth (16-bit mm PNG + false colour) / segmentation frames of the
     scene camera and both wrist cameras;
  plus the gz / MuJoCo log scan of sim_test.py.

  rig_test.py --out DIR [--frames DIR] [--log gz_sim.log] [--allow REGEX]
Writes DIR/summary.json, DIR/summary.txt; exit code 0 = all checks pass.
"""
import argparse
import json
import math
import os
import struct
import sys
import threading
import time
import zlib

import numpy as np
import yaml
from gz.msgs.camera_info_pb2 import CameraInfo
from gz.msgs.double_pb2 import Double
from gz.msgs.double_v_pb2 import Double_V
from gz.msgs.image_pb2 import Image
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.world_control_pb2 import WorldControl
from gz.transport import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piperx_kin as pk  # noqa: E402
from sim_test import call, log_problems  # noqa: E402

WORLD = "piperx_rig"
CAMS = yaml.safe_load(open(os.path.join(pk.HERE, "..", "rig_description", "cameras.yaml")))["cameras"]
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
POS_TOL, ROT_TOL, FOV_TOL, PP_TOL = 0.02, 2.0, 2.0, 2.0
DRIFT_TOL, JOINT_TOL, GRIP_TOL = 0.01, 0.05, 0.005
HOLD_S, SETTLE_S, MOVE_S = 10.0, 1.0, 4.0
# Joint targets (left arm; the right arm mirrors joint1/4/6), inside the URDF limits and
# clear of the lightbox; gripper opening per target.
TARGETS = [([0.35, 1.10, -0.90, 0.40, -0.50, 0.60], 0.08),
           ([-0.25, 0.45, -0.25, -0.60, 0.60, -1.00], 0.0),
           ([0.10, 1.40, -1.30, 0.20, 0.80, 0.30], 0.05),
           (pk.HOME, 0.0)]
MIRROR = np.array([-1, 1, 1, -1, 1, -1])


def T_of(p7):
    x, y, z, qw, qx, qy, qz = p7
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    T[:3, 3] = (x, y, z)
    return T


def write_png(path, a):
    """Minimal PNG writer (no PIL in the image): uint8 HxW / HxWx3, uint16 HxW."""
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.dtype == np.uint16:
        depth, ctype, raw = 16, 0, a.astype(">u2").tobytes()
        row = w * 2
    else:
        ctype = 2 if a.ndim == 3 else 0
        depth, raw = 8, a.astype(np.uint8).tobytes()
        row = w * (3 if ctype == 2 else 1)
    data = b"".join(b"\x00" + raw[i * row:(i + 1) * row] for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


def false_colour(d, near, far):
    """Depth [m] -> turbo-like RGB; invalid (0) black."""
    t = np.clip((d - near) / (far - near), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    rgb = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    rgb[d <= 0] = 0
    return rgb


class Client:
    def __init__(self):
        self.node = Node()
        self.lock = threading.Lock()
        self.state, self.history, self.info, self.images = None, [], {}, {}
        self.want_images = False
        self.node.subscribe(StringMsg, "/piperx/state", self.on_state)
        self.pubs = {a: (self.node.advertise(f"/piperx/{a}/joint_cmd", Double_V),
                         self.node.advertise(f"/piperx/{a}/gripper_cmd", Double)) for a in pk.ARMS}
        self.topics = []
        for cam, c in CAMS.items():
            for kind in ("color", "depth"):
                self.topics.append((cam, kind))
            if c["parent"] == "world":
                self.topics.append((cam, "segmentation"))
        for cam, kind in self.topics:
            base = f"/cam_hal/{cam}/{kind}"
            self.node.subscribe(CameraInfo, base + "/camera_info",
                                lambda m, k=(cam, kind): self.on_info(k, m))

    def subscribe_images(self):
        """Late on purpose: gz renders a camera only while it has subscribers, and 8
        streams at 30 Hz cut the real-time factor several times over."""
        self.want_images = True
        for cam, kind in self.topics:
            base = f"/cam_hal/{cam}/{kind}"
            for img in (["/colored_map", "/labels_map"] if kind == "segmentation" else ["/image"]):
                self.node.subscribe(Image, base + img, lambda m, k=(cam, kind + img): self.on_image(k, m))

    def on_state(self, m):
        st = json.loads(m.data)
        with self.lock:
            self.state = st
            self.history.append(st)

    def on_info(self, k, m):
        with self.lock:
            self.info[k] = m

    def on_image(self, k, m):
        if self.want_images:
            with self.lock:
                self.images[k] = m

    def t(self):
        with self.lock:
            return self.state["t"] if self.state else -1.0

    def wait_sim(self, t_sim, wall_timeout=300):
        end = time.time() + wall_timeout
        while self.t() < t_sim:
            if time.time() > end:
                raise TimeoutError(f"sim time stuck at {self.t():.2f} s (wanted {t_sim:.2f})")
            time.sleep(0.02)
        with self.lock:
            return self.state

    def command(self, arm, q6, grip):
        m = Double_V()
        m.data.extend([float(v) for v in q6])
        self.pubs[arm][0].publish(m)
        g = Double()
        g.data = float(grip)
        self.pubs[arm][1].publish(g)


def check(name, ok, value, limit):
    return {"name": name, "pass": bool(ok), "value": value, "limit": limit}


def pose_checks(st, rig):
    """a) arm bases and camera optical frames vs the rig URDF."""
    q = {}
    for arm, s in st["arms"].items():
        q.update(rig.arm_q(arm, s["q"], s["grip"]))
    T = rig.fk(q)
    rows = []
    for arm, s in st["arms"].items():
        Ts, Tu = T_of(s["base"]), T[f"{arm}_base_link"]
        rows.append((f"{arm}_base_link", Ts, Tu))
        tcp = np.linalg.norm(np.array(s["tcp"]) - T[f"{arm}_tcp"][:3, 3])
        rows.append((f"{arm}_tcp (position only)", None, tcp))
    for sensor, p7 in st["cameras"].items():
        cam, kind = sensor.rsplit("_", 1)
        frame = f"{cam}_depth" if kind == "depth" else f"{cam}_color"    # colour + segmentation on the colour frame
        Ts = T_of(p7) @ np.linalg.inv(R_OPT_GZ)        # gz camera frame -> optical frame
        rows.append((f"{sensor} optical frame vs {frame}", Ts, T[frame]))
    out, metrics = [], {}
    for name, Ts, Tu in rows:
        if Ts is None:
            dp, dr = float(Tu), 0.0
        else:
            dp = float(np.linalg.norm(Ts[:3, 3] - Tu[:3, 3]))
            dr = pk.rot_err_deg(Ts[:3, :3], Tu[:3, :3])
        metrics[name] = {"pos_err_m": dp, "rot_err_deg": dr}
        out.append(check(f"pose {name}", dp <= POS_TOL and dr <= ROT_TOL,
                         f"{dp * 100:.3f} cm / {dr:.3f} deg", f"{POS_TOL * 100:.0f} cm / {ROT_TOL:.0f} deg"))
    return out, metrics


def intrinsics_checks(info):
    out, metrics = [], {}
    for (cam, kind), m in sorted(info.items()):
        ref = CAMS[cam]["color" if kind == "segmentation" else kind]
        k = list(m.intrinsics.k)
        fx, cx, fy, cy = k[0], k[2], k[4], k[5]
        hfov_s = math.degrees(2 * math.atan(m.width / (2 * fx)))
        vfov_s = math.degrees(2 * math.atan(m.height / (2 * fy)))
        hfov_r = math.degrees(2 * math.atan(ref["width"] / (2 * ref["fx"])))
        vfov_r = math.degrees(2 * math.atan(ref["height"] / (2 * ref["fy"])))
        res_ok = (m.width, m.height) == (ref["width"], ref["height"])
        dfov = max(abs(hfov_s - hfov_r), abs(vfov_s - vfov_r))
        dpp = max(abs(cx - ref["cx"]), abs(cy - ref["cy"]))
        metrics[f"{cam}/{kind}"] = dict(width=m.width, height=m.height, fx=fx, fy=fy, cx=cx, cy=cy,
                                        ref=ref, hfov_deg=hfov_s, vfov_deg=vfov_s, dfov_deg=dfov, dpp_px=dpp)
        out.append(check(f"intrinsics {cam}/{kind}", res_ok and dfov <= FOV_TOL and dpp <= PP_TOL,
                         f"{m.width}x{m.height} fx {fx:.2f} fy {fy:.2f} cx {cx:.2f} cy {cy:.2f} "
                         f"(dFOV {dfov:.3f} deg, dpp {dpp:.2f} px)",
                         f"{ref['width']}x{ref['height']}, FOV {FOV_TOL} deg, pp {PP_TOL} px"))
    return out, metrics


def save_frames(cl, frames):
    os.makedirs(frames, exist_ok=True)
    saved = []
    with cl.lock:
        imgs = dict(cl.images)
    for (cam, kind), m in sorted(imgs.items()):
        w, h = m.width, m.height
        tag = kind.replace("/image", "").replace("/", "_")
        if kind.startswith("depth"):
            d = np.frombuffer(m.data, dtype=np.float32).reshape(h, w).copy()
            d[~np.isfinite(d)] = 0.0              # out of range -> 0, as the Orbbec reports it
            ref = CAMS[cam]["depth"]
            d[(d < ref["near"]) | (d > ref["far"])] = 0.0
            write_png(os.path.join(frames, f"{cam}_depth_mm.png"), np.round(d * 1000).astype(np.uint16))
            write_png(os.path.join(frames, f"{cam}_depth_vis.png"), false_colour(d, ref["near"], ref["far"]))
            saved += [f"{cam}_depth_mm.png", f"{cam}_depth_vis.png"]
            valid = d[d > 0]
            print(f"  {cam} depth: {valid.size / d.size * 100:.0f}% valid, "
                  f"{valid.min() if valid.size else 0:.3f}..{valid.max() if valid.size else 0:.3f} m", flush=True)
        else:
            a = np.frombuffer(m.data, dtype=np.uint8).reshape(h, m.step // 3 if m.step else w, 3)[:, :w]
            write_png(os.path.join(frames, f"{cam}_{tag}.png"), a)
            saved.append(f"{cam}_{tag}.png")
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--log", default="gz_sim.log")
    ap.add_argument("--allow", default="")
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    frames = args.frames or os.path.join(args.out, "frames")
    t_wall = time.time()
    rig = pk.Rig()
    cl = Client()
    checks, metrics = [], {}

    play = WorldControl()
    play.pause = False
    if not call(cl.node, f"/world/{WORLD}/control", play, WorldControl, Boolean):
        print("Could not unpause the world")
        return 2
    try:
        # a) poses and intrinsics, once settled
        st = cl.wait_sim(SETTLE_S)
        c, metrics["poses"] = pose_checks(st, rig)
        checks += c
        end = time.time() + 30
        while len(cl.info) < len(cl.topics) and time.time() < end:
            time.sleep(0.1)
        with cl.lock:
            info = dict(cl.info)
        c, metrics["intrinsics"] = intrinsics_checks(info)
        checks += c
        checks.append(check("camera_info received for every stream", len(info) == len(cl.topics),
                            f"{len(info)}/{len(cl.topics)}", len(cl.topics)))

        # b) hold home for 10 s
        t0 = cl.t()
        with cl.lock:
            n0 = len(cl.history)
        cl.wait_sim(t0 + HOLD_S)
        with cl.lock:
            hist = [h for h in cl.history[n0:] if h["t"] <= t0 + HOLD_S + 1e-6]
        metrics["hold"] = {"duration_s": hist[-1]["t"] - hist[0]["t"], "samples": len(hist)}
        for arm in pk.ARMS:
            p = np.array([h["arms"][arm]["tcp"] for h in hist])
            drift = float(np.max(np.linalg.norm(p - p[0], axis=1)))
            jerr = float(np.max(np.abs(np.array([h["arms"][arm]["q"] for h in hist]) - np.array(pk.START[arm]))))
            metrics["hold"][arm] = {"tcp_drift_m": drift, "max_joint_err_rad": jerr, "tcp_start": p[0].tolist()}
            checks.append(check(f"hold home {arm}: tcp drift over {metrics['hold']['duration_s']:.1f} s",
                                drift < DRIFT_TOL, f"{drift * 1000:.3f} mm (max joint err {jerr:.2e} rad)",
                                f"{DRIFT_TOL * 100:.0f} cm"))

        # c) joint targets + gripper
        metrics["targets"] = []
        for k, (q_left, grip) in enumerate(TARGETS):
            home = q_left is pk.HOME          # both arms share the rig's home (not mirrored)
            goal = {"left": np.array(q_left), "right": np.array(q_left) * (1 if home else MIRROR)}
            for arm in pk.ARMS:
                cl.command(arm, goal[arm], grip)
            st = cl.wait_sim(cl.t() + MOVE_S)
            row = {"target": k, "grip": grip}
            for arm in pk.ARMS:
                s = st["arms"][arm]
                err = float(np.max(np.abs(np.array(s["q"]) - goal[arm])))
                gerr = abs(s["grip"] - grip)
                row[arm] = {"q": s["q"], "goal": goal[arm].tolist(), "max_joint_err_rad": err,
                            "grip": s["grip"], "grip_err_m": gerr, "tcp": s["tcp"]}
                checks.append(check(f"target {k} {arm}: joint error", err < JOINT_TOL,
                                    f"{err:.4f} rad", f"{JOINT_TOL} rad"))
                checks.append(check(f"target {k} {arm}: gripper {grip * 100:.0f} cm", gerr < GRIP_TOL,
                                    f"{s['grip'] * 1000:.2f} mm", f"{GRIP_TOL * 1000:.0f} mm"))
            metrics["targets"].append(row)
            print(f"target {k}: " + ", ".join(
                f"{a} err {row[a]['max_joint_err_rad']:.4f} rad grip {row[a]['grip'] * 1000:.1f} mm"
                for a in pk.ARMS), flush=True)

        # d) frames at home (back at home after the last target)
        cl.subscribe_images()
        n_img = sum(2 if k == "segmentation" else 1 for _, k in cl.topics)
        end = time.time() + 30
        while len(cl.images) < n_img and time.time() < end:
            time.sleep(0.1)
        saved = save_frames(cl, frames)
        metrics["frames"] = {"dir": frames, "files": saved}
        checks.append(check("frames saved (RGB + depth per camera, segmentation)", len(cl.images) == n_img,
                            f"{len(cl.images)}/{n_img} streams", n_img))
        metrics["final_state"] = cl.state
    except TimeoutError as e:
        checks.append(check("sim progressed", False, str(e), ""))

    mj_log = os.path.join(os.path.dirname(os.path.abspath(args.log)), "MUJOCO_LOG.TXT")
    probs = log_problems(args.log, mj_log, args.allow)
    checks.insert(0, check("load: no [Err] / NaN lines in the gz log, no MUJOCO_LOG", not probs,
                           probs[:5], []))
    ok = all(c["pass"] for c in checks)
    lines = [f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}: {c['value']} (limit {c['limit']})"
             for c in checks]
    lines.append(f"PIPERX_RIG {'PASS' if ok else 'FAIL'} ({sum(c['pass'] for c in checks)}/{len(checks)} "
                 f"checks, {time.time() - t_wall:.0f} s wall)")
    print("\n".join(lines), flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(dict(pass_all=ok, checks=checks, metrics=metrics, wall_s=round(time.time() - t_wall, 1),
                       urdf=rig.path, time=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1, default=float)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
