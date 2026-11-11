#!/usr/bin/env python3
"""Hover check on the REAL rig (run container, rclpy only, like capture.py): drives ONE arm through a hover plan made by
`hover.py plan` (joint commands, collision-checked offline), holds at every hover, records joints + head-cam + wrist-cam images.

  python3 hover_rig.py OUT PLAN.json [--heights 30 15] [--vmax 0.12] [--hold 3] [--no-correct] [--dry-run]

Head-cam reference images (both arms at HOME) are taken before the first and after the last move. At each hover: settle, one
encoder-side correction (re-command q_cmd + (q_cmd - q_meas), only if 0.002 < |err| < 0.03 rad), hold --hold s, then images.
STOP-AND-HOLD (exit 2, no further goals; SIGINT cancels the active goal = the controller holds): goal rejected / failed,
|q_meas - q_cmd| > --max-err after settling (contact?), the other arm moving, missing images.
"""
import argparse
import json
import math
import os
import signal
import sys
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

ARMS = ("left", "right")
WRIST_CAM = {"left": "cam_305g", "right": "cam_305g_b"}
HEAD_CAM = "cam_335lg"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("plan")
ap.add_argument("--heights", type=int, nargs="+", default=None, help="hover heights [mm] to visit (default: all in the plan)")
ap.add_argument("--vmax", type=float, default=0.12)
ap.add_argument("--hold", type=float, default=3.0)
ap.add_argument("--max-err", type=float, default=0.04)
ap.add_argument("--home-tol", type=float, default=0.05)
ap.add_argument("--no-correct", action="store_true")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()


class Rig(Node):
    def __init__(self, cams):
        super().__init__(f"autodemo_hover_{os.getpid()}")
        self.lock = threading.Lock()
        self.q, self.qt, self.grip, self.img, self.info = {}, {}, {}, {}, {}
        for arm in ARMS:
            self.create_subscription(JointState, f"/{arm}/joint_states", lambda m, arm=arm: self.on_js(arm, m), qos_profile_sensor_data)
        for c in cams:
            self.create_subscription(CompressedImage, f"/cam_hal/{c}/color/compressed", lambda m, c=c: self.on_img(c, m),
                                     qos_profile_sensor_data)
            self.create_subscription(CameraInfo, f"/cam_hal/{c}/color/camera_info", lambda m, c=c: self.info.__setitem__(c, m),
                                     qos_profile_sensor_data)
        self.cl = {arm: ActionClient(self, FollowJointTrajectory, f"/{arm}/arm_controller/follow_joint_trajectory") for arm in ARMS}

    def on_js(self, arm, m):
        d = dict(zip(m.name, m.position))
        try:
            q = [d[f"{arm}_joint{i}"] for i in range(1, 7)]
        except KeyError:
            return
        with self.lock:
            self.q[arm], self.qt[arm], self.grip[arm] = q, time.time(), d.get(f"{arm}_gripper")

    def on_img(self, c, m):
        with self.lock:
            self.img.setdefault(c, []).append((time.time(), m))
            del self.img[c][:-10]

    def joints(self, arm):
        with self.lock:
            if arm not in self.q or time.time() - self.qt[arm] > 0.5:
                raise RuntimeError(f"no fresh /{arm}/joint_states")
            return list(self.q[arm])

    def still(self, arm, timeout=4.0, tol=0.002):
        t0 = time.time()
        while True:
            qs = []
            for _ in range(15):
                qs.append(self.joints(arm))
                time.sleep(0.02)
            span = max(max(c) - min(c) for c in zip(*qs))
            if span < tol or time.time() - t0 > timeout:
                return [sum(c) / len(c) for c in zip(*qs)], span

    def grab(self, cams, n, after, timeout=5.0):
        got = {c: [] for c in cams}
        t0 = time.time()
        while any(len(v) < n[c] for c, v in got.items()):
            if time.time() - t0 > timeout:
                raise RuntimeError(f"images missing: { {c: len(v) for c, v in got.items()} }")
            with self.lock:
                for c in cams:
                    for t, m in self.img.get(c, []):
                        if t > after and len(got[c]) < n[c] and (not got[c] or t > got[c][-1][0] + 0.1):
                            got[c].append((t, m))
            time.sleep(0.02)
        return got


class Stop(Exception):
    pass


def main():
    plan = json.load(open(a.plan))
    arm, home = plan["arm"], plan["home"]
    other = "right" if arm == "left" else "left"
    steps = [s for s in plan["steps"] if not s["capture"] or a.heights is None or int(round(s["height"] * 1000)) in a.heights]
    cams = [HEAD_CAM, WRIST_CAM[arm]]
    rclpy.init()
    n = Rig(cams)
    ex = MultiThreadedExecutor()
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    active = {}

    def on_sigint(*_):
        g = active.get("goal")
        if g is not None:
            print("\nSIGINT: cancelling the active goal (controller holds)", flush=True)
            g.cancel_goal_async()
            time.sleep(0.5)
        os._exit(2)
    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGTERM, on_sigint)

    t0 = time.time()
    while any(x not in n.q for x in ARMS) or any(c not in n.info for c in cams):
        if time.time() - t0 > 15:
            sys.exit("missing joint_states / camera_info after 15 s")
        time.sleep(0.05)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    cj, vj = os.path.join(a.out, "cameras.json"), os.path.join(a.out, "views.json")
    cameras = json.load(open(cj)) if os.path.exists(cj) else {}
    for c in cams:
        i = n.info[c]
        cameras[c] = dict(width=i.width, height=i.height, K=list(i.k), D=list(i.d), model=i.distortion_model, frame_id=i.header.frame_id)
    views = json.load(open(vj)) if os.path.exists(vj) else []
    tag = time.strftime("%H%M%S")

    def record(vid, kind, cam, q, extra, imgs):
        files = []
        for k, (t, m) in enumerate(imgs):
            f = f"img/{vid}_{cam}_{k}.jpg"
            with open(os.path.join(a.out, f), "wb") as fh:
                fh.write(bytes(m.data))
            files.append(f)
        views.append(dict(id=f"{vid}_{cam}", kind=kind, cam=cam, arm=(None if cam == HEAD_CAM and kind == "ref" else arm),
                          images=files, q=q, grip={x: n.grip.get(x) for x in ARMS}, stamp=time.time(), **extra))
        json.dump(cameras, open(cj, "w"), indent=1)
        json.dump(views, open(vj, "w"), indent=1)

    def ref(name):
        q = {x: n.still(x)[0] for x in ARMS}
        got = n.grab([HEAD_CAM], {HEAD_CAM: 8}, time.time())
        record(f"ref_{arm}_{name}{tag}", "ref", HEAD_CAM, q, {}, got[HEAD_CAM])
        print(f"reference head images ({name}) saved", flush=True)

    for x in ARMS:
        d = max(abs(u - v) for u, v in zip(n.joints(x), home))
        if d > a.home_tol:
            sys.exit(f"{x} arm is {d:.3f} rad from HOME (> {a.home_tol})")
    q_other0 = n.joints(other)
    if not n.cl[arm].wait_for_server(timeout_sec=10):
        sys.exit("no action server")

    def move(q1, cur, Tmin=3.0):
        dq = max(abs(u - v) for u, v in zip(q1, cur))
        T = max(Tmin, dq / a.vmax)
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = [f"{arm}_joint{j}" for j in range(1, 7)]
        K = max(10, int(T * 10))
        for j in range(1, K + 1):
            u = j / K
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            p = JointTrajectoryPoint()
            p.positions = [c0 + u * (c1 - c0) for c0, c1 in zip(cur, q1)]
            t = T * j / K
            p.time_from_start.sec, p.time_from_start.nanosec = int(t), int((t % 1) * 1e9)
            g.trajectory.points.append(p)
        f = n.cl[arm].send_goal_async(g)
        while not f.done():
            time.sleep(0.01)
        h = f.result()
        if not h.accepted:
            raise Stop("goal rejected")
        active["goal"] = h
        rf = h.get_result_async()
        while not rf.done():
            time.sleep(0.02)
        active.pop("goal")
        r = rf.result()
        if r.status != 4 or r.result.error_code != 0:
            raise Stop(f"goal status {r.status} error_code {r.result.error_code} '{r.result.error_string}'")
        time.sleep(1.0)
        q, span = n.still(arm)
        err = max(abs(u - v) for u, v in zip(q, q1))
        if err > a.max_err:
            raise Stop(f"|q - cmd| {err:.3f} rad > {a.max_err} (contact?)")
        if max(abs(u - v) for u, v in zip(n.joints(other), q_other0)) > 0.02:
            raise Stop(f"{other} arm moved")
        return q, err, dq, T

    ncap = sum(s["capture"] for s in steps)
    print(f"{arm}: {len(steps)} steps, {ncap} hovers, vmax {a.vmax}{' (DRY RUN)' if a.dry_run else ''}", flush=True)
    if not a.dry_run:
        ref("start")
    cur, k = n.joints(arm), 0
    i = 0
    try:
        for i, s in enumerate(steps):
            q1 = [float(v) for v in s["q_cmd"]]
            dq = max(abs(u - v) for u, v in zip(q1, cur))
            print(f"[{i + 1}/{len(steps)}] {s['label']:22s} max dq {dq:.3f} rad", flush=True)
            if a.dry_run:
                cur = q1
                continue
            q, err, _, _ = move(q1, cur)
            cur = q
            if not s["capture"]:
                continue
            q_first, qc_sent = q, q1
            e = [u - v for u, v in zip(q1, q)]
            if not a.no_correct and 0.002 < max(abs(x) for x in e) < 0.03:
                qc_sent = [u + x for u, x in zip(q1, e)]
                q, _, _, _ = move(qc_sent, cur, Tmin=2.0)
                cur = q
            th = time.time()
            time.sleep(a.hold)
            q, span = n.still(arm)
            got = n.grab(cams, {HEAD_CAM: 5, WRIST_CAM[arm]: 3}, th)
            k += 1
            extra = dict(label=s["label"], q_cmd=q1, q_cmd_sent=qc_sent, q_first=q_first, still_span=span,
                         target=dict(tid=s["tid"], corner=s["corner"], c=s["c"], height=s["height"], yaw_deg=s["yaw_deg"]))
            qq = {arm: q, other: n.joints(other)}
            for c in cams:
                record(f"{s['label']}_{tag}", "hover", c, qq, extra, got[c])
            print(f"    hover {k}/{ncap}: |q_first - cmd| {max(abs(x) for x in e):.4f}, |q - cmd| "
                  f"{max(abs(u - v) for u, v in zip(q, q1)):.4f} rad", flush=True)
    except (Stop, RuntimeError) as ex_:
        print(f"STOP-AND-HOLD at step {i + 1}: {ex_}. No further goals sent; {k} hovers saved.", flush=True)
        return 2
    if not a.dry_run:
        ref("end")
    print(f"{arm}: done, {k} hovers in {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    rclpy.try_shutdown()
    sys.exit(rc)
