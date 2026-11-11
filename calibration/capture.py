#!/usr/bin/env python3
"""Calibration captures on the REAL rig. Runs inside the rig's run container (ros2-ws-run-1: its rclpy, control_msgs, ROS env),
like scripts/rig_jog/jog.py: docker cp calibration/ in, docker exec python3. Needs only rclpy + PyYAML (no repo imports).

  python3 capture.py OUT head [--frames 5]
      no motion: head cam (cam_335lg) + both wrist cams at the current pose (arms at HOME), --frames images each.
  python3 capture.py OUT arm left|right [--plan poses.yaml] [--frames 3] [--vmax 0.15] [--dry-run]
      drives ONE arm through the plan's sequence (other arm must stay at HOME), slow quintic FollowJointTrajectory per step
      (joint-linear path, as plan.py checked), waits until the arm is still, then records joint_states + the arm's wrist-cam
      colour images (+ camera_info). Starts and ends at HOME.
STOP-AND-HOLD: on a rejected / failed goal, a tracking error > --max-err, the other arm moving, missing images or Ctrl-C, no
further goal is sent (Ctrl-C cancels the active goal: the controller holds where the arm is); exit code 2. Grippers untouched.
Output (appended per view, so a stopped run keeps what it took): OUT/cameras.json, OUT/views.json, OUT/img/*.jpg (calibration/model.py).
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
import yaml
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
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("mode", choices=["head", "arm"])
ap.add_argument("arm", nargs="?", choices=ARMS)
ap.add_argument("--plan", default=os.path.join(HERE, "poses.yaml"))
ap.add_argument("--frames", type=int, default=None, help="images per view (head 5, arm 3)")
ap.add_argument("--vmax", type=float, default=0.15, help="max joint speed [rad/s] of a step (min step time 3 s)")
ap.add_argument("--home-tol", type=float, default=0.05, help="both arms must start within this of HOME [rad]")
ap.add_argument("--max-err", type=float, default=0.06, help="stop if |measured - commanded| exceeds this after a step [rad]")
ap.add_argument("--settle", type=float, default=1.0, help="wait after a step before checking stillness [s]")
ap.add_argument("--dry-run", action="store_true", help="read joints, print the moves; send nothing")
a = ap.parse_args()
if a.mode == "arm" and not a.arm:
    sys.exit("arm mode needs left|right")
frames = a.frames or (5 if a.mode == "head" else 3)


class Rig(Node):
    def __init__(self, cams):
        super().__init__(f"autodemo_calib_capture_{os.getpid()}")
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
        """Mean joints over 0.3 s once they change by < tol [rad] (or after timeout) + their std."""
        t0 = time.time()
        while True:
            qs = []
            for _ in range(15):
                qs.append(self.joints(arm))
                time.sleep(0.02)
            span = max(max(c) - min(c) for c in zip(*qs))
            if span < tol or time.time() - t0 > timeout:
                mean = [sum(c) / len(c) for c in zip(*qs)]
                return mean, [math.sqrt(sum((x - mu) ** 2 for x in c) / len(c)) for c, mu in zip(zip(*qs), mean)], span

    def grab(self, cams, n, after, timeout=5.0):
        """n colour images per camera received after `after` (wall time), spaced >= 0.1 s."""
        got = {c: [] for c in cams}
        t0 = time.time()
        while any(len(v) < n for v in got.values()):
            if time.time() - t0 > timeout:
                raise RuntimeError(f"images missing: { {c: len(v) for c, v in got.items()} }")
            with self.lock:
                for c in cams:
                    for t, m in self.img.get(c, []):
                        if t > after and len(got[c]) < n and (not got[c] or t > got[c][-1][0] + 0.1):
                            got[c].append((t, m))
            time.sleep(0.02)
        return got


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


class Stop(Exception):
    pass


def main():
    plan = yaml.safe_load(open(a.plan)) if a.mode == "arm" else None
    home = plan["home"] if plan else None
    cams = [HEAD_CAM] + [WRIST_CAM[x] for x in ARMS] if a.mode == "head" else [WRIST_CAM[a.arm]]
    rclpy.init()
    n = Rig(cams)
    ex = MultiThreadedExecutor()
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    active = {}

    def on_sigint(*_):
        g = active.get("goal")
        if g is not None:
            print("\nCtrl-C: cancelling the active goal (controller holds)", flush=True)
            g.cancel_goal_async()
            time.sleep(0.5)
        os._exit(2)
    signal.signal(signal.SIGINT, on_sigint)

    t0 = time.time()
    while any(x not in n.q for x in ARMS) or any(c not in n.info for c in cams):
        if time.time() - t0 > 15:
            sys.exit(f"missing after 15 s: joint_states {[x for x in ARMS if x not in n.q]}, camera_info {[c for c in cams if c not in n.info]}")
        time.sleep(0.05)
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    cj = os.path.join(a.out, "cameras.json")
    cameras = json.load(open(cj)) if os.path.exists(cj) else {}
    for c in cams:
        i = n.info[c]
        cameras[c] = dict(width=i.width, height=i.height, K=list(i.k), D=list(i.d), model=i.distortion_model, frame_id=i.header.frame_id)
    vj = os.path.join(a.out, "views.json")
    views = json.load(open(vj)) if os.path.exists(vj) else []
    tag = time.strftime("%H%M%S")

    def record(vid, cam, arm, q_cmd, q, q_std, imgs):
        files = []
        for k, (t, m) in enumerate(imgs):
            f = f"img/{vid}_{cam}_{k}.jpg"
            with open(os.path.join(a.out, f), "wb") as fh:
                fh.write(bytes(m.data))
            files.append(f)
        views.append(dict(id=f"{vid}_{cam}", cam=cam, arm=arm, images=files, q=q, q_std=q_std, q_cmd=q_cmd,
                          grip={x: n.grip.get(x) for x in ARMS}, stamp=stamp(imgs[0][1]), format=imgs[0][1].format))
        json.dump(cameras, open(cj, "w"), indent=1)
        json.dump(views, open(vj, "w"), indent=1)

    if a.mode == "head":
        q, qs = {}, {}
        for x in ARMS:
            q[x], qs[x], _ = n.still(x)
        got = n.grab(cams, frames, time.time())
        for c in cams:
            arm = None if c == HEAD_CAM else next(x for x in ARMS if WRIST_CAM[x] == c)
            record(f"head{tag}", c, arm, None, q, qs, got[c])
        print(f"head capture: {len(cams)} cams x {frames} images, joints {json.dumps({x: [round(v, 4) for v in q[x]] for x in ARMS})}")
        return 0

    arm, other = a.arm, ("right" if a.arm == "left" else "left")
    seq = [s for s in plan["arms"][arm]["sequence"]]
    if max(abs(u - v) for u, v in zip(seq[-1]["q"], home)) > 1e-6:
        seq.append(dict(q=home, capture=False))
    for x in ARMS:
        d = max(abs(u - v) for u, v in zip(n.joints(x), home))
        if d > a.home_tol:
            sys.exit(f"{x} arm is {d:.3f} rad from HOME (> {a.home_tol}): bring both arms to HOME first (stack start-up does)")
    q_other0 = n.joints(other)
    if not n.cl[arm].wait_for_server(timeout_sec=10):
        sys.exit(f"no action server /{arm}/arm_controller/follow_joint_trajectory")
    ncap = sum(s["capture"] for s in seq)
    print(f"{arm}: {len(seq)} steps, {ncap} captures, vmax {a.vmax} rad/s{' (DRY RUN)' if a.dry_run else ''}", flush=True)
    cur, k = n.joints(arm), 0
    try:
        for i, s in enumerate(seq):
            q1 = [float(v) for v in s["q"]]
            dq = max(abs(u - v) for u, v in zip(q1, cur))
            T = max(3.0, dq / a.vmax)
            print(f"[{i + 1}/{len(seq)}] {'capture' if s['capture'] else 'via    '} max dq {dq:.3f} rad, {T:.1f} s", flush=True)
            if a.dry_run:
                cur = q1
                continue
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
            time.sleep(a.settle)
            q, qstd, span = n.still(arm)
            err = max(abs(u - v) for u, v in zip(q, q1))
            if err > a.max_err:
                raise Stop(f"tracking error {err:.3f} rad > {a.max_err}")
            if max(abs(u - v) for u, v in zip(n.joints(other), q_other0)) > 0.02:
                raise Stop(f"{other} arm moved")
            cur = q
            if s["capture"]:
                k += 1
                got = n.grab([WRIST_CAM[arm]], frames, time.time())
                record(f"{arm}{k:02d}", WRIST_CAM[arm], arm, {arm: q1}, {arm: q, other: n.joints(other)},
                       {arm: qstd}, got[WRIST_CAM[arm]])
                print(f"    saved view {k}/{ncap}: |q - cmd| max {err:.4f} rad, still span {span:.4f}", flush=True)
    except (Stop, RuntimeError) as e:
        print(f"STOP-AND-HOLD at step {i + 1}: {e}. No further goals sent; {k} views saved in {a.out}.", flush=True)
        return 2
    print(f"{arm}: done, {k} views in {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    rclpy.try_shutdown()
    sys.exit(rc)
