#!/usr/bin/env python3
"""Laptop-side executor: plays a checked sequence of trajectory / gripper / grip-check steps on ONE arm of the real rig
over DDS (CLI: the right arm; real_rig/backends.RealRobot runs one Executor per arm, one step at a time).
DRY-RUN BY DEFAULT: everything except sending goals. --execute sends whole FollowJointTrajectory goals to
/right/arm_controller/follow_joint_trajectory and GripperCommand goals to the gripper action; nothing else, ever.

  python3 executor.py SEQUENCE.json [--execute] [--result OUT.json] [--joint-states T] [--traj-action A]
                      [--gripper-action A] [--replay-joints JSON]   (dry-run only: joints from a file, rig not needed)
Runs in a ROS 2 Jazzy container on the laptop (rr.ros_docker()).

Before each trajectory goal: joint feedback fresh (<= --stale), the current joints match the step's start within its
tolerance (0.05 rad; 0.06 for the loaded steps; the trajectory is sent as planned: no re-timing, no start blending),
the trajectory stays under --vmax (0.30 rad/s) on every joint
and inside the URDF limits. While a goal runs: tracking error vs the planned trajectory <= --track-tol (0.15 rad), joint
feedback never older than --stale, Ctrl-C / STOP file. After it: result SUCCEEDED and |q - goal| <= the step's goal
tolerance within --settle s. Gripper checks: jaws on the wall after the close (1..10 mm), still holding after the lift,
jaws empty after the dump.
ANY failure -> cancel the active goal (the JTC holds: decelerate_on_cancel false), send NOTHING more (no homing, no
gripper open), write the reason and exit 2. Reason codes: start_mismatch, speed_cap, joint_limit, goal_rejected,
goal_aborted, goal_not_reached, tracking_error, joint_states_stale, no_joint_states, server_unavailable, empty_grasp,
bowl_still_in_jaws, gripper_not_reached, preflight_failed, operator_stop, unexpected_error.
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback

import numpy as np

# URDF limits of the rig arms (rig_description/urdf/bimanual_rig.urdf, master@b0221d8; both arms identical)
LO = np.array([-2.61799388, 0.0, -2.96705973, -1.41371669, -1.55334303, -2.84488668])
HI = np.array([2.61799388, 3.14159265, 0.0, 1.55334303, 1.55334303, 2.84488668])
MARGIN = 0.10
STATUS = {0: "UNKNOWN", 1: "ACCEPTED", 2: "EXECUTING", 3: "CANCELING", 4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}


class Fail(Exception):
    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def fmt(q):
    return "[" + ", ".join(f"{v:+.4f}" for v in q) + "]"


class JointFeed:
    def __init__(self, joints, grip):
        self.joints, self.grip_name = joints, grip
        self.lock = threading.Lock()
        self.q = self.grip = self.t = self.t_first = None
        self.n, self.max_gap = 0, 0.0

    def update(self, names, pos, now=None):
        idx = {n: i for i, n in enumerate(names)}
        if not all(j in idx for j in self.joints):
            return
        with self.lock:
            now = time.monotonic() if now is None else now
            self.q = np.array([pos[idx[j]] for j in self.joints])
            self.grip = pos[idx[self.grip_name]] if self.grip_name in idx else None
            if self.t is not None:
                self.max_gap = max(self.max_gap, now - self.t)
            self.t = now
            self.n += 1
            self.t_first = self.t_first or now

    def get(self):
        with self.lock:
            return (None if self.q is None else self.q.copy()), self.grip, self.t

    def rate(self):
        with self.lock:
            return 0.0 if self.n < 2 else (self.n - 1) / max(self.t - self.t_first, 1e-6)


def desired(q_start, pts, t):
    ts = [0.0] + [p[0] for p in pts]
    if t >= ts[-1]:
        return np.asarray(pts[-1][1])
    k = int(np.searchsorted(ts, t, side="right")) - 1
    qa = np.asarray(q_start if k == 0 else pts[k - 1][1])
    qb = np.asarray(pts[k][1])
    return qa + (t - ts[k]) / (ts[k + 1] - ts[k]) * (qb - qa)


def peak_speed(q_start, pts):
    Q = np.vstack([q_start] + [p[1] for p in pts])
    ts = np.array([0.0] + [p[0] for p in pts])
    fd = np.abs(np.diff(Q, axis=0)) / np.diff(ts)[:, None]
    return float(max(fd.max(), np.abs(np.array([p[2] for p in pts])).max()))


class Executor:
    def __init__(self, a, seq):
        self.a, self.seq = a, seq
        self.joints = list(seq.get("joint_names") or [f"right_joint{i}" for i in range(1, 7)])
        self.arm = self.joints[0].split("_")[0]
        self.feed = JointFeed(self.joints, f"{self.arm}_gripper")
        self.stop = threading.Event()
        self.node = self.ex = None
        self.active = None              # active goal handle
        self.sent = []                  # labels of goals sent
        self.log = []                   # per-step records
        self.goals_sent = 0

    # ------------------------------------------------------------------ ROS
    def start_ros(self, domain=None, share=None):
        """Own rclpy context (MoveIt's rclpy may run on another domain in the same process); share = another arm's
        Executor whose node / spinner this one reuses."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        if share is None:
            import rclpy
            from rclpy.callback_groups import ReentrantCallbackGroup
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.signals import SignalHandlerOptions
            kw = {} if domain is None else dict(domain_id=int(domain))
            self.ctx = rclpy.Context()
            rclpy.init(context=self.ctx, signal_handler_options=SignalHandlerOptions.NO, **kw)   # our SIGINT handler
            self.node = rclpy.create_node(f"suchetan_r1_executor_{os.getpid()}", context=self.ctx)
            self.cbg = ReentrantCallbackGroup()
            self.ex = MultiThreadedExecutor(num_threads=6, context=self.ctx)
            self.ex.add_node(self.node)
            self.spin = threading.Thread(target=self.ex.spin, daemon=True)
            self.spin.start()
            self.owner = True
        else:
            self.node, self.cbg, self.ex, self.ctx, self.owner = share.node, share.cbg, share.ex, share.ctx, False
        self.node.create_subscription(JointState, self.a.joint_states, lambda m: self.feed.update(list(m.name), list(m.position)),
                                      qos_profile_sensor_data, callback_group=self.cbg)

    def shutdown(self):
        if self.node is None or not getattr(self, "owner", True):
            return
        import rclpy
        self.ex.shutdown(timeout_sec=2.0)
        self.node.destroy_node()
        rclpy.try_shutdown(context=self.ctx)

    # ------------------------------------------------------------------ state
    def q_fresh(self):
        q, g, t = self.feed.get()
        if q is None:
            raise Fail("no_joint_states", f"no {self.joints} on {self.a.joint_states}")
        if not self.a.replay_joints:
            age = time.monotonic() - t
            if age > self.a.stale:
                raise Fail("joint_states_stale", f"last {self.a.joint_states} message {age:.3f} s ago (> {self.a.stale} s)")
        return q, g

    def check_abort(self):
        if self.stop.is_set():
            raise Fail("operator_stop", "Ctrl-C")
        if self.a.stop_file and os.path.exists(self.a.stop_file):
            raise Fail("operator_stop", f"STOP file {self.a.stop_file}")

    def watch(self, want=None, t0=None, track=None):
        """One check: Ctrl-C/STOP, joint_states staleness and (live) the tracking error vs want(t - t0)."""
        self.check_abort()
        if self.a.execute:
            q, _ = self.q_fresh()
            if want is not None:
                e = np.abs(q - want(time.monotonic() - t0))
                if track is not None:
                    track[0] = max(track[0], float(e.max()))
                if e.max() > self.a.track_tol:
                    j = int(e.argmax())
                    raise Fail("tracking_error", f"{self.joints[j]} {e[j]:.3f} rad from the plan (> {self.a.track_tol})")

    def wait(self, dt, want=None, t0=None, track=None):
        t_end = time.monotonic() + dt
        while True:
            self.watch(want, t0, track)
            if time.monotonic() >= t_end:
                return
            time.sleep(0.005)

    def wait_future(self, fut, timeout, what, watch=None):
        t0 = time.monotonic()
        while not fut.done():
            self.check_abort()
            if self.a.execute:
                self.q_fresh()
                if watch:
                    watch()
            if time.monotonic() - t0 > timeout:
                raise Fail("server_unavailable", f"{what}: no response within {timeout} s")
            time.sleep(0.005)
        return fut.result()

    # ------------------------------------------------------------------ checks
    def check_names(self):
        other = "left" if self.arm == "right" else "right"
        for k in ("joint_states", "traj_action", "gripper_action"):
            v = getattr(self.a, k)
            if not v.startswith(f"/{self.arm}/") or other in v or "leader" in v:
                raise Fail("preflight_failed", f"{k} {v}: must start with /{self.arm}/ and not name {other}/leader")

    def check_plan(self):
        problems, last = [], np.asarray(self.seq["start_q"], float)
        for s in self.seq["steps"]:
            if s["kind"] == "gripper" and not 0.0 <= s["width"] <= 0.1:
                problems.append(f"{s['label']}: width {s['width']}")
            if s["kind"] != "traj":
                continue
            Q = np.array([p[1] for p in s["points"]])
            if np.any(Q < LO + MARGIN - 1e-9) or np.any(Q > HI - MARGIN + 1e-9):
                problems.append(("joint_limit", f"{s['label']}: a point is closer than {MARGIN} rad to a URDF limit"))
            v = peak_speed(s["q_start"], s["points"])
            if v > self.a.vmax + 1e-9:
                problems.append(("speed_cap", f"{s['label']}: peak joint speed {v:.3f} > {self.a.vmax} rad/s"))
            if np.abs(np.asarray(s["q_start"]) - last).max() > 1e-3:      # IK end of one segment vs the next one's IK start
                problems.append(("preflight_failed", f"{s['label']}: does not chain to the previous step"))
            last = Q[-1]
        return problems

    def check_graph(self):
        if self.a.replay_joints:
            print("[graph] replay mode: interface checks skipped")
            return []
        from rclpy.action import get_action_names_and_types
        problems = []
        t0 = time.monotonic()
        while True:
            acts = dict(get_action_names_and_types(self.node))
            ok = all(n in acts for n in (self.a.traj_action, self.a.gripper_action))
            if ok or time.monotonic() - t0 > self.a.discovery_s:
                break
            time.sleep(0.2)
        for name, typ in ((self.a.traj_action, "control_msgs/action/FollowJointTrajectory"),
                          (self.a.gripper_action, "control_msgs/action/GripperCommand")):
            print(f"[graph] action {name}: {acts.get(name, [])}")
            if typ not in acts.get(name, []):
                problems.append(("server_unavailable", f"action {name} ({typ}) not in the graph"))
        others = sorted(n for n, t in acts.items() if n.startswith(f"/{self.arm}/"))
        print(f"[graph] /{self.arm}/ actions: {others}")
        return problems

    def check_start(self, s, q_now):
        tol = s.get("start_tol", self.a.start_tol)
        d = np.abs(q_now - np.asarray(s["q_start"]))
        print(f"    start check: |q - plan start| max {d.max():.4f} rad (tol {tol}) q={fmt(q_now)}")
        if d.max() > tol:
            j = int(d.argmax())
            raise Fail("start_mismatch", f"{s['label']}: {self.joints[j]} is {d[j]:.3f} rad from the planned start (> {tol})")

    # ------------------------------------------------------------------ steps
    def traj(self, s, i):
        q_now, _ = self.q_fresh()
        self.check_start(s, q_now)
        pts = s["points"]
        q0 = np.asarray(s["q_start"])
        v = peak_speed(q0, pts)
        Q = np.array([p[1] for p in pts])
        if v > self.a.vmax + 1e-9:
            raise Fail("speed_cap", f"{s['label']}: peak joint speed {v:.3f} > {self.a.vmax} rad/s")
        if np.any(Q < LO) or np.any(Q > HI):
            raise Fail("joint_limit", f"{s['label']}: a point is outside the URDF limits")
        T = pts[-1][0]
        rec = dict(step=i, label=s["label"], kind="traj", points=len(pts), duration_s=T, peak_speed=round(v, 4))
        self.log.append(rec)
        print(f"\n>>> [{i}] {s['label']}: FollowJointTrajectory {len(pts)} points, {T:.1f} s, peak {v:.3f} rad/s"
              + ("" if self.a.execute else "  [dry-run: not sent]"))
        if not self.a.execute:
            return
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.joints)       # header.stamp 0 = start now
        for t, q, qd in pts:
            p = JointTrajectoryPoint()
            p.positions, p.velocities = [float(x) for x in q], [float(x) for x in qd]
            p.time_from_start = Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))
            goal.trajectory.points.append(p)
        self.check_abort()
        self.q_fresh()
        self.goals_sent += 1
        h = self.wait_future(self.traj_client.send_goal_async(goal), 3.0, "FollowJointTrajectory goal response")
        if not h.accepted:
            raise Fail("goal_rejected", f"{s['label']}: FollowJointTrajectory goal rejected")
        self.active = h
        self.sent.append(s["label"])
        t_send = time.monotonic()
        res = h.get_result_async()
        track = [0.0]
        want = lambda t: desired(q0, pts, t)
        while not res.done():
            self.watch(want, t_send, track)
            time.sleep(0.005)
            if time.monotonic() - t_send > T + self.a.settle + 5.0:
                raise Fail("goal_not_reached", f"{s['label']}: no result {T + self.a.settle + 5:.1f} s after sending")
        r = res.result()
        self.active = None
        st = STATUS.get(r.status, r.status)
        rec.update(status=st, error_code=r.result.error_code, error_string=r.result.error_string, max_track_err=round(track[0], 4))
        if r.status != 4:
            raise Fail("goal_aborted", f"{s['label']}: result {st}, error_code {r.result.error_code} '{r.result.error_string}'")
        qb = np.asarray(pts[-1][1])
        tol = s.get("goal_tol", 0.03)
        t0 = time.monotonic()
        while True:
            q, _ = self.q_fresh()
            err = float(np.abs(q - qb).max())
            if err <= tol:
                break
            if time.monotonic() - t0 > self.a.settle:
                raise Fail("goal_not_reached", f"{s['label']}: |q - goal| {err:.3f} rad > {tol} after {self.a.settle} s")
            self.wait(0.02)
        rec.update(final_err=round(err, 4))
        print(f"    done: {st}, |q - goal| {err:.4f} (tol {tol}), max tracking error {track[0]:.4f} rad")

    def gripper(self, s, i, hold_q):
        w = s["width"]
        rec = dict(step=i, label=s["label"], kind="gripper", width=w)
        self.log.append(rec)
        print(f"\n>>> [{i}] {s['label']}: GripperCommand position {w:.3f} m" + ("" if self.a.execute else "  [dry-run: not sent]"))
        if not self.a.execute:
            self.replay_grip = {0.0: 0.0027 if s.get("expect_contact") else 0.0015}.get(w, w)
            return
        from control_msgs.action import GripperCommand
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = float(w), 0.0    # max_effort ignored by arms_ll
        hold = lambda: self.track_hold(hold_q)
        self.check_abort()
        self.goals_sent += 1
        h = self.wait_future(self.grip_client.send_goal_async(goal), 3.0, "GripperCommand goal response", hold)
        if not h.accepted:
            raise Fail("goal_rejected", f"{s['label']}: GripperCommand goal rejected")
        self.active = h
        self.sent.append(s["label"])
        res = h.get_result_async()
        t0 = time.monotonic()
        while not res.done() and time.monotonic() - t0 < self.a.grip_timeout:
            self.check_abort()
            self.q_fresh()
            hold()
            time.sleep(0.005)
        if not res.done():
            raise Fail("gripper_not_reached", f"{s['label']}: no result within {self.a.grip_timeout} s")
        self.active = None
        r = res.result()
        _, g = self.q_fresh()
        rec.update(status=STATUS.get(r.status, r.status), position=r.result.position, stalled=r.result.stalled,
                   reached=r.result.reached_goal, jaws=g)
        print(f"    result {STATUS.get(r.status, r.status)} position {r.result.position:.4f} stalled {r.result.stalled}; jaws {g}")
        if r.status not in (4,) and not (w == 0.0 and r.status == 6 and r.result.stalled):
            raise Fail("goal_aborted", f"{s['label']}: GripperCommand {STATUS.get(r.status, r.status)}")
        if w > 0.0 and g is not None and abs(g - w) > self.a.grip_tol:
            raise Fail("gripper_not_reached", f"{s['label']}: jaws {g:.4f} m, not {w:.3f} (tol {self.a.grip_tol})")

    def track_hold(self, q_hold):
        q, _ = self.q_fresh()
        e = np.abs(q - q_hold)
        if e.max() > self.a.track_tol:
            raise Fail("tracking_error", f"arm moved {e.max():.3f} rad while the gripper ran (> {self.a.track_tol})")

    def check_grip(self, s, i):
        if self.a.execute:
            _, g = self.q_fresh()
        else:
            g = getattr(self, "replay_grip", None)
        ok = g is not None and s["lo"] <= g <= s["hi"]
        self.log.append(dict(step=i, label=s["label"], kind="check_grip", jaws=g, lo=s["lo"], hi=s["hi"], ok=ok))
        print(f"\n[check] [{i}] {s['label']}: jaws {g} m, required {s['lo']:.4f}..{s['hi']:.4f}"
              + ("" if self.a.execute else " (dry-run: simulated)"))
        if not ok:
            raise Fail(s.get("reason", "empty_grasp"), f"{s['label']}: jaws {g} m not in {s['lo']}..{s['hi']}")

    # ------------------------------------------------------------------ main
    def cancel_and_hold(self):
        if not self.a.execute:
            return "dry-run: nothing was sent, nothing to cancel"
        if self.active is None:
            return "no active goal: the controllers hold; nothing sent"
        fut = self.active.cancel_goal_async()
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        r = fut.result() if fut.done() else None
        self.active = None
        return ("cancel sent: " + ("no response within 2 s" if r is None else
                                    f"return_code {r.return_code}, goals_canceling {len(r.goals_canceling)}") + "; holding")

    def run(self):
        self.check_names()
        if self.a.replay_joints:
            d = json.load(open(self.a.replay_joints))
            q, g = d["q"], d.get("grip", 0.07)
            self.feed.update(self.joints + ["right_gripper"], list(q) + [g])
            print(f"[replay] joints {fmt(q)} grip {g}")
        else:
            self.start_ros()
            t0 = time.monotonic()
            while self.feed.n < 20 and time.monotonic() - t0 < self.a.discovery_s:
                self.check_abort()
                time.sleep(0.05)
        print(f"\nbowl -> tub executor ({'EXECUTE' if self.a.execute else 'DRY-RUN: nothing is sent'}), "
              f"{len(self.seq['steps'])} steps, {self.a.traj_action} + {self.a.gripper_action}")
        problems = self.check_plan()
        q, g = self.q_fresh()
        if not self.a.replay_joints:
            r = self.feed.rate()
            print(f"[feed] {self.a.joint_states}: {r:.0f} Hz, largest gap so far {self.feed.max_gap * 1000:.0f} ms")
            if r < 20:
                problems.append(("no_joint_states", f"joint feedback {r:.1f} Hz < 20 Hz"))
        problems += self.check_graph()
        for p in problems:
            print(f"[check] PROBLEM: {p}")
        if problems:
            raise Fail(problems[0][0] if isinstance(problems[0], tuple) else "preflight_failed",
                       "; ".join(p[1] if isinstance(p, tuple) else p for p in problems))
        if self.a.execute:
            from control_msgs.action import FollowJointTrajectory, GripperCommand
            from rclpy.action import ActionClient
            self.traj_client = ActionClient(self.node, FollowJointTrajectory, self.a.traj_action, callback_group=self.cbg)
            self.grip_client = ActionClient(self.node, GripperCommand, self.a.gripper_action, callback_group=self.cbg)
            for c, n in ((self.traj_client, self.a.traj_action), (self.grip_client, self.a.gripper_action)):
                if not c.wait_for_server(timeout_sec=3.0):
                    raise Fail("server_unavailable", f"{n} server not available")
        here = np.asarray(self.seq["start_q"], float)
        for i, s in enumerate(self.seq["steps"]):
            self.check_abort()
            if s["kind"] == "traj":
                if not self.a.execute and i > 0:      # dry-run: nothing moved; check later steps against the plan
                    self.dry_traj(s, i)
                else:
                    self.traj(s, i)
                here = np.asarray(s["points"][-1][1])
            elif s["kind"] == "gripper":
                self.gripper(s, i, here)
            elif s["kind"] == "check_grip":
                self.check_grip(s, i)

    def dry_traj(self, s, i):
        """Dry-run of a later step: the arm has not moved, so check the step against the plan (chain, cap, limits)."""
        pts = s["points"]
        v = peak_speed(s["q_start"], pts)
        if v > self.a.vmax + 1e-9:
            raise Fail("speed_cap", f"{s['label']}: peak joint speed {v:.3f} > {self.a.vmax} rad/s")
        self.log.append(dict(step=i, label=s["label"], kind="traj", points=len(pts), duration_s=pts[-1][0], peak_speed=round(v, 4)))
        print(f"\n>>> [{i}] {s['label']}: FollowJointTrajectory {len(pts)} points, {pts[-1][0]:.1f} s, peak {v:.3f} rad/s"
              "  [dry-run: not sent]")


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence")
    ap.add_argument("--execute", action="store_true", help="really send goals (default: dry-run)")
    ap.add_argument("--result", help="write the outcome JSON here")
    ap.add_argument("--joint-states", default="/right/joint_states")
    ap.add_argument("--traj-action", default="/right/arm_controller/follow_joint_trajectory")
    ap.add_argument("--gripper-action", default="/right/arm_controller/gripper_cmd")
    ap.add_argument("--replay-joints", help="dry-run only: {\"q\": [6], \"grip\": m} instead of the live joint states")
    ap.add_argument("--vmax", type=float, default=0.30)
    ap.add_argument("--start-tol", type=float, default=0.05)
    ap.add_argument("--track-tol", type=float, default=0.15)
    ap.add_argument("--stale", type=float, default=0.3, help="joint_states older than this = abort (Wi-Fi stalls reach 0.16 s)")
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--grip-tol", type=float, default=0.006)
    ap.add_argument("--grip-timeout", type=float, default=8.0)
    ap.add_argument("--discovery-s", type=float, default=8.0)
    ap.add_argument("--stop-file", default="")
    return ap


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    if a.execute and a.replay_joints:
        ap.error("--replay-joints is dry-run only")
    if a.vmax > 0.30 or a.track_tol > 0.15 or a.start_tol > 0.06 or a.stale > 0.5:
        ap.error("caps / tolerances may only be tightened (vmax <= 0.30, track-tol <= 0.15, start-tol <= 0.06, stale <= 0.5)")
    seq = json.load(open(a.sequence))
    if seq.get("problems"):
        print("REFUSING: the sequence has problems:", seq["problems"])
        return 2
    ex = Executor(a, seq)
    signal.signal(signal.SIGINT, lambda *_: ex.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: ex.stop.set())
    out = dict(mode="execute" if a.execute else "dry-run", sequence=os.path.abspath(a.sequence), started=time.time())
    rc = 0
    try:
        ex.run()
        out.update(status="success", reason=None, detail="every step done" + ("" if a.execute else " (dry-run: nothing sent)"))
    except Fail as e:
        out.update(status="failed", reason=e.reason, detail=e.detail, hold=ex.cancel_and_hold())
        rc = 2
    except Exception as e:      # noqa: BLE001
        traceback.print_exc()
        out.update(status="failed", reason="unexpected_error", detail=repr(e), hold=ex.cancel_and_hold())
        rc = 2
    q, g, _ = ex.feed.get()
    out.update(goals_sent=ex.goals_sent, sent=ex.sent, steps=ex.log, final_q=None if q is None else q.tolist(), final_grip=g,
               feed=dict(messages=ex.feed.n, max_gap_ms=round(ex.feed.max_gap * 1000, 1)), ended=time.time())
    print(f"\nRESULT: {out['status'].upper()}" + (f" [{out['reason']}] {out['detail']}" if out["reason"] else "")
          + (f"\n  {out['hold']}" if out.get("hold") else "") + f"\n  goals sent: {ex.goals_sent} {ex.sent}")
    if a.result:
        with open(a.result, "w") as f:
            json.dump(out, f, indent=1)
    ex.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
