"""Skill base: the shared context (PlannerClient, joint states, perception facts, status topic) and the Skill class.

A skill is one granular robot step (one file per skill in this folder), arm-agnostic: single-arm skills take `arm`,
dual-arm skills take none. Calling a skill runs it; success returns its result, failure raises Fail (the message is
the outcome). Every motion / grasp choice is logged into the caller's record `rec` (moves, choices, jaws, fit).
Skills talk ROS 2 only: planning/client.py PlannerClient + the perception node; no MoveIt here.
"""
import json
import os
import time

import numpy as np

STATUS = "/table_clean/status"      # progress lines; the scorers wait for "[loop] LOOP_END"
WRIST_CAM = {"left": "cam_305g_link", "right": "cam_305g_b_link"}   # planning/robot_description/cameras.yaml


class Fail(Exception):
    pass


def other(arm):
    return "right" if arm == "left" else "left"


def wait(fut, timeout):
    end = time.time() + timeout
    while not fut.done():
        if time.time() > end:
            raise Fail(f"no answer within {timeout:.0f} s")
        time.sleep(0.01)
    return fut.result()


def shift(T, d):
    T = np.array(T, float)
    T[:3, 3] += d
    return T


def up(T, dz):
    return shift(T, [0, 0, dz])


def new_record(**kw):
    return dict(kw, moves=[], choices=[], jaws={}, fit={})


class Context:
    """One per task process: the planning client, both arms' jaw openings and the robot clock (joint states), the
    latest perception scene facts and the status publisher (lines prefixed "[<tag>] ")."""

    def __init__(self, out, tag):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from planning.client import PlannerClient
        self.out, self.tag = out, tag
        os.makedirs(out, exist_ok=True)
        self.pc = PlannerClient(wait=180)
        n = self.pc.node
        self.t, self.jaw, self.facts = 0.0, {}, None
        self.status = n.create_publisher(String, STATUS, 10)
        for a in ("left", "right"):
            n.create_subscription(JointState, f"/{a}/joint_states", lambda m, a=a: self._on_js(a, m), qos_profile_sensor_data)
        n.create_subscription(String, "/perception/scene", lambda m: setattr(self, "facts", json.loads(m.data)), QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _on_js(self, arm, m):
        self.t = max(self.t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        if f"{arm}_gripper" in m.name:
            self.jaw[arm] = float(m.position[list(m.name).index(f"{arm}_gripper")])

    def say(self, text):
        from std_msgs.msg import String
        print(f"[{self.tag}] {text}", flush=True)
        self.status.publish(String(data=f"[{self.tag}] {text}"[:8000]))

    def end(self, payload):
        """Releases the scorer: "[loop] LOOP_END {payload}" (3 times)."""
        from std_msgs.msg import String
        for _ in range(3):
            self.status.publish(String(data="[loop] LOOP_END " + json.dumps(payload)))
            time.sleep(0.5)

    def sleep(self, dt):
        """dt of robot time (joint state stamps: sim time in the sim)."""
        t_end, w_end = self.t + dt, time.time() + 10 * dt + 5
        while self.t < t_end and time.time() < w_end:
            time.sleep(0.01)

    def wait_start(self):
        """Until the world runs (sim time) and the objects settled."""
        t0 = time.time()
        while self.t < 2.0 and time.time() - t0 < 300:
            time.sleep(0.05)

    def dump(self, summary, name):
        with open(os.path.join(self.out, name), "w") as f:
            json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


class Skill:
    """Base of every skill: self.ctx / self.pc and the logging helpers. Subclasses implement __call__."""

    def __init__(self, ctx):
        self.ctx, self.pc = ctx, ctx.pc

    def move(self, rec, name, r):
        rec["moves"].append(dict(move=name, ok=r["ok"], plan_s=round(r.get("plan_time", 0.0), 2),
                                 duration_s=round(r.get("duration", 0.0), 2),
                                 collisions=r.get("executed_collisions"), message=r["message"][:200]))
        if not r["ok"]:
            raise Fail(f"no motion plan: {name}: {r['message'][:200]}")
        return r

    def choose(self, rec, name, arm, oid, poses, **kw):
        t0 = time.time()
        g = self.pc.choose_grasp(arm, oid, poses, **kw)
        rec["choices"].append(dict(choice=name, ok=g["ok"], index=g["index"], tried=g["tried"], of=len(poses),
                                   s=round(time.time() - t0, 2), message=g["message"][:200]))
        return g

    def grip(self, rec, arm, width, effort=0.0, speed=0.0, key=None):
        r = self.pc.gripper(arm, width, effort, speed)
        if not r["ok"]:
            raise Fail(f"{arm} gripper: {r['message']}")
        if key:
            rec["jaws"][key] = round(r["width"], 4)
        return r["width"]

    def holding(self, rec, arm, key, min_width, lost="dropped"):
        """Jaw opening above min_width = something between the fingers, else Fail."""
        w = self.ctx.jaw.get(arm, 0.0)
        rec["jaws"][key] = round(w, 4)
        if w < min_width:
            raise Fail(f"{lost} ({key}: {arm} jaws {w * 1000:.1f} mm)")

    def retreat(self, arm, touch, targets):
        """First straight retreat that plans (the hand may touch what it just let go of), else a free move home."""
        for T_r in targets:
            r = self.pc.move_ee(arm, T_r, linear=True, speed="retreat", touch=touch)
            if r["ok"]:
                return r
        return self.pc.move_joints(arm, "home", touch=touch)
