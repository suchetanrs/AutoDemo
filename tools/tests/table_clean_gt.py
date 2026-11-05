#!/usr/bin/env python3
"""Task 4: scripted ground-truth table cleaning on the PiperX rig sim.

Runs in the gz image next to `gz sim simulation/worlds/piperx_table_clean.sdf` (simulation/sim_test.py
unpauses the world and records the MP4). This is the ONLY pipeline allowed to read sim
ground truth: object poses come from /world/<w>/dynamic_pose/info (SceneBroadcaster).

Per object (plate, then bowl), with the right arm (the only arm that reaches the bin):
  1. grasp from the object pose + its known model (perception/object_models/<name>/model.json):
     plate: vertical pinch of the long divider ridge beside the T-junction (fallback: a
     rim, hand parallel to the 13-deg wall); bowl: the rim point facing the robot,
     fingers straddling the wall 4 cm below the lip, hand parallel to the 25-deg wall;
  2. a drop pose over the bin: TCP poses (x, y, z, pitch) where the carried object,
     predicted rigidly from the grasp, lies over the bin opening above the rim;
  3. scripted motion, no planner: numeric IK (planning/piperx_ik.py) on waypoints, joint
     moves (trapezoid) and straight TCP lines (approach, lift, transit), each sent as ONE
     /piperx/joint_traj; every path is checked against the bin, the floor and the other
     object (simple point-vs-box tests);
  4. close the gripper (force-limited contact grasp, no attaching), lift, carry, open.
Then home, settle, and the checks: each object inside the bin footprint and below the rim,
settled; nothing fell off the table; bin not moved; arm back home. Status lines on
/table_clean/status ("DONE SUCCESS|FAILED ..."), checks -> --result (sim_test.py merges).

  table_clean_gt.py --out DIR [--world piperx_table_clean] [--frame scene.png]
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np
from gz.msgs.double_pb2 import Double
from gz.msgs.image_pb2 import Image
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.transport import Node

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from planning import piperx_kin as pk  # noqa: E402
from planning.piperx_ik import joint_path, rot_err  # noqa: E402
from execution.pick_planner import ARM, JOINT_VMAX, LIGHTBOX, OPEN_W, ORDER, Planner, q2R  # noqa: E402


class Sim:
    def __init__(self, world):
        self.world = world
        self.node = Node()
        self.lock = threading.Lock()
        self.state, self.poses, self.image = None, {}, None
        self.node.subscribe(StringMsg, "/piperx/state", self.on_state)
        self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self.on_poses)
        self.pub_traj = self.node.advertise("/piperx/joint_traj", StringMsg)
        self.pub_grip = self.node.advertise(f"/piperx/{ARM}/gripper_cmd", Double)
        self.pub_status = self.node.advertise("/table_clean/status", StringMsg)
        self.traj_id = 100

    def on_state(self, m):
        st = json.loads(m.data)
        with self.lock:
            self.state = st

    def on_poses(self, m):
        out = {}
        for p in m.pose:
            if p.name in ("plate", "bowl", "bin"):
                T = np.eye(4)
                T[:3, :3] = q2R(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
                T[:3, 3] = (p.position.x, p.position.y, p.position.z)
                out[p.name] = T
        with self.lock:
            self.poses.update(out)

    def say(self, text):
        print(f"[table_clean] {text}", flush=True)
        m = StringMsg()
        m.data = text
        self.pub_status.publish(m)

    def st(self):
        with self.lock:
            return self.state

    def t(self):
        s = self.st()
        return s["t"] if s else -1.0

    def pose(self, name):
        with self.lock:
            return self.poses[name].copy()

    def q(self):
        return np.array(self.st()["arms"][ARM]["q"])

    def wait_sim(self, dt, wall_timeout=600):
        t_end, end = self.t() + dt, time.time() + wall_timeout
        while self.t() < t_end:
            if time.time() > end:
                raise TimeoutError("sim time stuck")
            time.sleep(0.01)

    def grip(self, w, dt=1.0):
        m = Double()
        m.data = float(w)
        self.pub_grip.publish(m)
        self.wait_sim(dt)
        return self.st()["arms"][ARM]["grip"]

    def run(self, ts, qs, settle_tol=0.01, settle_timeout=3.0):
        self.traj_id += 1
        tid = self.traj_id
        m = StringMsg()
        m.data = json.dumps({"id": tid, "arms": {ARM: {"t": [float(t) for t in ts],
                                                        "q": [[float(v) for v in q] for q in qs]}}})
        self.pub_traj.publish(m)
        end = time.time() + 60 + 20 * ts[-1]
        while True:
            s = self.st()
            if s["traj"]["id"] == tid and s["traj"]["done"]:
                break
            if time.time() > end:
                raise TimeoutError(f"trajectory {tid} did not finish")
            time.sleep(0.01)
        t0 = self.t()
        while self.t() - t0 < settle_timeout:
            if np.max(np.abs(self.q() - qs[-1])) < settle_tol:
                break
            time.sleep(0.01)
        return float(np.max(np.abs(self.q() - qs[-1])))




def save_frame(sim, path):
    """One scene-camera RGB frame (subscribing makes gz render that camera; unsubscribed after)."""
    from rig_test import write_png
    box = {}
    topic = "/cam_hal/cam_335lg/color/image"
    sim.node.subscribe(Image, topic, lambda m: box.setdefault("m", m))
    end = time.time() + 120
    while "m" not in box and time.time() < end:
        time.sleep(0.05)
    sim.node.unsubscribe(topic)
    if "m" not in box:
        return False
    m = box["m"]
    a = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step // 3 if m.step else m.width, 3)[:, :m.width]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_png(path, a)
    return True


def check(name, ok, value, limit):
    return {"name": name, "pass": bool(ok), "value": value, "limit": limit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default="piperx_table_clean")
    ap.add_argument("--frame", default="", help="save one initial scene-camera RGB frame here")
    ap.add_argument("--result", default="")
    a = ap.parse_args()
    result = a.result or os.path.join(a.out, "result.json")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(result):
        os.remove(result)

    sim = Sim(a.world)
    end = time.time() + 300
    while (sim.st() is None or len(sim.poses) < 3) and time.time() < end:
        time.sleep(0.05)              # the world starts paused; sim_test.py unpauses it
    if sim.st() is None:
        sim.say("DONE FAILED: no /piperx/state")
        return 2
    sim.wait_sim(1.0)                 # objects settle
    plan = Planner(sim.say)
    T0 = {n: sim.pose(n) for n in ("plate", "bowl", "bin")}
    sim.say("start: " + ", ".join(f"{n} {np.round(T[:3, 3], 3).tolist()}" for n, T in T0.items()))
    checks, events = [], []
    if a.frame:
        ok = save_frame(sim, a.frame)
        sim.say(f"initial scene frame {'saved to ' + a.frame if ok else 'FAILED'}")

    t_start = sim.t()
    for name in ORDER:
        try:
            p = plan.plan_object(name, sim.pose(name), sim.pose("bin"),
                                 {n: sim.pose(n) for n in ORDER if n != name}, sim.q())
        except RuntimeError as e:
            sim.say(str(e))
            checks.append(check(f"{name}: grasp + drop planned", False, str(e)[:300], "feasible"))
            continue
        checks.append(check(f"{name}: grasp + drop planned", True, p["label"], "feasible"))
        z0 = sim.pose(name)[2, 3]
        sim.grip(OPEN_W[name], 0.3)
        err = sim.run(*p["to_pre"])
        err = max(err, sim.run(*p["approach"]))
        w = sim.grip(0.0, 1.0)
        sim.say(f"{name}: closed on the rim, jaw opening {w * 1000:.1f} mm, approach err {err:.4f} rad")
        sim.run(*p["lift"])
        T_now = sim.pose(name)
        lifted = T_now[2, 3] - z0
        R_pred = (plan.kin.fk(sim.q()) @ p["T_to"])[:3, :3]
        droop = math.degrees(np.linalg.norm(rot_err(T_now[:3, :3], R_pred)))
        sim.say(f"{name}: lifted by {lifted * 100:.1f} cm, jaw {sim.st()['arms'][ARM]['grip'] * 1000:.1f} mm, "
                f"turned {droop:.1f} deg in the hand")
        sim.run(*p["transit"])
        T_held = sim.pose(name)
        T_pred = plan.kin.fk(sim.q()) @ p["T_to"]
        slip = float(np.linalg.norm(T_held[:3, 3] - T_pred[:3, 3]))
        sim.say(f"{name}: over the bin, object {np.round(T_held[:3, 3], 3).tolist()}, "
                f"{slip * 100:.1f} cm off the rigid-grasp prediction")
        checks.append(check(f"{name}: lifted >= 3 cm while grasped", lifted >= 0.03,
                            round(lifted, 3), 0.03))
        sim.grip(0.07, 1.5)
        q_d = sim.q()
        ts, qs = joint_path(q_d, p["q_up"], vmax=0.5)
        sim.run(ts, qs)
        # home before the next object (as the task 7 loop): since task M the retreat pose sits right above the
        # higher tub rim and every scripted move from there to the next pre-grasp swept the arm through the tub
        ts, qs = joint_path(sim.q(), pk.HOME, vmax=JOINT_VMAX)
        sim.run(ts, qs)
        events.append(dict(object=name, grasp=p["label"], grasp_tcp=p["T_g"][:3, 3].round(4).tolist(),
                           drop_tcp=p["T_d"][:3, 3].round(4).tolist(), lifted=round(lifted, 4),
                           droop_after_lift_deg=round(droop, 2), slip_at_drop=round(slip, 4), grip_w=round(w, 4)))
    # home
    ts, qs = joint_path(sim.q(), pk.HOME, vmax=JOINT_VMAX)
    home_err = sim.run(ts, qs, settle_timeout=4.0)
    sim.grip(0.0, 0.5)
    # settle: object poses over 1.5 s
    hist = []
    for _ in range(4):
        hist.append({n: sim.pose(n) for n in ("plate", "bowl", "bin")})
        sim.wait_sim(0.5)
    T_end = hist[-1]
    T_bin = T_end["bin"]
    bm = plan.bin_meta
    rim_z = T_bin[2, 3] + bm["rim_height"]
    final = {}
    for name in ORDER:
        T = T_end[name]
        P = plan.models[name].world_pts(T)
        Pl = (P - T_bin[:3, 3]) @ T_bin[:3, :3]
        inside = bool((np.abs(Pl[:, 0]) <= bm["size"][0] / 2).all() and (np.abs(Pl[:, 1]) <= bm["size"][1] / 2).all())
        com = T @ np.array(list(plan.models[name].meta["com"]) + [1.0])
        moved = max(float(np.linalg.norm(h[name][:3, 3] - T[:3, 3])) for h in hist)
        final[name] = dict(pos=T[:3, 3].round(4).tolist(), com_z=round(float(com[2]), 4),
                           top_z=round(float(P[:, 2].max()), 4), settle_motion=round(moved, 5))
        checks.append(check(f"{name}: inside the bin footprint (all hull points)", inside,
                            f"x {Pl[:, 0].min():+.3f}..{Pl[:, 0].max():+.3f}, y {Pl[:, 1].min():+.3f}..{Pl[:, 1].max():+.3f} (bin frame)",
                            f"|x| <= {bm['size'][0] / 2:.3f}, |y| <= {bm['size'][1] / 2:.3f}"))
        checks.append(check(f"{name}: below the rim (centre of mass)", com[2] < rim_z,
                            round(float(com[2]), 3), f"< {rim_z:.3f}"))
        checks.append(check(f"{name}: settled (motion over the last 1.5 s)", moved < 0.003,
                            round(moved, 5), "< 0.003 m"))
    off = []
    for n, T in T_end.items():
        x, y, z = T[:3, 3]
        if not (LIGHTBOX["x"][0] <= x <= LIGHTBOX["x"][1] and LIGHTBOX["y"][0] <= y <= LIGHTBOX["y"][1]) or z < -0.01:
            off.append(n)
    checks.append(check("nothing fell off the table (all objects on the lightbox floor area)", not off, off, []))
    bin_shift = float(np.linalg.norm(T_end["bin"][:2, 3] - T0["bin"][:2, 3]))
    bin_tilt = math.degrees(math.acos(min(1.0, T_end["bin"][2, 2])))
    checks.append(check("bin not pushed (< 2 cm) or tipped (< 5 deg)", bin_shift < 0.02 and bin_tilt < 5,
                        f"{bin_shift * 100:.2f} cm, {bin_tilt:.2f} deg", "2 cm, 5 deg"))
    checks.append(check("arm back home", home_err < 0.05, round(home_err, 4), 0.05))
    ok = all(c["pass"] for c in checks)
    with open(result, "w") as f:
        json.dump(dict(checks=checks, events=events, final=final, sim_time_s=round(sim.t() - t_start, 1),
                       initial={n: T[:3, 3].round(4).tolist() for n, T in T0.items()}), f, indent=1)
    sim.say(f"DONE {'SUCCESS' if ok else 'FAILED'}: " + "; ".join(
        f"{n} at {v['pos']} top {v['top_z']}" for n, v in final.items()) + f" (rim {rim_z:.3f})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
