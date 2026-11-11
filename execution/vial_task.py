#!/usr/bin/env python3
"""Vial task (D / V2 / RR / S2): every tube from the rack into a free dish, LYING FLAT. The LEFT arm picks a tube by
the cap, hands it to the RIGHT arm (body grasp at the CoM, perpendicular to the axis), which lays it on a dish.

ROS 2 only: perception node (/perception/perceive/vials -> /perception/scene facts) and planning node
(planning/client.py PlannerClient). No MoveIt here; works the same against the sim or the rig.

  perceive -> load_scene -> per tube (nearest the left arm first):
    pick      left: choose_grasp over the vial's generated cap grasps (CAP_RULE) -> pre-grasp, straight approach,
              close (2 N), attach, straight lift out of the rack (narrower openings when a neighbour's cap stops
              the approach)
    handover  left: a reachable handover pose (centre x heading turn x tilt about k = axis x left jaw, smallest left
              rotation first; k stays horizontal so the tube cannot swing in the cap pinch);
              right: choose_grasp over the body grasps at the CoM (BODY_RULE) on the tube there, checked with the left
              arm at that pose -> both arms to the rendezvous in one trajectory, settle, right straight approach,
              close, tube moved to the right hand, left opens, retreats, home
    place     right: choose_grasp over lying places on the free dishes (tube centre over the dish centre, axis
              horizontal along a diagonal, hand rolled about the axis) -> carry to 8 cm before it, straight down,
              open, retreat, home
  -> perceive again: verify (tubes lying in the dishes used) and one more round (scene reloaded, the tubes laid down
     kept as boxes) for tubes still in the rack that the first call missed -> "[loop] LOOP_END {...}" on the status topic.

  python3 -m execution.vial_task --out DIR [--max-tubes N] [--plan-only]      (MoveIt image: rclpy + planning_interfaces)
"""
import argparse
import json
import math
import os
import time

import numpy as np

from assets import ASSETS
from planning.client import PlannerClient
from planning.grasps.candidates import PAD_Z, candidates
from planning.piperx_kin import GEOMETRY, axis_angle, rot_err_deg
from planning.poses import back, matrix

# grasp rules on the vial's generated grasps (planning/grasps/candidates.py; tube frame: bottom centre, z to the cap).
# LEFT, from the rack: the cap (centre 111 mm up +- 6), approach 30-60 deg down toward the left base, jaws across the
# axis. RIGHT, on the held tube: the body at the CoM (a pinch is a hinge about the jaw axis: off the CoM the empty tube
# swings), approach and jaws perpendicular to the axis, not from below
CAP_RULE = dict(z=(0.105, 0.117), jaw_deg=70, elev_deg=(30, 60), heading_max=60, reach_elev=45, twins=True)
BODY_RULE = dict(com=0.010, axis_deg=(70, 110), jaw_deg=70, elev_deg=(-17, 90), reach_elev=30, max=12, twins=True)
GRIP_EFFORT = 2.0       # N per finger: the sim's 10 N sank the fingers ~7 mm into the 12.5 g tube and it slipped out
CLOSE_SPEED = 0.02      # m/s: slow closes (a step close pushes light objects)
OPEN_CAP = 0.010        # left approach opening: cap grasp width + 5 mm a side (clears the neighbour caps)
OPEN_CAPS = (OPEN_CAP, 0.006, 0.003)    # narrower openings when that approach has no plan (a neighbour cap)
RELEASE_CAP = 0.005     # left lets go of the cap at the handover: grasp width + 2.5 mm a side
OPEN_W = 0.055          # right approach / release opening (body 29 mm)
HOLD_MIN = {"left": 0.02, "right": 0.015}   # jaw opening [m] above which the tube is between the fingers
SETTLE_S = 2.0          # robot time after the left reaches the handover pose (the tube stops swinging)
PRE, LIFT, PLACE_PRE = 0.06, 0.11, 0.08     # pre-grasp / retreat, lift out of the 75 mm hole, pre-place [m]
HANDOVER_CENTRES = [(x, y, z) for z in (0.14, 0.17, 0.21) for x in (0.35, 0.40, 0.45) for y in (-0.06, 0.0, 0.06)]
HANDOVER_TURNS = (-60, -40, -20, 0, 20)     # left heading offsets [deg] (toward -y leaves room for the right hand)
HANDOVER_TILTS = (-60, -75, -45, -90, -30, 30, 45, 60, 75, 90, 0)   # tube tilt about k [deg]
HANDOVER_S = 60.0       # handover search budget (left pose x right body grasp checks, nothing moves)
PLACE_CLEAR = (0.015, 0.020)    # lowest point of the lying tube over the dish floor (fingertips reach 2.6 mm past it)
PLACE_PSI = (45, 135, -45, -135, 30, 60, 120, 150, -30, -60, -120, -150)   # tube axis in the dish frame [deg]
PLACE_ROLL, PLACE_TILT_MAX = 15, 65     # hand roll step about the tube axis; approach at most 65 deg from straight down
VIAL = json.loads((ASSETS / "vial" / "model.json").read_text())
DISH_FLOOR = json.loads((ASSETS / "dish" / "model.json").read_text())["floor"]
BASE = {a: np.array(GEOMETRY["arm_base"][a][:2]) for a in ("left", "right")}
# rig links the left hand may touch when it leaves the tube in the right hand: right fingers ~3 cm away on the tube and
# the right wrist camera just above them (the padded check fails the first cm of any retreat; executed path is checked
# unpadded and reported: collisions in vial_summary.json)
RIGHT_HAND = ["right_gripper_link1", "right_gripper_link2", "right_gripper_base", "cam_305g_b_link"]
ROUNDS = 2              # perceive -> tubes, again for tubes a perception call missed (each call also verifies)
STATUS = "/table_clean/status"      # progress lines; the scorer waits for "[loop] LOOP_END"


class Fail(Exception):
    pass


def wait(fut, timeout):
    end = time.time() + timeout
    while not fut.done():
        if time.time() > end:
            raise Fail(f"no answer within {timeout:.0f} s")
        time.sleep(0.01)
    return fut.result()


def rot(k, deg):
    return axis_angle(k, math.radians(deg))[:3, :3]


def pad_fit(T_tcp, T_v):
    """Where the pad centre sits on the tube: distance from the axis [mm] and height along it [mm]."""
    p = T_tcp[:3, 3] + PAD_Z * T_tcp[:3, 2] - T_v[:3, 3]
    a = T_v[:3, 2]
    return dict(axis_mm=round(float(np.linalg.norm(p - (p @ a) * a)) * 1000, 1), height_mm=round(float(p @ a) * 1000, 1))


def handover_poses(T_v, T_v_tcp):
    """Left TCP poses holding the tube (TCP in the tube frame T_v_tcp) with its centre at each HANDOVER_CENTRE: upright,
    turned so the left approach heads base -> centre + turn, tilted about k = axis x left jaw through the centre;
    ordered by the left hand's rotation from now (30-deg bands: a big turn swings the tube in the pinch)."""
    T_now = T_v @ T_v_tcp
    h_now = math.atan2(T_now[1, 2], T_now[0, 2])
    out = []
    for c in HANDOVER_CENTRES:
        c = np.array(c)
        h0 = math.atan2(c[1] - BASE["left"][1], c[0] - BASE["left"][0])
        for turn in HANDOVER_TURNS:
            T_up = np.eye(4)
            T_up[:3, :3] = rot([0, 0, 1], math.degrees(h0 - h_now) + turn) @ T_v[:3, :3]
            T_up[:3, 3] = c - T_up[:3, 2] * VIAL["length"] / 2
            k = np.cross(T_up[:3, 2], (T_up @ T_v_tcp)[:3, 0])
            for tilt in HANDOVER_TILTS:
                R = rot(k, tilt)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R @ T_up[:3, :3], c + R @ (T_up[:3, 3] - c)
                T_tcp = T @ T_v_tcp
                out.append((int(rot_err_deg(T_now[:3, :3], T_tcp[:3, :3]) // 30), len(out), T_tcp))
    return [o[2] for o in sorted(out, key=lambda o: o[:2])]


def lying_places(T_dish, T_tcp_v, clear):
    """Right TCP poses laying the held tube (tube in the TCP frame T_tcp_v) on the dish: centre over the dish centre,
    axis horizontal along PLACE_PSI, lowest point `clear` over the floor, hand rolled about the axis (approach within
    PLACE_TILT_MAX of straight down); ordered by approach tilt in 20-deg bands, then PLACE_PSI."""
    u = T_tcp_v[:3, 2]                                      # tube axis in the TCP frame
    ctr = (T_dish @ np.array([0, 0, DISH_FLOOR + VIAL["cap_radius"] + clear, 1.0]))[:3]
    yaw = math.atan2(T_dish[1, 0], T_dish[0, 0])
    out = []
    for i, psi in enumerate(PLACE_PSI):
        w = np.array([math.cos(yaw + math.radians(psi)), math.sin(yaw + math.radians(psi)), 0.0])
        v = np.cross(u, w)                                  # smallest rotation taking u to w (u is never -w here: the
        R0 = rot(v, math.degrees(math.atan2(np.linalg.norm(v), u @ w))) if np.linalg.norm(v) > 1e-9 else np.eye(3)
        for roll in range(0, 360, PLACE_ROLL):             # body grasp is perpendicular to the axis)
            R = rot(w, roll) @ R0
            tilt = math.degrees(math.acos(float(np.clip(-R[2, 2], -1, 1))))
            if tilt <= PLACE_TILT_MAX:
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = ctr - R @ (T_tcp_v[:3, 3] + T_tcp_v[:3, :3] @ [0, 0, VIAL["length"] / 2])
                out.append((int(tilt // 20), i, tilt, T))
    return [o[3] for o in sorted(out, key=lambda o: o[:3])]


class VialTask:
    def __init__(self, out):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.pc = PlannerClient(wait=180)
        n = self.pc.node
        self.t, self.jaw, self.facts, self.support = 0.0, {}, None, []
        self.status = n.create_publisher(String, STATUS, 10)
        for a in ("left", "right"):
            n.create_subscription(JointState, f"/{a}/joint_states", lambda m, a=a: self._on_js(a, m), qos_profile_sensor_data)
        n.create_subscription(String, "/perception/scene", lambda m: setattr(self, "facts", json.loads(m.data)), QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    # ------------------------------------------------------------ ROS helpers
    def _on_js(self, arm, m):
        self.t = max(self.t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        if f"{arm}_gripper" in m.name:
            self.jaw[arm] = float(m.position[list(m.name).index(f"{arm}_gripper")])

    def say(self, text):
        from std_msgs.msg import String
        print(f"[vials] {text}", flush=True)
        self.status.publish(String(data=f"[vials] {text}"[:8000]))

    def sleep(self, dt):
        """dt of robot time (joint state stamps: sim time in the sim)."""
        t_end, w_end = self.t + dt, time.time() + 10 * dt + 5
        while self.t < t_end and time.time() < w_end:
            time.sleep(0.01)

    def perceive(self, tag):
        """/perception/perceive/vials (images etc. into OUT/tag) -> the scene facts of this call."""
        from rclpy.parameter import Parameter
        from rclpy.parameter_client import AsyncParameterClient
        from std_srvs.srv import Trigger
        n, t0 = self.pc.node, time.time()
        params = AsyncParameterClient(n, "perception")
        if params.wait_for_services(10.0):
            fut = params.set_parameters([Parameter("out_dir", value=os.path.join(self.out, tag))])
            wait(fut, 10.0)
        cli = n.create_client(Trigger, "/perception/perceive/vials")
        if not cli.wait_for_service(timeout_sec=60):
            raise Fail("perception: no /perception/perceive/vials")
        r = wait(cli.call_async(Trigger.Request()), 900.0)
        n.destroy_client(cli)
        if not r.success:
            raise Fail(f"perception: {r.message[:300]}")
        stamp = json.loads(r.message)["stamp"]
        while not (self.facts and abs(float(self.facts["stamp"]) - stamp) < 1e-6):
            if time.time() - t0 > 960:
                raise Fail("perception: no scene facts for this call")
            time.sleep(0.02)
        res = self.facts["results"]
        self.say(f"perceived ({time.time() - t0:.1f} s): " + "; ".join(f"{v['name']} {v['location']}" for v in res["vials"])
                 + f" | free dishes {[d['name'] for d in res['dishes'] if not d['occupied']]}"
                 + f" | rack {'ok' if res['rack'].get('ok') else 'MISSING'}")
        return res, round(time.time() - t0, 1)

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

    def holding(self, rec, arm, key):
        w = self.jaw.get(arm, 0.0)
        rec["jaws"][key] = round(w, 4)
        if w < HOLD_MIN[arm]:
            raise Fail(f"tube lost ({key}: {arm} jaws {w * 1000:.1f} mm)")

    # ------------------------------------------------------------ one tube
    def pick(self, rec, vid, T_v, rack):
        """Left: cap grasp from the rack, lift. -> (cap grasp width, left TCP at the lift end)."""
        g = self.choose(rec, "cap grasp", "left", vid, candidates("vial", T_v, CAP_RULE, arm="left"),
                        pre_distance=PRE, check_approach=True)
        if not g["ok"]:
            raise Fail(f"no motion plan: cap grasp: {g['message'][:200]}")
        w = g["width"]
        rec["fit"]["cap"] = pad_fit(matrix(g["grasp"]), T_v)
        self.grip(rec, "left", w + OPEN_CAP)
        self.move(rec, "left_to_pregrasp", self.pc.move_joints("left", g["pre_grasp_joints"], speed="transit"))
        for o in OPEN_CAPS:     # a neighbour's cap next to a finger: the widest opening whose approach plans
            if o != OPEN_CAP:
                self.grip(rec, "left", w + o)
            r = self.pc.move_ee("left", g["grasp"], linear=True, speed="approach", touch=[vid], jaw_width=w + o)
            if r["ok"]:
                break
        rec["jaws"]["left_approach_open"] = round(w + o, 4)
        self.move(rec, "left_approach", r)
        if self.grip(rec, "left", 0.0, GRIP_EFFORT, CLOSE_SPEED, "left_closed") < HOLD_MIN["left"]:
            self.grip(rec, "left", w + OPEN_CAP)
            self.pc.move_ee("left", g["pre_grasp"], linear=True, speed="retreat", touch=[vid])
            raise Fail("grasp failed (empty jaws)")
        self.pc.attach("left", vid)
        T = matrix(r["final_poses"]["left"])
        T[2, 3] += LIFT
        r = self.move(rec, "left_lift", self.pc.move_ee("left", T, linear=True, speed="lift", touch=[rack] if rack else []))
        self.holding(rec, "left", "left_after_lift")
        return w, matrix(r["final_poses"]["left"])

    def handover(self, rec, vid, w_cap, T_tcp):
        """Both arms to the rendezvous (left holding the tube at a handover pose, right at a body pre-grasp), settle,
        right approach + close, tube to the right hand, left opens, retreats, home. -> right TCP holding the tube."""
        T_v = self.pc.object_pose(vid)["T"]
        T_v_tcp = np.linalg.inv(T_v) @ T_tcp
        poses = handover_poses(T_v, T_v_tcp)
        i0, gr, w_held, t_end = 0, None, rec["jaws"]["left_after_lift"], time.time() + HANDOVER_S
        while time.time() < t_end:
            rest = poses[i0:]
            gl = self.choose(rec, "left handover pose", "left", "", rest, widths=[w_held] * len(rest), pre_distance=-1.0,
                             check_approach=False, timeout=30.0)
            if not gl["ok"]:
                break
            i0 += gl["index"] + 1
            T_vh = matrix(gl["grasp"]) @ np.linalg.inv(T_v_tcp)       # the tube there (planned)
            gr = self.choose(rec, "body grasp", "right", vid, candidates("vial", T_vh, BODY_RULE, arm="right"),
                             pre_distance=PRE, pre_width=OPEN_W, check_approach=True, timeout=15.0,
                             assume=("left", gl["grasp_joints"]))
            if gr["ok"]:
                break
        if not gr or not gr["ok"]:
            raise Fail("no motion plan: handover" + (f": {gr['message'][:200]}" if gr else ""))
        self.grip(rec, "right", OPEN_W)
        r = self.move(rec, "both_rendezvous", self.pc.move_both(gl["grasp_joints"], gr["pre_grasp_joints"], speed="carry"))
        T_l = matrix(r["final_poses"]["left"])
        self.sleep(SETTLE_S)
        self.holding(rec, "left", "left_at_handover")
        r = self.move(rec, "right_approach", self.pc.move_ee("right", gr["grasp"], linear=True, speed="approach",
                                                             touch=[vid], jaw_width=OPEN_W))
        T_r = matrix(r["final_poses"]["right"])
        rec["fit"]["body"] = pad_fit(T_r, self.pc.object_pose(vid)["T"])
        if self.grip(rec, "right", 0.0, GRIP_EFFORT, CLOSE_SPEED, "right_closed") < HOLD_MIN["right"]:
            raise Fail("handover failed (right jaws empty)")
        self.pc.detach(vid, "left")
        self.pc.attach("right", vid)
        self.grip(rec, "left", w_cap + RELEASE_CAP, key="left_released")
        self.sleep(0.5)
        away = T_l[:3, 3] - T_r[:3, 3]                     # from the right hand to the left one
        away /= np.linalg.norm(away)
        self.move(rec, "left_retreat", self.retreat("left", [vid] + RIGHT_HAND, (
            back(T_l, PRE), shift(T_l, away * PRE), shift(back(T_l, 0.03), away * 0.03), back(T_l, 0.03), up(T_l, 0.05))))
        self.move(rec, "left_home", self.pc.home("left"))
        self.grip(rec, "left", 0.0)
        self.holding(rec, "right", "right_after_handover")
        return T_r

    def place(self, rec, vid, T_tcp, dishes):
        """Right: lay the held tube on the first free dish with a plan, release, home. -> the dish."""
        T_tcp_v = np.linalg.inv(T_tcp) @ self.pc.object_pose(vid)["T"]
        w = rec["jaws"]["right_after_handover"]
        for d in dishes:
            poses = [T for clear in PLACE_CLEAR for T in lying_places(d["T"], T_tcp_v, clear)]
            g = self.choose(rec, f"lying place {d['name']}", "right", d["id"], poses, widths=[w] * len(poses),
                            pre_distance=PLACE_PRE, pre_width=w, check_approach=True, timeout=40.0)
            if g["ok"]:
                break
        else:
            raise Fail("no motion plan: lying place on a free dish")
        self.move(rec, "right_carry", self.pc.move_joints("right", g["pre_grasp_joints"], speed="carry"))
        self.holding(rec, "right", "right_at_dish")
        r = self.move(rec, "right_down", self.pc.move_ee("right", g["grasp"], linear=True, speed="approach",
                                                         touch=[d["id"]]))
        self.sleep(0.5)
        self.grip(rec, "right", OPEN_W, speed=CLOSE_SPEED, key="right_released")
        self.sleep(1.0)
        self.pc.detach(vid, "right")
        T = matrix(r["final_poses"]["right"])
        self.move(rec, "right_retreat", self.retreat("right", [vid, d["id"]] + self.support, (back(T, PRE), up(T, 0.06))))
        self.move(rec, "right_home", self.pc.home("right"))
        self.grip(rec, "right", 0.0)
        return d

    def retreat(self, arm, touch, targets):
        """First straight retreat that plans (the hand may touch what it just let go of), else a free move home."""
        for T_r in targets:
            r = self.pc.move_ee(arm, T_r, linear=True, speed="retreat", touch=touch)
            if r["ok"]:
                return r
        return self.pc.move_joints(arm, "home", touch=touch)

    def recover(self, vid, near):
        """After a failure: nothing held in the scene, grippers open, both arms home (the hands may touch the objects
        near them), grippers closed."""
        self.pc.detach(vid)
        for arm in ("left", "right"):
            self.pc.open(arm, OPEN_W)
        r = self.pc.move_joints("both", "home", touch=[vid] + near + self.support)
        for arm in ("left", "right"):
            self.pc.close(arm)
        return r["ok"]

    # ------------------------------------------------------------ episode
    def tubes(self, summary, res, used, placed, max_tubes, plan_only, rack_only):
        """One round: load the scene from the last perception call, every tube still in the rack (nearest the left
        arm first) into a free dish (nearest the right arm first); stops at the first failure. rack_only (a later
        round): only tubes seen in the rack, the scene objects kept (+ the new detections)."""
        sc = self.pc.load_scene(timeout=30, keep_existing=rack_only)
        if not sc["ok"]:
            raise Fail(f"load_scene: {sc['message']}")
        ids = {o: self.pc.object_pose(o)["T"] for o in sc["object_ids"]}

        def scene_id(T):        # perception names (vial_<slot>, dish_<n>) -> scene ids (detection ids): same pose
            T = np.asarray(T, float)
            o = min(ids, key=lambda o: np.linalg.norm(ids[o][:3, 3] - T[:3, 3]))
            return o if np.linalg.norm(ids[o][:3, 3] - T[:3, 3]) < 0.005 else None
        tubes = sorted((v for v in res["vials"] if v["location"] in (("rack",) if rack_only else ("rack", "table"))
                        and scene_id(v["T_obj"])),
                       key=lambda v: np.linalg.norm(np.asarray(v["T_obj"])[:2, 3] - BASE["left"]))
        dishes = [dict(name=d["name"], id=scene_id(d["T_obj"]), T=np.asarray(d["T_obj"], float)) for d in res["dishes"]
                  if not d["occupied"] and scene_id(d["T_obj"])
                  and all(np.linalg.norm(np.asarray(d["T_obj"])[:2, 3] - u) > 0.03 for u in used)]
        rack = scene_id(res["rack"]["T_obj"]) if res["rack"].get("ok") else None
        tray = res.get("tray") or {}
        self.support = [o for o in [scene_id(tray["T_obj"]) if tray.get("ok") else None] if o]   # the dishes stand on it
        summary.setdefault("load_scene", []).append(sc["message"])
        summary.setdefault("tubes_seen", []).append([v["name"] for v in tubes])
        summary.setdefault("free_dishes", []).append([d["name"] for d in dishes])
        for v in tubes[:max_tubes or None]:
            dishes.sort(key=lambda d: np.linalg.norm(d["T"][:2, 3] - BASE["right"]))
            rec = dict(vial=v["name"], id=scene_id(v["T_obj"]), moves=[], choices=[], jaws={}, fit={})
            summary["tubes"].append(rec)
            t1 = time.time()
            try:
                if not dishes:
                    raise Fail("no free dish")
                if plan_only:
                    g = self.choose(rec, "cap grasp", "left", rec["id"],
                                    candidates("vial", np.asarray(v["T_obj"]), CAP_RULE, arm="left"), check_approach=True)
                    rec["outcome"] = "planned (plan only)" if g["ok"] else f"no motion plan: {g['message'][:200]}"
                    continue
                w, T = self.pick(rec, rec["id"], np.asarray(v["T_obj"], float), rack)
                T = self.handover(rec, rec["id"], w, T)
                d = self.place(rec, rec["id"], T, dishes)
                dishes.remove(d)
                used.append(d["T"][:2, 3])
                placed.append(rec["id"])
                rec.update(outcome="released in the dish", dish=d["name"])
            except Fail as e:
                rec["outcome"] = str(e)
                self.recover(rec["id"], [d["id"] for d in dishes] + ([rack] if rack else []))
            rec["wall_s"] = round(time.time() - t1, 1)
            rec["plan_s"] = round(sum(c["s"] for c in rec["choices"]) + sum(m["plan_s"] for m in rec["moves"]), 1)
            self.say(f"{rec['vial']}: {rec['outcome']} ({rec['wall_s']} s, planning {rec['plan_s']} s, "
                     f"fit {rec['fit']}, jaws {rec['jaws']})")
            self.dump(summary)
            if rec["outcome"] != "released in the dish":
                break

    def stash(self, placed):
        """The tubes laid down so far -> boxes in the scene (a new scene may reuse their detection ids)."""
        for i, oid in enumerate(placed):
            o = self.pc.object_pose(oid)
            if o.get("ok") and o.get("T") is not None:
                T = np.array(o["T"], float)
                T[:3, 3] += T[:3, 2] * VIAL["length"] / 2
                self.pc.remove(oid)
                self.pc.add_box(f"laid_tube_{i}", T, (2 * VIAL["cap_radius"], 2 * VIAL["cap_radius"], VIAL["length"]))
        placed.clear()

    def run(self, max_tubes=0, plan_only=False):
        t0 = time.time()
        while self.t < 2.0 and time.time() - t0 < 300:      # the world runs (sim time) and the objects settled
            time.sleep(0.05)
        summary = dict(tubes=[], verified=None, rounds=0)
        used, placed = [], []           # dish positions used (perception does not always see a lying tube), tube ids
        try:
            for rnd in range(ROUNDS + 1):
                names = [r["dish"] for r in summary["tubes"] if r.get("dish")]
                if rnd and (plan_only or not names):
                    break
                res, dt = self.perceive("perceive" if rnd == 0 else "verify" if rnd == 1 else f"verify_{rnd}")
                summary.setdefault("perceive_s", dt)
                if rnd:         # verify: a tube lying in every dish used
                    seen = {v["dish"] for v in res["vials"] if v.get("lying") and v["dish"]}
                    summary["verified"] = all(d in seen for d in names)
                    summary["verify"] = dict(placed=names, lying_tubes_seen_in=sorted(seen))
                failed = any(not r["outcome"].startswith("released") for r in summary["tubes"])
                if rnd == ROUNDS or failed or rnd and not any(v["location"] == "rack" for v in res["vials"]):
                    break
                if rnd:         # tubes the last call missed: a new scene, the tubes laid down so far kept as boxes
                    self.stash(placed)
                summary["rounds"] = rnd + 1
                self.tubes(summary, res, used, placed, max_tubes, plan_only, rack_only=bool(rnd))
        except Fail as e:
            summary["error"] = str(e)
        ok = bool(summary["tubes"]) and all(r["outcome"].startswith(("released", "planned")) for r in summary["tubes"])
        summary.update(outcome="all tubes released in dishes" if ok else (summary.get("error") or next(
            (r["outcome"] for r in summary["tubes"] if not r["outcome"].startswith(("released", "planned"))), "no tube")),
            ok=ok, wall_s=round(time.time() - t0, 1))
        self.dump(summary)
        self.say(f"done: {summary['outcome']}, verified {summary['verified']} ({summary['wall_s']} s)")
        from std_msgs.msg import String
        for _ in range(3):
            self.status.publish(String(data="[loop] LOOP_END " + json.dumps(dict(verdict=summary["outcome"], ok=ok,
                                                                                 verified=summary["verified"]))))
            time.sleep(0.5)
        return summary

    def dump(self, summary):
        with open(os.path.join(self.out, "vial_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def shift(T, d):
    T = T.copy()
    T[:3, 3] += d
    return T


def up(T, dz):
    return shift(T, [0, 0, dz])


def main():
    ap = argparse.ArgumentParser(prog="vial_task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tubes", type=int, default=0, help="0 = every tube in the rack")
    ap.add_argument("--plan-only", action="store_true", help="perceive, load the scene, choose cap grasps; no motion")
    a = ap.parse_args()
    s = VialTask(a.out).run(a.max_tubes, a.plan_only)
    print(json.dumps(dict(outcome=s["outcome"], ok=s["ok"], verified=s["verified"], wall_s=s["wall_s"])), flush=True)
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    os._exit(main())
