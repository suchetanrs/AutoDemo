#!/usr/bin/env python3
"""Task D: one tube from the rack into a free dish, upright: LEFT arm picks it, hands it over to the RIGHT arm, the right
arm places it. Perception only (perception/pose/vial_pose.py through the service), MoveIt only (planning/piperx_moveit).

Runs in the MoveIt image with a CameraSource and a RobotExecutor (execution/interfaces.py; sim or real backend). Never
talks to Gazebo; never reads a sim pose.

  capture -> /perceive_vials (cap / rack / dish / tray masks -> poses) -> planning scene (table slab, rack, tray, dishes,
  tubes as their model meshes at the perceived poses) -> every motion planned by MoveIt before the robot moves:
    A  left:  OMPL to the pre-grasp, Pilz LIN approach to the cap (fingers may touch the tube), tube attached,
              Pilz LIN lift out of the hole (the tube may touch the rack while it leaves the hole)
    B  both:  handover search (tube position in front of both arms x tube turn about its axis x right-arm side grasps of
              the body under the left fingers: IK with the other arm and the attached tube in the scene), ONE both_arms
              OMPL plan to the rendezvous (left holding the tube, right at its pre-grasp), right Pilz LIN approach;
              tube moved to the right hand; left Pilz LIN retreat + OMPL home
    C  right: OMPL carry to 8 cm above the dish centre (tube upright, any turn about its axis), Pilz LIN down, release,
              Pilz LIN retreat, OMPL home
  -> execute (gripper = direct commands: slow closes) -> verify with a fresh capture (the tube in that dish).
Fixed task geometry (not object poses): grasp heights on the tube, approach pitches / headings, the handover region,
approach / lift distances (VialGeometry); MoveIt checks every candidate. A failed plan = "no motion plan", no fallback
motion. FALLBACK (the user's second choice): when no handover is feasible, the left arm places the tube itself
(VIAL_DIRECT=1 forces it).

  python3 -m tools.entry --backend sim vials --out DIR [--vial next] [--dish next]   (one tube; the skill
  pick_vial_place_in_dish wraps VialTask.run)
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np

from execution import pick_planner as pp
from execution.table_clean_loop import jsonable
from perception.service.client import perceive_vials
from planning import piperx_kin as pk
from planning.piperx_moveit.api import PiperXMoveIt, pose7

HOLD_MIN = {"cap": 0.02, "body": 0.015}     # jaw opening [m] above which the tube is between the fingers
OPEN_W = 0.055                              # right approach / release opening (body 29 mm; real gripper max ~70 mm)
RELEASE_CAP = 0.040                         # left lets go of the cap at the handover (2.5 mm a side: the right hand is near)
OPEN_CAP = 0.045                            # left approach to a cap (35 mm): fingers clear the neighbour caps at 55 mm
CLOSE_SPEED = 0.02                          # slow close (task C: step closes push / tunnel light objects)
PLAN_BUDGET_S = float(os.environ.get("VIAL_PLAN_BUDGET_S", 180))
HANDOVER_S = 60.0           # handover + place search per cap grasp
SEARCH_PLAN_S = 2.0
DIRECT = os.environ.get("VIAL_DIRECT", "") == "1"
PROBE = os.environ.get("VIAL_PROBE_CAPTURE", "") == "1"     # diagnosis: capture after the handover / before + after the release
TABLE = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}
NO_PLAN = "no motion plan"
IK_S = float(os.environ.get("VIAL_IK_S", 0.15))   # pick_ik timeout of the key candidate IKs (kinematics.yaml: 0.05 s)


class NoPlan(Exception):
    pass


def T_of(p):
    return pp.pose_matrix(p[:3], pp.q2R(*p[3:7]))


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def heading(xy_from, xy_to):
    return math.degrees(math.atan2(xy_to[1] - xy_from[1], xy_to[0] - xy_from[0]))


class VialGeometry:
    """Task geometry in the tube frame (bottom centre, z up) and the candidate lists. numpy only, no IK."""
    PRE = 0.06              # pre-grasp / retreat along the approach [m]
    LIFT = 0.11             # out of the 75 mm deep hole
    PLACE_ABOVE = 0.08      # pre-place height of the tube above its final pose
    PLACE_CLEAR = (0.004, 0.008, 0.015)  # release heights of the tube bottom over the dish floor, best first (1.5 cm drop: one
                                  # tube toppled; lower: the right TCP is out of reach more often)
    LEFT_PITCH = (45, 30, 60, 15, 75)
    # right-hand body grasps (height from the tube bottom, pitch), best first: low enough to stay >= 1-2 cm under the
    # left fingers on the cap, high enough over the dish rim; in the dish the right TCP is then only 6-9 cm above the
    # table, where the right arm needs pitch >= 45 deg (>= 30 deg from 9 cm up)
    # (2026-11-06: at 4.5-7.5 cm the closed right fingers reached the left fingers on the cap in every handover;
    # in the dish the right fingertips stay inside the dish's inner floor, so a low grasp only has to clear the floor)
    BODY = ((0.05, 45), (0.05, 60), (0.045, 45), (0.045, 60), (0.04, 45), (0.04, 60))   # at / above the CoM (4 cm, water-filled):
                                                                                     # below it the tube fell over in the hand
    # left hand's heading offsets at the handover, best first (sim search 2026-11-06: turns toward -y leave room for the
    # right hand coming from the right; 0 / +-20 had no left IK, +40 / +60 no right IK)
    HANDOVER_TURNS = (-40, -60, -20, 0, 20, 40, 60)
    TURNS = (0, 20, -20, 40, -40, 60, -60)      # approach heading offsets from the base -> target direction [deg]
    HANDOVER = [(x, y, z) for z in (0.10, 0.13, 0.17) for x in (0.40, 0.35, 0.45) for y in (0.0, 0.06, -0.06)]

    def __init__(self):
        self.models = {n: pp.ObjModel(n) for n in ("vial", "rack", "dish", "tray")}
        m = self.models["vial"].meta
        self.L, self.cap_z = m["length"], m["length"] - m["cap_height"] / 2
        self.base = {a: np.array(pk.GEOMETRY["arm_base"][a][:2]) for a in ("left", "right")}
        self.dish_floor = self.models["dish"].meta["floor"]

    @staticmethod
    def side_grasp(T_vial, z, head_deg, pitch_deg):
        """TCP on the tube axis at height z (tube frame), approach heading head (world, deg) pitched down pitch deg,
        jaws closing horizontally (the pads stay on the tube's sides for any pitch)."""
        h, p = math.radians(head_deg), math.radians(pitch_deg)
        app = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), -math.sin(p)])
        R = pp.approach_R(app, np.array([-math.sin(h), math.cos(h), 0.0]))
        return pp.pose_matrix((T_vial @ np.array([0, 0, z, 1.0]))[:3], R)

    @classmethod
    def retreats(cls, T):
        """Retreat end poses after letting go, best first: back along the approach 6 / 3 cm, straight up 5 / 3 cm."""
        out = [cls.back(T, cls.PRE), cls.back(T, 0.03)]
        for dz in (0.05, 0.03):
            T2 = T.copy()
            T2[2, 3] += dz
            out.append(T2)
        return out

    @staticmethod
    def back(T, d):
        """T moved d back along its approach axis."""
        T2 = T.copy()
        T2[:3, 3] -= T[:3, 2] * d
        return T2

    def cap_grasps(self, T_vial):
        h0 = heading(self.base["left"], T_vial[:2, 3])
        return [(f"cap_h{t:+d}_p{p}", self.side_grasp(T_vial, self.cap_z, h0 + t, p))
                for t, p in itertools.product(self.TURNS, self.LEFT_PITCH)]

    def turned(self, T_vial, T_vial_tcp, xyz, arm, turns=TURNS):
        """Tube upright at xyz (bottom centre) held as T_vial_tcp (TCP in the tube frame), turned about its axis so the
        arm's approach heading is the base -> xyz direction + each turn. -> [(turn, T_vial_new, T_tcp)]."""
        T_tcp0 = T_vial @ T_vial_tcp
        h_now = math.degrees(math.atan2(T_tcp0[1, 2], T_tcp0[0, 2]))
        h0 = heading(self.base[arm], xyz[:2])
        out = []
        for t in turns:
            Tv = pp.pose_matrix(np.asarray(xyz, float), Rz(math.radians(h0 + t - h_now))[:3, :3] @ T_vial[:3, :3])
            out.append((t, Tv, Tv @ T_vial_tcp))
        return out

    def body_grasps(self, T_vial):
        h0 = heading(self.base["right"], T_vial[:2, 3])
        return [(f"body_z{z * 100:.1f}_h{t:+d}_p{p}", self.side_grasp(T_vial, z, h0 + t, p))
                for (z, p), t in itertools.product(self.BODY, self.TURNS)]


class VialTask:
    def __init__(self, camera, robot, out, node_name="vial_task"):
        self.camera, self.robot, self.out = camera, robot, out
        self.rig = PiperXMoveIt(robot, node_name=node_name)
        self.g = VialGeometry()
        self.scene_ids = []
        self.trace = []

    # ------------------------------------------------------------ io
    def say(self, text):
        self.robot.status(f"[vials] {text}")

    def st(self):
        return self.robot.state()

    def jaw(self, arm):
        return float(self.st()["arms"][arm]["grip"])

    def grip(self, arm, w, speed=None, settle=0.0):
        """Direct gripper command, then 1 s of robot time (+ travel at speed + settle) before the opening is read."""
        t = 1.0 + (abs(w - self.jaw(arm)) / speed if speed else 0.0) + settle
        self.rig.gripper(arm, w, speed=speed, wait=False)
        self.robot.sleep(t)
        return self.jaw(arm)

    def perceive(self, d):
        t0 = time.time()
        cap = self.camera.capture(d)
        t1 = time.time()
        res = perceive_vials(cap, cap)
        r = res["results"]
        self.say("perceived: " + "; ".join(f"{v['name']} {v['location']}" for v in r["vials"]) +
                 f" | free dishes {[x['name'] for x in r['dishes'] if not x['occupied']]}"
                 f" | rack {'ok' if r['rack'].get('ok') else 'MISSING'} (capture {t1 - t0:.1f} s, perceive {time.time() - t1:.1f} s)")
        return r, dict(capture_s=round(t1 - t0, 2), perceive_s=round(time.time() - t1, 2), capture=cap)

    # ------------------------------------------------------------ planning scene
    def set_scene(self, r):
        for i in self.scene_ids:
            self.rig.remove_object(i)
        self.scene_ids = []
        z = r["table_z"]
        cx, cy = np.mean(TABLE["x"]), np.mean(TABLE["y"])
        self.rig.add_box("table", (cx, cy, z - 0.01), (TABLE["x"][1] - TABLE["x"][0], TABLE["y"][1] - TABLE["y"][0], 0.02))
        self.scene_ids.append("table")
        objs = [(v["name"], "vial", v["T_obj"]) for v in r["vials"]] + [(d["name"], "dish", d["T_obj"]) for d in r["dishes"]]
        for k in ("rack", "tray"):
            if r[k].get("ok"):
                objs.append((k, k, r[k]["T_obj"]))
        for name, kind, T in objs:
            self.rig.add_meshes(name, pose7(np.array(T)), self.g.models[kind].meshes)
            self.scene_ids.append(name)

    def plan_state(self, **q):
        self.rig.set_state(None, q)

    def solve(self, arm, T, seeds, timeout=IK_S):
        """MoveIt IK (+ scene check) from each seed in turn: pick_ik's random restarts miss collision-free branches."""
        for sd in seeds:
            q = self.rig.ik(arm, pose7(T), seed=sd, timeout=timeout)
            if q is not None:
                return q
        return None

    def held_meshes(self, T_tcp_vial):
        return [(V, F, pose7(T_tcp_vial)) for V, F in self.g.models["vial"].meshes]

    # ------------------------------------------------------------ planning
    def plan_pick(self, vial, T_v, t_end):
        """A: left pre-grasp (OMPL), approach (LIN), lift (LIN) with the tube attached. A generator: yields each feasible
        pick with the scene as at its lift end (tube on the left hand); resumed = undone, next cap grasp."""
        rig, g = self.rig, self.g
        hand = rig.hand_links("left")
        st = self.st()
        why = []
        found = 0
        for label, T_g in g.cap_grasps(T_v):
            if time.time() > t_end:
                why.append("budget")
                break
            rig.set_state(st)
            rig.set_jaws("left", 0.034)                    # the grasp with the jaws closed on the cap
            rig.allow(vial, hand)
            q_g = self.solve("left", T_g, (None, pk.HOME))
            rig.set_jaws("left", OPEN_CAP)
            if q_g is None:
                rig.allow(vial, hand, False)
                continue
            q_pre = self.solve("left", g.back(T_g, g.PRE), (q_g, q_g)) if q_g is not None else None
            rig.allow(vial, hand, False)
            if q_pre is None:
                why.append(f"{label}: no pre-grasp IK")
                continue
            to_pre = rig.plan("left", joints=q_pre, kind="transit", start="scene", planning_time=SEARCH_PLAN_S)
            if to_pre[0] is None:
                why.append(f"{label}: no OMPL to the pre-grasp")
                continue
            rig.allow(vial, hand)
            app = rig.plan("left", pose7(T_g), planner="lin", kind="approach", start={"left": q_pre})
            if app[0] is None:
                rig.allow(vial, hand, False)
                why.append(f"{label}: no LIN approach")
                continue
            q_g = rig.end_q(app[0], "left")
            T_g = T_of(rig.fk("left", q_g))
            T_tcp_v = np.linalg.inv(T_g) @ T_v
            self.plan_state(left=q_g)
            rig.set_jaws("left", 0.035)
            rig.attach(vial, "left", meshes=self.held_meshes(T_tcp_v))
            rig.allow(vial, ["rack"])
            T_l = T_g.copy()
            T_l[2, 3] += g.LIFT
            lift = rig.plan("left", pose7(T_l), planner="lin", kind="lift", start="scene")
            rig.allow(vial, ["rack"], False)
            if lift[0] is None:
                rig.detach(vial, "left", remove=True)
                rig.allow(vial, hand, False)
                rig.add_meshes(vial, pose7(T_v), g.models["vial"].meshes)
                why.append(f"{label}: no LIN lift")
                continue
            self.plan_state(left=rig.end_q(lift[0], "left"))
            found += 1
            yield dict(label=label, T_g=T_g, T_tcp_v=T_tcp_v, q_pre=q_pre, to_pre=to_pre, approach=app, lift=lift,
                       T_v_lift=T_l @ T_tcp_v)
            for a in ("left", "right"):                   # undo: the tube back in the rack
                rig.detach(vial, a, remove=False)
            rig.remove_object(vial)
            rig.allow(vial, hand, False)
            rig.add_meshes(vial, pose7(T_v), g.models["vial"].meshes)
        if not found:
            raise NoPlan("pick: " + ("; ".join(why[-6:]) or "no collision-free IK for any cap grasp"))

    def place_reachable(self, arm, T_tcp_v, dishes, q_other):
        """Quick filter before planning a handover: some dish and tube turn with IK for the release and the pre-place pose
        (the other arm at home, the tube not attached yet)."""
        rig, g = self.rig, self.g
        other = "left" if arm == "right" else "right"
        q_arm = rig.scene_q(arm)
        self.plan_state(**{other: pk.HOME})
        ok = False
        for d in dishes:
            xyz = (np.array(d["T_obj"]) @ np.array([0, 0, g.dish_floor + max(g.PLACE_CLEAR), 1.0]))[:3]
            for _, _, T_g in g.turned(np.eye(4), np.linalg.inv(T_tcp_v), xyz, arm):
                T_pre = T_g.copy()
                T_pre[2, 3] += g.PLACE_ABOVE
                if rig.ik(arm, pose7(T_g), timeout=IK_S) is not None and rig.ik(arm, pose7(T_pre), timeout=IK_S) is not None:
                    ok = True
                    break
            if ok:
                break
        self.plan_state(**{other: q_other, arm: q_arm})
        return ok

    def plan_handover(self, vial, pick, dishes, t_end, stats):
        """B: from the lift end (tube on the left hand): rendezvous (both_arms OMPL), right approach (LIN), transfer,
        left retreat (LIN) + home (OMPL). A generator: yields each feasible handover with the scene left as after it
        (tube on the right hand, left at home); when the consumer resumes it (no place plan from there), the transfer
        is undone and the search goes on."""
        rig, g = self.rig, self.g
        hL, hR = rig.hand_links("left"), rig.hand_links("right")
        T_v0, T_vt = pick["T_v_lift"], np.linalg.inv(pick["T_tcp_v"])     # tube at the lift end; TCP in the tube frame
        q_lift = rig.end_q(pick["lift"][0], "left")
        q_r0 = np.array(self.st()["arms"]["right"]["q"])
        tried = 0
        reach = {}
        q_ok = None                 # last right grasp solution: warm start of the next right IKs
        stats["fail"] = {}

        def fail(stage):
            stats["fail"][stage] = stats["fail"].get(stage, 0) + 1
        for xyz in g.HANDOVER:
            for turn, T_vh, T_gL in g.turned(T_v0, T_vt, xyz, "left", g.HANDOVER_TURNS):
                if time.time() > t_end:
                    raise NoPlan(f"handover: budget ({tried} handover poses with both IKs tried)")
                for seed in (q_lift, np.array(pk.HOME)):        # two IK branches of the left arm (seeds)
                    self.plan_state(left=q_lift, right=q_r0)
                    q_l = rig.ik("left", pose7(T_gL), seed=seed, timeout=IK_S)
                    if q_l is None:
                        fail("left IK at the handover")
                        continue
                    self.plan_state(left=q_l)
                    rig.set_jaws("right", OPEN_W)
                    for label, T_gR in g.body_grasps(T_vh):
                        rig.allow(vial, hR)
                        rig.set_jaws("right", 0.028)            # the grasp with the jaws closed on the body
                        q_r = self.solve("right", T_gR, (None,) if q_ok is None else (q_ok, None), timeout=None)
                        rig.set_jaws("right", OPEN_W)
                        q_rp = None if q_r is None else self.solve("right", g.back(T_gR, g.PRE), (q_r, q_r))
                        if q_rp is not None:
                            q_ok = q_r
                        rig.allow(vial, hR, False)
                        # body height + pitch: the place does not depend on the heading (the tube turns). pick_ik is random:
                        # a key is dropped after 3 misses, kept after one hit
                        key = label.split("_h")[0] + label[label.rindex("_p"):]
                        if q_rp is not None and reach.get(key, 0) in (0, 1, 2):
                            reach[key] = True if self.place_reachable("right", np.linalg.inv(T_gR) @ T_vh, dishes, q_l) \
                                else reach.get(key, 0) + 1
                        if q_rp is None or reach.get(key) is not True:
                            fail("right IK" if q_rp is None else "no place IK for this body grasp")
                            continue
                        tried += 1
                        stats["tried"] = tried
                        self.plan_state(left=q_lift, right=q_r0)
                        meet = rig.plan_both(q_l, q_rp, kind="carry", planning_time=SEARCH_PLAN_S, start="scene")
                        if meet[0] is None:
                            fail("rendezvous")
                            self.plan_state(left=q_l)
                            continue
                        self.plan_state(left=q_l, right=q_rp)
                        rig.allow(vial, hR)
                        app = rig.plan("right", pose7(T_gR), planner="lin", kind="approach", start="scene")
                        if app[0] is None:
                            fail("right LIN approach")
                            rig.allow(vial, hR, False)
                            self.plan_state(left=q_l)
                            continue
                        q_rg = rig.end_q(app[0], "right")
                        # transfer in the scene: the tube goes to the right hand where it is
                        self.plan_state(right=q_rg)
                        rig.set_jaws("right", 0.028)
                        rig.detach(vial, "left", remove=False)
                        T_tcpR_v = np.linalg.inv(T_of(rig.fk("right", q_rg))) @ T_vh
                        rig.attach(vial, "right", meshes=self.held_meshes(T_tcpR_v))
                        rig.allow(vial, hL + hR)
                        rig.set_jaws("left", RELEASE_CAP)
                        T_l = T_of(rig.fk("left", q_l))
                        ret = (None, None)
                        for T_r in g.retreats(T_l):
                            ret = rig.plan("left", pose7(T_r), planner="lin", kind="retreat", start="scene")
                            if ret[0] is not None:
                                break
                        rig.allow(vial, hL, False)
                        if ret[0] is None:
                            fail("left LIN retreat")
                        if ret[0] is not None:
                            self.plan_state(left=rig.end_q(ret[0], "left"))
                            home = rig.plan("left", "home", kind="transit", start="scene", planning_time=SEARCH_PLAN_S)
                            if home[0] is not None:
                                rig.set_jaws("left", 0.0)
                                self.plan_state(left=pk.HOME)
                                stats["found"] = stats.get("found", 0) + 1
                                yield dict(xyz=xyz, turn=turn, right_grasp=label, meet=meet, approach=app, retreat=ret,
                                           left_home=home, T_tcpR_v=T_tcpR_v, T_vh=T_vh, tried=tried)
                            else:
                                fail("left home")
                        # undo the transfer (or the consumer's failed place search) and keep searching
                        for a in ("left", "right"):
                            rig.detach(vial, a, remove=False)
                        rig.remove_object(vial)
                        rig.add_meshes(vial, pose7(T_vh), g.models["vial"].meshes)
                        self.plan_state(left=q_l, right=q_rg)
                        rig.attach(vial, "left", meshes=self.held_meshes(np.linalg.inv(T_of(rig.fk("left", q_l))) @ T_vh))
                        rig.allow(vial, hR, False)
                        rig.set_jaws("left", 0.035)
                        self.plan_state(left=q_l, right=q_r0)
        if not stats.get("found"):
            raise NoPlan(f"handover: no feasible rendezvous ({tried} handover poses with both IKs, rendezvous / approach / "
                         "retreat plans failed)")

    def plan_place(self, arm, vial, T_tcp_v, dishes, t_end):
        """C: tube held by arm (T_tcp_v = tube in the TCP frame), from the scene's current state: OMPL carry to above a
        dish (first of dishes that plans), Pilz LIN down, release, Pilz LIN retreat, OMPL home."""
        rig, g = self.rig, self.g
        hand = rig.hand_links(arm)
        T_vt = np.linalg.inv(T_tcp_v)
        q0 = rig.scene_q(arm)
        why = []
        for d, clear in itertools.product(dishes, g.PLACE_CLEAR):
            T_d = np.array(d["T_obj"])
            xyz = (T_d @ np.array([0, 0, g.dish_floor + clear, 1.0]))[:3]
            for turn, T_vp, T_g in g.turned(np.eye(4), T_vt, xyz, arm):
                if time.time() > t_end:
                    raise NoPlan("place: budget; " + "; ".join(why[-4:]))
                self.plan_state(**{arm: q0})
                T_pre = T_g.copy()
                T_pre[2, 3] += g.PLACE_ABOVE
                q_p = rig.ik(arm, pose7(T_g), timeout=IK_S)
                q_pre = None if q_p is None else rig.ik(arm, pose7(T_pre), seed=q_p, timeout=IK_S)
                if q_pre is None:
                    continue
                self.plan_state(**{arm: q0})
                carry = rig.plan(arm, joints=q_pre, kind="carry", start="scene", planning_time=SEARCH_PLAN_S)
                if carry[0] is None:
                    why.append(f"{d['name']} turn {turn}: no OMPL carry")
                    continue
                self.plan_state(**{arm: q_pre})
                rig.allow(vial, [d["name"]])
                down = rig.plan(arm, pose7(T_g), planner="lin", kind="approach", start="scene")
                if down[0] is None:
                    rig.allow(vial, [d["name"]], False)
                    why.append(f"{d['name']} turn {turn}: no LIN down")
                    continue
                q_d = rig.end_q(down[0], arm)
                self.plan_state(**{arm: q_d})
                rig.detach(vial, arm, remove=False)       # released: the tube stays in the dish
                rig.allow(vial, hand)
                rig.set_jaws(arm, OPEN_W)
                T_now = T_of(rig.fk(arm, q_d))
                T_up = T_now.copy()
                T_up[2, 3] += 0.06
                ret = None
                for T_r in (g.back(T_now, g.PRE), T_up):
                    ret = rig.plan(arm, pose7(T_r), planner="lin", kind="retreat", start="scene")
                    if ret[0] is not None:
                        break
                rig.allow(vial, hand, False)
                home = None
                if ret[0] is not None:
                    self.plan_state(**{arm: rig.end_q(ret[0], arm)})
                    home = rig.plan(arm, "home", kind="transit", start="scene", planning_time=SEARCH_PLAN_S)
                if home is not None and home[0] is not None:
                    return dict(dish=d["name"], turn=turn, carry=carry, down=down, retreat=ret, home=home, T_vp=T_vp)
                why.append(f"{d['name']} turn {turn}: no retreat / home")
                rig.attach(vial, arm, meshes=self.held_meshes(T_tcp_v))
                rig.allow(vial, [d["name"]], False)
        raise NoPlan("place: " + ("; ".join(why[-6:]) or "no IK above any free dish"))

    def plan_all(self, vial, T_v, dishes):
        """A -> B -> C for the first cap grasp with a handover and a place plan (each pick at most HANDOVER_S of search);
        none -> FALLBACK: a pick with a direct place by the left arm."""
        t0 = time.time()
        t_end = t0 + PLAN_BUDGET_S
        q_r0 = np.array(self.st()["arms"]["right"]["q"])
        whys = []
        if not DIRECT:
            for pick in self.plan_pick(vial, T_v, t_end):
                stats, why = {}, ""
                try:
                    for hand in self.plan_handover(vial, pick, dishes, min(t_end, time.time() + HANDOVER_S), stats):
                        try:
                            place = self.plan_place("right", vial, hand["T_tcpR_v"], dishes, t_end)
                        except NoPlan as e:
                            why = str(e)
                            stats["fail"]["place"] = stats["fail"].get("place", 0) + 1
                            continue
                        return dict(pick=pick, handover=hand, place=place, plan_s=round(time.time() - t0, 2))
                    why = (f"{stats.get('found', 0)} feasible handovers, no place plan from any "
                           f"({stats.get('tried', 0)} tried; last: {why[:160]})")
                except NoPlan as e:
                    why = str(e)
                whys.append(f"cap grasp {pick['label']}: {why} [failures per stage: {stats.get('fail')}]")
                self.say(f"no handover: {whys[-1]}")
                self.plan_state(left=self.rig.end_q(pick["lift"][0], "left"), right=q_r0)
                if time.time() > t_end:
                    break
            self.say("FALLBACK: the left arm places directly")
        t_end = max(t_end, time.time() + PLAN_BUDGET_S / 2)
        for pick in self.plan_pick(vial, T_v, t_end):
            self.plan_state(left=self.rig.end_q(pick["lift"][0], "left"), right=q_r0)
            try:
                place = self.plan_place("left", vial, pick["T_tcp_v"], dishes, t_end)
            except NoPlan as e:
                whys.append(f"direct, cap grasp {pick['label']}: {e}")
                continue
            pick["handover_failure"] = "; ".join(whys)[:600] if whys else None
            return dict(pick=pick, handover=None, place=place, plan_s=round(time.time() - t0, 2))
        raise NoPlan("; ".join(whys[-4:])[:600] or "no pick")

    # ------------------------------------------------------------ execution
    def run_traj(self, name, traj, info, moves):
        r = self.rig.execute(traj, record=False)
        moves.append(dict(move=name, planner=info.get("planner"), plan_s=info.get("plan_s"),
                          duration_s=round(float(traj.duration), 2), exec_wall_s=r["exec_wall_s"],
                          final_err=round(float(r["final_joint_err"]), 4)))

    def probe(self, rec, tag):
        if PROBE:
            self.camera.capture(os.path.join(self.out, f"cap{rec['iter']}_{tag}"))

    def go_home(self, moves):
        """Both arms home (MoveIt both_arms OMPL from the robot's state), grippers closed."""
        for a in ("left", "right"):
            self.grip(a, OPEN_W)
        self.rig.set_state()
        traj, info = self.rig.plan_both("home", "home", kind="transit")
        if traj is not None:
            self.run_traj("home_both", traj, info, moves)
        for a in ("left", "right"):
            self.grip(a, 0.0)
        return traj is not None

    def execute(self, p, rec):
        """Play the plan; returns an outcome string."""
        moves, jaws = rec.setdefault("moves", []), rec.setdefault("jaws", {})
        pick, hand, place = p["pick"], p["handover"], p["place"]
        arm = "right" if hand else "left"
        self.grip("left", OPEN_CAP)
        self.run_traj("left_to_pregrasp", *pick["to_pre"], moves)
        self.run_traj("left_approach", *pick["approach"], moves)
        jaws["left_closed"] = round(self.grip("left", 0.0, speed=CLOSE_SPEED), 4)
        if jaws["left_closed"] < HOLD_MIN["cap"]:
            self.say(f"left jaws closed to {jaws['left_closed'] * 1000:.1f} mm: cap missed")
            self.grip("left", OPEN_CAP)
            self.rig.set_state()
            self.rig.allow(rec["vial"], self.rig.hand_links("left"))
            traj, info = self.rig.plan("left", pose7(self.g.back(pick["T_g"], self.g.PRE)), planner="lin", kind="retreat")
            if traj is not None:
                self.run_traj("left_back_off", traj, info, moves)
            self.go_home(moves)
            return "grasp failed (empty jaws)"
        self.run_traj("left_lift", *pick["lift"], moves)
        jaws["left_after_lift"] = round(self.jaw("left"), 4)
        if jaws["left_after_lift"] < HOLD_MIN["cap"]:
            self.go_home(moves)
            return "dropped during lift"
        if hand:
            self.grip("right", OPEN_W)
            self.run_traj("both_rendezvous", *hand["meet"], moves)
            if self.jaw("left") < HOLD_MIN["cap"]:
                self.go_home(moves)
                return "dropped during carry"
            self.run_traj("right_approach", *hand["approach"], moves)
            jaws["right_closed"] = round(self.grip("right", 0.0, speed=CLOSE_SPEED), 4)
            if jaws["right_closed"] < HOLD_MIN["body"]:
                self.say(f"right jaws closed to {jaws['right_closed'] * 1000:.1f} mm: handover grasp missed")
                self.go_home(moves)
                return "handover failed (right jaws empty)"
            jaws["left_released"] = round(self.grip("left", RELEASE_CAP, settle=0.5), 4)
            self.run_traj("left_retreat", *hand["retreat"], moves)
            self.run_traj("left_home", *hand["left_home"], moves)
            self.probe(rec, "after_handover")
            self.grip("left", 0.0)
            jaws["right_after_handover"] = round(self.jaw("right"), 4)
            if jaws["right_after_handover"] < HOLD_MIN["body"]:
                self.go_home(moves)
                return "dropped during handover"
        self.run_traj(f"{arm}_carry", *place["carry"], moves)
        jaws[f"{arm}_at_dish"] = round(self.jaw(arm), 4)
        if jaws[f"{arm}_at_dish"] < HOLD_MIN["body" if hand else "cap"]:
            self.go_home(moves)
            return "dropped during carry"
        self.run_traj(f"{arm}_down", *place["down"], moves)
        self.robot.sleep(0.5)                       # let the hand settle before letting go
        self.probe(rec, "before_release")
        self.grip(arm, OPEN_W, speed=CLOSE_SPEED, settle=1.0)
        self.probe(rec, "after_release")
        self.run_traj(f"{arm}_retreat", *place["retreat"], moves)
        self.run_traj(f"{arm}_home", *place["home"], moves)
        self.grip(arm, 0.0)
        return "released in the dish"

    # ------------------------------------------------------------ one tube
    @staticmethod
    def choose(r, vial_sel, dish_sel, left_base, right_base):
        """-> ([tube dicts to try, best first], [dish dicts to try, best first], reason)."""
        in_rack = sorted((v for v in r["vials"] if v["location"] != "dish"),
                         key=lambda v: np.hypot(*(np.array([v["pose"]["x"], v["pose"]["y"]]) - left_base)))
        if vial_sel not in ("next", "", None):
            in_rack = [v for v in r["vials"] if v["name"] == vial_sel or v.get("slot") == vial_sel]
        free = sorted((d for d in r["dishes"] if not d["occupied"]),
                      key=lambda d: np.hypot(*(np.array([d["pose"]["x"], d["pose"]["y"]]) - right_base)))
        if dish_sel not in ("next", "", None):
            free = [d for d in free if d["name"] == dish_sel]
        if not in_rack:
            return [], free, "no tube outside the dishes" if vial_sel in ("next", "", None) else f"no tube {vial_sel!r}"
        if not free:
            return in_rack, [], "no free dish" if dish_sel in ("next", "", None) else f"dish {dish_sel!r} not free"
        return in_rack, free, ""

    def run(self, vial_sel="next", dish_sel="next", max_attempts=2, out=None, plan_only=False):
        """Pick one tube (selector: name / slot / "next") and place it upright in a free dish (name / "next"); verify
        with a fresh capture. -> summary dict (outcome, verified, trace)."""
        if out:
            self.out = out
        os.makedirs(self.out, exist_ok=True)
        self.trace = []
        t_start = time.time()
        while self.st()["t"] < 1.5:
            time.sleep(0.05)
        outcome, target, first, last, k = None, None, None, None, 0
        for attempt in range(1, max_attempts + 1):
            k += 1
            rec = dict(iter=k, attempt=attempt)
            self.trace.append(rec)
            try:
                r, info = self.perceive(os.path.join(self.out, f"cap{k}"))
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"perception: {e}"
                outcome = "perception error"
                break
            rec.update(info)
            first, last = first or r, r
            tubes, dishes, why = self.choose(r, vial_sel, dish_sel, self.g.base["left"], self.g.base["right"])
            rec["estimates"] = dict(vials=[(v["name"], v["pose"]) for v in r["vials"]],
                                    dishes=[(d["name"], d["pose"], d["occupied"]) for d in r["dishes"]],
                                    rack=r["rack"].get("pose"), tray=r["tray"].get("pose"))
            if not tubes or not dishes:
                outcome = why
                break
            rec["dish_candidates"] = [d["name"] for d in dishes]
            p, errs = None, []
            for vial in tubes:                    # "next": the first tube (nearest the left arm first) that plans
                self.set_scene(r)
                try:
                    p = self.plan_all(vial["name"], np.array(vial["T_obj"]), dishes)
                    break
                except NoPlan as e:
                    errs.append(f"{vial['name']}: {e}")
                    self.say(f"{NO_PLAN} for {vial['name']}: {str(e)[:300]}")
            if p is None:
                rec["plan"] = dict(ok=False, error="; ".join(errs)[:800])
                outcome = NO_PLAN
                break
            rec["vial"] = vial["name"]
            target = p["place"]["dish"]
            rec["plan"] = dict(ok=True, plan_s=p["plan_s"], cap_grasp=p["pick"]["label"], dish=target,
                               mode="handover" if p["handover"] else "direct (left arm)",
                               handover=None if not p["handover"] else dict(
                                   xyz=p["handover"]["xyz"], turn=p["handover"]["turn"],
                                   right_grasp=p["handover"]["right_grasp"], candidates_tried=p["handover"]["tried"]),
                               handover_failure=p["pick"].get("handover_failure"))
            self.say(f"plan ({p['plan_s']} s): {vial['name']} -> {target}, cap grasp {p['pick']['label']}, "
                     + (f"handover at {p['handover']['xyz']} ({p['handover']['right_grasp']})" if p["handover"]
                        else "direct place by the left arm"))
            if plan_only:
                outcome = "planned (plan only)"
                break
            t0 = time.time()
            try:
                outcome = self.execute(p, rec)
            except (TimeoutError, RuntimeError) as e:
                outcome = f"error: {e}"
            rec.update(outcome=outcome, exec_wall_s=round(time.time() - t0, 1))
            self.say(f"{vial['name']}: {outcome} ({rec['exec_wall_s']} s)")
            self.dump()
            if outcome == "released in the dish" or not outcome.startswith("grasp failed"):
                break
        verified = None
        if outcome == "released in the dish":
            k += 1
            try:
                r, info = self.perceive(os.path.join(self.out, f"cap{k}"))
                last = r
                inside = [v["name"] for v in r["vials"] if v["dish"] == target]
                verified = bool(inside)
                self.trace.append(dict(iter=k, verify=True, **info, vials_in_target=inside))
            except Exception as e:  # noqa: BLE001
                self.trace.append(dict(iter=k, verify=True, error=str(e)))
        s = dict(outcome=outcome, verified=verified, dish=target, attempts=sum(1 for r in self.trace if "attempt" in r),
                 wall_s=round(time.time() - t_start, 1), initial=first and summarize(first), final=last and summarize(last))
        self.dump(s)
        return s

    def dump(self, summary=None):
        with open(os.path.join(self.out, "trace.json"), "w") as f:
            json.dump(jsonable(self.trace), f, indent=1)
        if summary is not None:
            with open(os.path.join(self.out, "vial_summary.json"), "w") as f:
                json.dump(jsonable(summary), f, indent=1)


def summarize(r):
    """What a planner needs from a vial perception result."""
    return dict(vials=[dict(name=v["name"], location=v["location"], slot=v["slot"], dish=v["dish"], pose=v["pose"])
                       for v in r["vials"]],
                rack=dict(detected=bool(r["rack"].get("ok")), pose=r["rack"].get("pose"),
                          slots=[dict(name=s["name"], occupied=s["occupied"]) for s in r["rack"].get("slots", [])]),
                dishes=[dict(name=d["name"], pose=d["pose"], occupied=d["occupied"]) for d in r["dishes"]],
                tray=dict(detected=bool(r["tray"].get("ok")), pose=r["tray"].get("pose")))


def main(argv, camera, robot):
    ap = argparse.ArgumentParser(prog="vials")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vial", default="next")
    ap.add_argument("--dish", default="next")
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--no-unpause", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="perceive + plan, never move (development)")
    a = ap.parse_args(argv)
    task = VialTask(camera, robot, a.out)
    s = task.run(a.vial, a.dish, a.max_attempts, plan_only=a.plan_only)
    task.say("LOOP_END " + json.dumps({"verdict": s["outcome"]}))
    print(json.dumps(jsonable(s), indent=1), flush=True)
    return 0 if s["verified"] else 1
