#!/usr/bin/env python3
"""Task D / V2: one tube from the rack into a free dish, LYING FLAT: the LEFT arm picks it by the cap, hands it over to the
RIGHT arm, which grasps the body (below the cap, at the CoM) perpendicular to the tube axis and lays the tube on the dish. Perception only (perception/pose/vial_pose.py through the service), MoveIt only (planning/piperx_moveit).

Runs in the MoveIt image with a CameraSource and a RobotExecutor (execution/interfaces.py; sim or real backend). Never
talks to Gazebo; never reads a sim pose.

  capture -> /perceive_vials (cap / rack / dish / tray masks -> poses) -> planning scene (table slab, rack, tray, dishes,
  tubes as their model meshes at the perceived poses) -> every motion planned by MoveIt before the robot moves:
    A  left:  OMPL to the pre-grasp, Pilz LIN approach to the cap (fingers may touch the tube), tube attached,
              Pilz LIN lift out of the hole (the tube may touch the rack while it leaves the hole)
    B  both:  handover search (tube centre in front of both arms x left heading turn x tube tilt about k = axis x left jaw
              (k stays horizontal: no swing about the cap pinch) x right-arm perpendicular grasps of the body at the CoM:
              IK with the other arm, closed jaws and the attached tube in the scene), ONE both_arms
              OMPL plan to the rendezvous (left holding the tube, right at its pre-grasp), right Pilz LIN approach;
              tube moved to the right hand; left Pilz LIN retreat + OMPL home
    C  right: OMPL carry to 8 cm above the lying place (tube centre over the dish centre, axis horizontal along a dish
              diagonal, hand rolled about the axis for reach), Pilz LIN down, release, Pilz LIN retreat, OMPL home
  -> execute (gripper = direct commands: slow closes) -> verify with a fresh capture (the tube lying in that dish).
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
RELEASE_CAP = 0.005                         # left lets go of the cap at the handover: cap + 2.5 mm a side (right hand near)
OPEN_CAP = 0.010                            # left approach to a cap: cap + 5 mm a side (clears the neighbour caps)
GRIP_EFFORT = 2.0                           # squeeze [N per finger]: the sim's default 10 N sank the fingers ~7 mm into
                                            # the 12.5 g tube's cap (MuJoCo contacts are soft for light bodies): it slipped
SETTLE_S = 2.0                              # pause after the rendezvous before the right approach
CLOSE_SPEED = 0.02                          # slow close (task C: step closes push / tunnel light objects)
PLAN_BUDGET_S = float(os.environ.get("VIAL_PLAN_BUDGET_S", 180))
HANDOVER_S = 60.0           # handover + place search per cap grasp
SEARCH_PLAN_S = 2.0
DIRECT = os.environ.get("VIAL_DIRECT", "") == "1"
PROBE = os.environ.get("VIAL_PROBE_CAPTURE", "") == "1"     # diagnosis: capture after the handover / before + after the release
GRASP_FRAMES = os.environ.get("VIAL_GRASP_FRAMES", "") == "1"   # capture right after each grasp closes (key frames)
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
    """Task geometry in the tube frame (bottom centre, z = axis toward the cap) and the candidate lists. numpy only, no IK."""
    PRE = 0.06              # pre-grasp / retreat along the approach [m]
    LIFT = 0.11             # out of the 75 mm deep hole
    PLACE_ABOVE = 0.08      # pre-place height of the tube above its final pose
    # release: lowest point of the lying tube (the cap rim) over the dish floor, best first. With the tube at the pad centre
    # the fingertips reach 2.6 mm past the tube: <= 10 mm has no padded-collision-free IK over the near dishes (sim probe
    # 2026-11-07: 0/96 lying places at 6 and 10 mm, 13-15/96 at 15 mm, 24-37/96 at 20 mm)
    PLACE_CLEAR = (0.015, 0.020)
    LEFT_PITCH = (45, 30, 60, 15, 75)
    # V2 handover: the RIGHT hand grasps the body below the cap perpendicular to the tube axis (approach and jaws both
    # perpendicular to it), at the tube's CoM (vial model.json; the empty conical tube: 75 mm over the tip) + these offsets,
    # best first: a pinch is a hinge about the jaw axis (no torsional friction in MuJoCo), held off the CoM the tube swings
    BODY_DZ = (0.0, -0.005, 0.005)
    # grasp depth (both grasps): the tube axis crosses the approach axis at the finger pads' mid-length (planning/piperx_kin
    # Rig.finger_pad, from the finger mesh: pad z -16.2..+18.0 mm in the TCP frame, mid +0.9 mm), so the whole cross-section
    # (body 29 mm, cap 35 mm vs a 34.2 mm pad) sits between the pads, not at the fingertips (V2 had the body axis 12 mm deep)
    BODY_PHI = 4            # right approach directions around the tube axis tried per handover pose (of 12, best first)
    # tube tilt at the handover [deg from upright], a rotation about k = axis x left jaw (horizontal at the rack pick): k stays
    # horizontal, so gravity has no torque about the left jaw axis (the cap pinch hinge) and the tube cannot swing in the
    # left hand; tilts < 90 keep the cap above the body (a stable hang), 90 = horizontal. The sign tips the tube toward
    # one or the other left jaw.
    HANDOVER_TILT = (-60, -75, -45, -90, -30, 30, 45, 60, 75, 90, 0)   # order: sim probe 2026-11-06 (left + right IK rates)
    # left hand's heading offsets at the handover, best first (D's sim search: turns toward -y leave room for the right hand)
    HANDOVER_TURNS = (-60, -40, -20, 0, 20)
    TURNS = (0, 20, -20, 40, -40, 60, -60)      # cap approach heading offsets from the base -> target direction [deg]
    # tube CENTRE at the handover
    HANDOVER = [(x, y, z) for z in (0.14, 0.17, 0.21) for x in (0.35, 0.40, 0.45) for y in (-0.06, 0.0, 0.06)]
    # V2 place: the tube LIES on the dish floor, centred, axis horizontal along a dish diagonal (the longest free direction
    # of the square inner floor: ~160 mm for the 115 mm tube; along a side only 124 mm), +-15 deg next; the tube may roll
    # about its own axis, so the hand's approach can tilt about the axis (0 = straight down) for reach
    PLACE_PSI = (45, 135, -45, -135, 30, 60, 120, 150, -30, -60, -120, -150)
    PLACE_ROLL = 15         # roll step [deg] of the hand about the lying tube's axis
    PLACE_APPROACH_MAX = 65  # hand approach at most this far from straight down [deg]

    def __init__(self):
        self.models = {n: pp.ObjModel(n) for n in ("vial", "rack", "dish", "tray")}
        m = self.models["vial"].meta
        self.L, self.cap_z = m["length"], m["length"] - m["cap_height"] / 2
        self.r_cap, self.r_body = m["cap_radius"], m["body_radius"]
        self.on_cap, self.on_body = 2 * self.r_cap - 0.001, 2 * self.r_body - 0.001   # jaws closed on it (planning scene)
        self.open_cap, self.release_cap = 2 * self.r_cap + OPEN_CAP, 2 * self.r_cap + RELEASE_CAP
        self.body_z = [m["com"][2] + dz for dz in self.BODY_DZ]
        self.pad = pk.Rig().finger_pad("left")      # same finger on both arms
        self.depth = self.pad["z_mid"]              # tube axis this far along the approach past the TCP
        self.base = {a: np.array(pk.GEOMETRY["arm_base"][a][:2]) for a in ("left", "right")}
        self.dish_floor = self.models["dish"].meta["floor"]

    def side_grasp(self, T_vial, z, head_deg, pitch_deg):
        """Tube axis at height z (tube frame) at the pad centre (self.depth past the TCP), approach heading head (world,
        deg) pitched down pitch deg, jaws closing horizontally (the pads stay on the tube's sides for any pitch)."""
        h, p = math.radians(head_deg), math.radians(pitch_deg)
        app = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), -math.sin(p)])
        R = pp.approach_R(app, np.array([-math.sin(h), math.cos(h), 0.0]))
        return pp.pose_matrix((T_vial @ np.array([0, 0, z, 1.0]))[:3] - app * self.depth, R)

    def grasp_fit(self, T_tcp, T_vial, z, r):
        """How the tube's cross-section at height z (tube frame, radius r) sits in the jaws of a hand at T_tcp: distance
        of the tube axis from the pad centre [m], the section's Z span vs the pad's (margins to the pad's back / tip
        edge), and whether every point of the section lies on the pad (projection on the pad plane)."""
        T = np.linalg.inv(T_tcp) @ T_vial
        c, u = (T @ np.array([0, 0, z, 1.0]))[:3], T[:3, 2]
        pc = np.array([0.0, 0.0, self.depth])
        d = (c - pc) - ((c - pc) @ u) * u
        e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        th = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        P = c + r * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))
        A, B, C = (self.pad["tris"][:, i][None] for i in range(3))
        q = P[:, None, 1:]

        def side(a, b):
            return (b[..., 0] - a[..., 0]) * (q[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (q[..., 0] - a[..., 0])
        s1, s2, s3 = side(A, B), side(B, C), side(C, A)
        on = (((s1 >= -1e-9) & (s2 >= -1e-9) & (s3 >= -1e-9)) | ((s1 <= 1e-9) & (s2 <= 1e-9) & (s3 <= 1e-9))).any(1)
        lo, hi = self.pad["z"]
        return dict(axis_from_pad_centre_mm=round(float(np.linalg.norm(d)) * 1000, 1),
                    axis_depth_mm=round(float(c[2]) * 1000, 1), pad_mid_mm=round(self.depth * 1000, 1),
                    back_margin_mm=round((P[:, 2].min() - lo) * 1000, 1), tip_margin_mm=round((hi - P[:, 2].max()) * 1000, 1),
                    section_on_pad=bool(on.all()), section_on_pad_frac=round(float(on.mean()), 3), diameter_mm=round(2000 * r, 1))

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
        """Side grasps of the cap whose whole cross-section (35 mm circle) lies on the pads with >= 0.5 mm to spare (the
        executed TCP lands within ~0.5 mm of the goal). The pad tapers from 33 mm wide at its back to 20 mm at the tip,
        so a pitched approach (the cap's circle projects as a tilted segment on the pad) slides the cap along the pad's
        width (TCP Y) to where it fits best; 15 deg fits only exactly, 60 / 75 deg not at all."""
        h0 = heading(self.base["left"], T_vial[:2, 3])
        out = []
        for t, p in itertools.product(self.TURNS, self.LEFT_PITCH):
            T0 = self.side_grasp(T_vial, self.cap_z, h0 + t, p)
            best = None
            for dy in sorted(np.arange(-0.003, 0.00301, 0.0005), key=abs):
                T_g = T0.copy()
                T_g[:3, 3] -= T0[:3, 1] * dy
                e = next((e for e in (0.0015, 0.001, 0.0005)
                          if self.grasp_fit(T_g, T_vial, self.cap_z, self.r_cap + e)["section_on_pad"]), None)
                if e is not None and (best is None or e > best[0]):
                    best = (e, dy, T_g)
            if best:
                out.append((f"cap_h{t:+d}_p{p}" + (f"_y{best[1] * 1000:+.1f}" if best[1] else ""), best[2]))
        return out

    def handover_poses(self, T_vial, T_vial_tcp, centre, turns=HANDOVER_TURNS, tilts=HANDOVER_TILT):
        """Tube held by the left hand as T_vial_tcp (left TCP in the tube frame), centre at `centre`: upright and turned
        about its axis so the left approach heading is the base -> centre direction + turn, then tilted about
        k = axis x left jaw through the centre. -> [(turn, tilt, T_vial_new, T_left_tcp)]."""
        T_tcp0 = T_vial @ T_vial_tcp
        h_now = math.degrees(math.atan2(T_tcp0[1, 2], T_tcp0[0, 2]))
        h0 = heading(self.base["left"], centre[:2])
        c = np.asarray(centre, float)
        out = []
        for t in turns:
            R_up = Rz(math.radians(h0 + t - h_now))[:3, :3] @ T_vial[:3, :3]
            T_up = pp.pose_matrix(c - R_up @ np.array([0, 0, self.L / 2]), R_up)
            jaw = (T_up @ T_vial_tcp)[:3, 0]
            k = np.cross(T_up[:3, 2], jaw)
            k /= np.linalg.norm(k)
            for tilt in tilts:
                R = rot_axis(k, math.radians(tilt))
                Tv = pp.pose_matrix(c + R @ (T_up[:3, 3] - c), R @ T_up[:3, :3])
                out.append((t, tilt, Tv, Tv @ T_vial_tcp))
        return out

    def body_grasps(self, T_vial, arm="right"):
        """Perpendicular grasps of the body: the axis at the pad centre (self.depth past the TCP) at the heights body_z, approach
        perpendicular to the axis (12 directions around it, the BODY_PHI closest to the arm's natural reach first, none pointing up), jaws
        perpendicular to both (either sign: the 180-deg twin is another wrist branch)."""
        sh = np.append(self.base[arm], 0.25)                      # roughly the shoulder
        out = []
        for z in self.body_z:
            p = (T_vial @ np.array([0, 0, z, 1.0]))[:3]
            nat = p - sh
            nat[2] -= 0.6 * np.linalg.norm(nat[:2])                # reach out and ~30 deg down
            nat /= np.linalg.norm(nat)
            cands = []
            for k in range(12):
                f = math.radians(30 * k)
                a = T_vial[:3, :3] @ np.array([math.cos(f), math.sin(f), 0.0])
                if a[2] > 0.3:
                    continue
                cands.append((-float(a @ nat), 30 * k, a))
            for _, f, a in sorted(cands)[:self.BODY_PHI]:
                for s in (1, -1):
                    jaw = s * np.cross(T_vial[:3, 2], a)
                    out.append((f"body_z{z * 100:.1f}_phi{f}_s{s:+d}",
                                pp.pose_matrix(p - a * self.depth, pp.approach_R(a, jaw))))
        return out

    def lying_places(self, T_dish, T_tcp_v, clear, arm):
        """Tube held as T_tcp_v (tube in the TCP frame) laid on the dish: centre over the dish centre, axis horizontal
        along PLACE_PSI (dish frame), lowest point (cap rim) `clear` over the floor; the hand rolled about the tube axis in
        PLACE_ROLL steps, keeping its approach within PLACE_APPROACH_MAX of straight down; order: approach tilt in 20-deg
        bands (low first; sim: only <= 20 deg reaches a near dish), then PLACE_PSI. -> [(label, T_vial_place, T_tcp)]."""
        R_tv, t_tv = T_tcp_v[:3, :3], T_tcp_v[:3, 3]
        u = R_tv[:, 2]                                    # tube axis in the TCP frame
        ctr = (T_dish @ np.array([0, 0, self.dish_floor + self.r_cap + clear, 1.0]))[:3]
        yaw = math.atan2(T_dish[1, 0], T_dish[0, 0])
        out = []
        for i, psi in enumerate(self.PLACE_PSI):
            w = np.array([math.cos(yaw + math.radians(psi)), math.sin(yaw + math.radians(psi)), 0.0])
            R0 = rot_between(u, w)                        # TCP rotation taking the tube axis to w
            cands = []
            for k in range(int(360 / self.PLACE_ROLL)):
                R = rot_axis(w, math.radians(k * self.PLACE_ROLL)) @ R0
                tilt = math.degrees(math.acos(float(np.clip(-R[2, 2], -1, 1))))
                if tilt <= self.PLACE_APPROACH_MAX:
                    cands.append((tilt, k * self.PLACE_ROLL, R))
            for tilt, roll, R in cands:
                p = ctr - R @ (t_tv + R_tv @ np.array([0, 0, self.L / 2]))
                T_tcp = pp.pose_matrix(p, R)
                out.append(((int(tilt // 20), i, tilt), f"psi{psi:+d}_roll{roll}_app{tilt:.0f}", T_tcp @ T_tcp_v, T_tcp))
        return [o[1:] for o in sorted(out, key=lambda o: o[0])]


def rot_axis(k, a):
    """Rotation matrix of angle a about the unit axis k (Rodrigues)."""
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def rot_between(u, w):
    """Smallest rotation taking unit vector u to unit vector w."""
    u, w = np.asarray(u, float) / np.linalg.norm(u), np.asarray(w, float) / np.linalg.norm(w)
    v, c = np.cross(u, w), float(u @ w)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        return rot_axis(p, math.pi)
    return rot_axis(v, math.atan2(np.linalg.norm(v), c))


def rot_angle(Ra, Rb):
    """Angle [deg] of the rotation between two rotation matrices."""
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def tilt_from_horizontal(T):
    """Angle [deg] between a tube's axis (its z) and the horizontal plane."""
    return abs(math.degrees(math.asin(float(np.clip(T[2, 2], -1, 1)))))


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

    def grip(self, arm, w, speed=None, settle=0.0, effort=None):
        """Direct gripper command, then 1 s of robot time (+ travel at speed + settle) before the opening is read."""
        t = 1.0 + (abs(w - self.jaw(arm)) / speed if speed else 0.0) + settle
        self.rig.gripper(arm, w, speed=speed, wait=False, effort=effort)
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
            rig.set_jaws("left", g.on_cap)                 # the grasp with the jaws closed on the cap
            rig.allow(vial, hand)
            q_g = self.solve("left", T_g, (None, pk.HOME))
            rig.set_jaws("left", g.open_cap)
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
            rig.set_jaws("left", g.on_cap)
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
                       T_v_lift=T_l @ T_tcp_v, fit=g.grasp_fit(T_g, T_v, g.cap_z, g.r_cap))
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
            for _, _, T_g in g.lying_places(np.array(d["T_obj"]), T_tcp_v, max(g.PLACE_CLEAR), arm)[:48]:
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
        # handover poses ordered by how far the left hand turns from the lift end (30-deg bands, then task order): a big
        # reorientation in the OMPL rendezvous swung the tube in the cap pinch (sim 2026-11-06: elevation 76 -> 48 -> 83 ->
        # 25 deg, the right fingers then missed it)
        R_lift = (T_v0 @ T_vt)[:3, :3]
        cands = [(xyz,) + c for xyz in g.HANDOVER for c in g.handover_poses(T_v0, T_vt, xyz)]
        cands = [c for _, c in sorted(enumerate(cands), key=lambda ic: (int(rot_angle(R_lift, ic[1][4][:3, :3]) // 30), ic[0]))]
        for xyz, turn, tilt, T_vh, T_gL in cands:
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
                    rig.set_jaws("right", g.on_body)        # the grasp with the jaws closed on the body
                    q_r = self.solve("right", T_gR, (None,) if q_ok is None else (q_ok, None), timeout=None)
                    rig.set_jaws("right", OPEN_W)
                    q_rp = None if q_r is None else self.solve("right", g.back(T_gR, g.PRE), (q_r, q_r))
                    if q_rp is not None:
                        q_ok = q_r
                    rig.allow(vial, hR, False)
                    # the lying place rolls the tube about its axis and lays it either way round: only the grasp
                    # height matters. pick_ik is random: a key is dropped after 3 misses, kept after one hit
                    key = label.split("_phi")[0]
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
                    rig.set_jaws("right", g.on_body)
                    rig.detach(vial, "left", remove=False)
                    T_gR_end = T_of(rig.fk("right", q_rg))
                    T_tcpR_v = np.linalg.inv(T_gR_end) @ T_vh
                    rig.attach(vial, "right", meshes=self.held_meshes(T_tcpR_v))
                    rig.allow(vial, hL + hR)
                    rig.set_jaws("left", g.release_cap)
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
                            yield dict(xyz=xyz, turn=turn, tilt=tilt, right_grasp=label, meet=meet, approach=app, retreat=ret,
                                       left_home=home, T_tcpR_v=T_tcpR_v, T_vh=T_vh, tried=tried,
                                       fit=g.grasp_fit(T_gR_end, T_vh, float(label.split("_z")[1].split("_")[0]) / 100,
                                                       g.r_body))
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
                    rig.set_jaws("left", g.on_cap)
                    self.plan_state(left=q_l, right=q_r0)
        if not stats.get("found"):
            raise NoPlan(f"handover: no feasible rendezvous ({tried} handover poses with both IKs, rendezvous / approach / "
                         "retreat plans failed)")

    def plan_place(self, arm, vial, T_tcp_v, dishes, t_end):
        """C: tube held by arm (T_tcp_v = tube in the TCP frame), from the scene's current state: OMPL carry to 8 cm above
        a lying place on a dish (first of dishes that plans; VialGeometry.lying_places), Pilz LIN down, release, Pilz LIN
        retreat, OMPL home."""
        rig, g = self.rig, self.g
        hand = rig.hand_links(arm)
        q0 = rig.scene_q(arm)
        why = []
        for d, clear in itertools.product(dishes, g.PLACE_CLEAR):
            for turn, T_vp, T_g in g.lying_places(np.array(d["T_obj"]), T_tcp_v, clear, arm):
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

    def probe(self, rec, tag, on=False):
        if PROBE or on:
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
        """Play the plan; returns an outcome string. A robot with hold_on_failure (real rig): a failed check stops here,
        holding (no gripper open, no homing)."""
        moves, jaws = rec.setdefault("moves", []), rec.setdefault("jaws", {})
        hold = getattr(self.robot, "hold_on_failure", False)

        def stop(outcome):
            if hold:
                self.say(f"STOP, holding in place: {outcome}")
                return f"{outcome} (holding)"
            self.go_home(moves)
            return outcome
        pick, hand, place = p["pick"], p["handover"], p["place"]
        arm = "right" if hand else "left"
        self.grip("left", self.g.open_cap)
        self.run_traj("left_to_pregrasp", *pick["to_pre"], moves)
        self.run_traj("left_approach", *pick["approach"], moves)
        jaws["left_closed"] = round(self.grip("left", 0.0, speed=CLOSE_SPEED, effort=GRIP_EFFORT), 4)
        self.probe(rec, "left_grasp", GRASP_FRAMES)
        if jaws["left_closed"] < HOLD_MIN["cap"]:
            self.say(f"left jaws closed to {jaws['left_closed'] * 1000:.1f} mm: cap missed")
            if hold:
                return stop("grasp failed (empty jaws)")
            self.grip("left", self.g.open_cap)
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
            return stop("dropped during lift")
        if hand:
            self.grip("right", OPEN_W)
            self.run_traj("both_rendezvous", *hand["meet"], moves)
            self.robot.sleep(SETTLE_S)              # let the tube stop swinging in the cap pinch
            if self.jaw("left") < HOLD_MIN["cap"]:
                return stop("dropped during carry")
            self.run_traj("right_approach", *hand["approach"], moves)
            jaws["right_closed"] = round(self.grip("right", 0.0, speed=CLOSE_SPEED, effort=GRIP_EFFORT), 4)
            self.probe(rec, "right_grasp", GRASP_FRAMES)
            if jaws["right_closed"] < HOLD_MIN["body"]:
                self.say(f"right jaws closed to {jaws['right_closed'] * 1000:.1f} mm: handover grasp missed")
                return stop("handover failed (right jaws empty)")
            jaws["left_released"] = round(self.grip("left", self.g.release_cap, settle=0.5), 4)
            self.run_traj("left_retreat", *hand["retreat"], moves)
            self.run_traj("left_home", *hand["left_home"], moves)
            self.probe(rec, "after_handover")
            self.grip("left", 0.0)
            jaws["right_after_handover"] = round(self.jaw("right"), 4)
            if jaws["right_after_handover"] < HOLD_MIN["body"]:
                return stop("dropped during handover")
        self.run_traj(f"{arm}_carry", *place["carry"], moves)
        jaws[f"{arm}_at_dish"] = round(self.jaw(arm), 4)
        if jaws[f"{arm}_at_dish"] < HOLD_MIN["body" if hand else "cap"]:
            return stop("dropped during carry")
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
        """Pick one tube (selector: name / slot / "next") and lay it flat in a free dish (name / "next"); verify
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
                               place=p["place"]["turn"],
                               handover=None if not p["handover"] else dict(
                                   xyz=p["handover"]["xyz"], turn=p["handover"]["turn"], tilt=p["handover"]["tilt"],
                                   right_grasp=p["handover"]["right_grasp"], candidates_tried=p["handover"]["tried"]),
                               handover_failure=p["pick"].get("handover_failure"))
            self.say(f"plan ({p['plan_s']} s): {vial['name']} -> {target}, cap grasp {p['pick']['label']}, "
                     + (f"handover at {p['handover']['xyz']} tilt {p['handover']['tilt']} ({p['handover']['right_grasp']}), "
                        f"place {p['place']['turn']}" if p["handover"]
                        else "direct place by the left arm"))
            rec["plan"]["moves"] = plan_summary(p)
            # where the tube sits in the jaws, from the plan (perceived tube, planned TCP at the end of each approach)
            rec["plan"]["grasp_fit"] = dict(cap=p["pick"]["fit"], handover=p["handover"] and p["handover"]["fit"],
                                            cap_tcp=pose7(p["pick"]["T_g"]), cap_tube=pose7(np.array(vial["T_obj"])))
            self.say(f"grasp fit (plan): {rec['plan']['grasp_fit']['cap']} | {rec['plan']['grasp_fit']['handover']}")
            self.say("plan moves: " + "; ".join(f"{m['move']} {m['duration_s']} s peak {m['peak_rad_s']} margin {m['min_margin_rad']}"
                                                 for m in rec["plan"]["moves"]))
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
            if outcome == "released in the dish" or not outcome.startswith("grasp failed") or "(holding)" in outcome:
                break
        verified = None
        if outcome == "released in the dish":
            k += 1
            try:
                r, info = self.perceive(os.path.join(self.out, f"cap{k}"))
                last = r
                inside = [v["name"] for v in r["vials"] if v["dish"] == target and v.get("lying")]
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


def plan_summary(p):
    """Per planned move in execution order: duration, peak joint speed (finite differences and MoveIt's velocities),
    smallest distance of any point to a URDF joint limit."""
    from planning.piperx_moveit.api import traj_points
    lim = pk.Rig().joints
    pick, hand, place = p["pick"], p["handover"], p["place"]
    arm = "right" if hand else "left"
    seq = [("left_to_pregrasp", pick["to_pre"]), ("left_approach", pick["approach"]), ("left_lift", pick["lift"])]
    if hand:
        seq += [("both_rendezvous", hand["meet"]), ("right_approach", hand["approach"]), ("left_retreat", hand["retreat"]),
                ("left_home", hand["left_home"])]
    seq += [(f"{arm}_carry", place["carry"]), (f"{arm}_down", place["down"]), (f"{arm}_retreat", place["retreat"]),
            (f"{arm}_home", place["home"])]
    out = []
    for name, (traj, _) in seq:
        names, t, q, qd = traj_points(traj)
        fd = np.abs(np.diff(q, axis=0)) / np.maximum(np.diff(t), 1e-9)[:, None]
        lo = np.array([lim[n]["lower"] for n in names])
        hi = np.array([lim[n]["upper"] for n in names])
        m = np.minimum(q - lo, hi - q)
        j = int(np.argmin(m.min(0)))
        out.append(dict(move=name, joints=f"{names[0].split('_')[0]}{'+' if len(names) > 6 else ''}", points=len(t),
                        duration_s=round(float(t[-1]), 2), peak_rad_s=round(float(max(fd.max(), np.abs(qd).max())), 4),
                        min_margin_rad=round(float(m.min()), 4), min_margin_joint=names[j]))
    return out


def summarize(r):
    """What a planner needs from a vial perception result."""
    return dict(vials=[dict(name=v["name"], location=v["location"], slot=v["slot"], dish=v["dish"], pose=v["pose"],
                            lying=v.get("lying"), tilt_deg=v.get("tilt_deg")) for v in r["vials"]],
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
