#!/usr/bin/env python3
"""Grasp + drop planning for the table-cleaning scene (numpy only; no Gazebo, no sim state).

Task 4's Planner (moved here from scripts/table_clean_gt.py unchanged, except that the
object / bin poses and the current joints are arguments): grasp candidates from the known
object models, numeric IK (scripts/piperx_ik.py), scripted pre-grasp / approach / lift /
transit / drop paths with simple clearance checks against the bin, the floor and the other
objects. Task 4 feeds it sim ground-truth poses; task 7 (scripts/table_clean_loop.py) feeds it
the perception estimates (perception/autodemo_perception/grasp_pose.py).

    plan = Planner(say=print)
    p = plan.plan_object("plate", T_obj, T_bin, {"bowl": T_bowl}, q_now)
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piperx_kin as pk  # noqa: E402
from piperx_ik import ArmKin, approach_R, joint_path, pose_matrix, rot_err  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM = "right"
ORDER = ("plate", "bowl")
# jaw opening for the approach [m]: small for the plate (fingers go between its walls; a hand
# tilted to a rim wall would put its outer finger (w/2 + finger) * sin(13 deg) lower)
OPEN_W = {"plate": 0.04, "bowl": 0.07, "cup": 0.04}
# bowl / cup rim pinch: fingertips this far below the lip (task S: the cup like the bowl, one finger inside;
# 0.04 m of jaw opening leaves ~2 cm per side to the 3 mm wall, well inside the 0.1 m stroke)
RIM_GRASP_DEPTH = {"bowl": 0.04, "cup": 0.035}
PLATE_TIP_CLEAR = 0.002         # fingertips this far above the plate floor: pads cover both divider bands
TIP = 0.018                     # fingertips are 1.8 cm beyond the TCP (URDF: tcp 0.12, tips 0.138)
APPROACH_SPEED = float(os.environ.get("T4_APPROACH_SPEED", 0.04))   # m/s, last 8 cm
LIFT_SPEED = float(os.environ.get("T4_LIFT_SPEED", 0.05))
TRANSIT_SPEED = float(os.environ.get("T4_TRANSIT_SPEED", 0.10))
JOINT_VMAX = 0.8                # rad/s for free joint moves
PRE = 0.08                      # pre-grasp retreat along the approach axis [m]
CARRY_BIN_CLEAR = 0.008         # carried object vs the bin's outside [m]
# lift variants when the straight lift is blocked (object beside the bin, task 7b): first slide the held
# object this far horizontally away from the bin, rising SLIDE_RISE (the bin wall flares out ~1 cm per
# 10 cm of height, so a shallow diagonal still opens the gap), then straight up
SLIDE_DIST = (0.04, 0.06, 0.08)
SLIDE_RISE = 0.01
# a carry left to MoveIt starts at the lift's end: the loop's attached swing-envelope box (+1 cm) must not
# touch its (untapered, lip-sized) bin walls there (seed 304: start state in collision, plate 7 mm above the rim)
PLANNED_START_CLEAR = 0.02
GRASP_BUDGET_S = float(os.environ.get("T4_GRASP_BUDGET_S", 30.0))   # drop search per grasp candidate (a failing one took 105 s)
LIGHTBOX = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}   # inner faces (generated)
TABLE_Z = pk.GEOMETRY["bowl_table_z"]       # lightbox floor top: floor clearances below are above it
SEEDS = [pk.HOME, [0.3, 2.0, -0.9, 0.5, 0.0, -1.3], [0.9, 1.9, -0.5, 0.1, 0.2, -0.7],
         [1.27, 2.4, -1.8, 0.9, 0.4, -0.3], [-0.3, 1.9, -2.1, 1.45, -0.1, 1.3],
         [-0.2, 1.75, -1.9, 1.0, -0.1, -0.15], [0, 1.6, -1.4, 1.5, 0, 0]]


class GraspBudget(Exception):
    """One grasp candidate used up GRASP_BUDGET_S: try the next one."""


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_obj_vertices(path):
    with open(path) as f:
        return np.array([[float(v) for v in ln.split()[1:4]] for ln in f if ln.startswith("v ")])


class ObjModel:
    def __init__(self, name):
        d = os.path.join(ROOT, "object_models", name)
        with open(os.path.join(d, "model.json")) as f:
            self.meta = json.load(f)
        self.name = name
        pts = np.vstack([load_obj_vertices(os.path.join(d, c)) for c in self.meta["collision"]])
        # hull vertices, thinned: enough for clearance tests
        self.pts = pts[:: max(1, len(pts) // 400)]

    def world_pts(self, T):
        return self.pts @ T[:3, :3].T + T[:3, 3]


def T_xyz_yaw(x, y, z, yaw):
    return pose_matrix([x, y, z], pk.axis_angle([0, 0, 1], yaw)[:3, :3])


class Planner:
    """Waypoints + IK + simple clearance checks (no collision planner)."""

    def __init__(self, say=print):
        self.say = say
        self.hinge_safe = True          # drop tilt of a centre-held object along the jaw axis only (find_drop)
        self.deadline = None            # optional wall-clock budget (time.time() value) for plan_object
        self._planned = None
        self.grasp_deadline = None      # per grasp candidate (GRASP_BUDGET_S), set by plan_object
        # task 7b (closed loop, MoveIt plans the free moves): accept a grasp whose scripted pre-grasp move or
        # carry transit is blocked when the end states are clear (to_pre / transit None, caller plans them)
        self.planned_moves = False
        self.rig = pk.Rig()
        self.kin = ArmKin(self.rig, ARM)
        self.models = {n: ObjModel(n) for n in ("plate", "bowl", "cup", "bin")}
        self.bin_meta = self.models["bin"].meta

    # --- geometry ---------------------------------------------------------
    def arm_points(self, q, grip=0.07):
        """Points along the arm (link origins, midpoints) and the fingertips."""
        T, P, _ = self.kin.chain(q)
        P = P + [T[:3, 3]]
        pts = []
        for a, b in zip(P[:-1], P[1:]):
            pts += [a + (b - a) * s for s in (0.0, 0.25, 0.5, 0.75)]
        R, p = T[:3, :3], T[:3, 3]
        for side in (-1, 1):
            for dz in (-0.06, -0.03, 0.0, TIP):     # along each finger, up to its tip
                pts.append(p + R[:, 2] * dz + R[:, 0] * side * (grip / 2 + 0.01))
        return np.array(pts), np.array(pts[-8:])

    def in_bin_box(self, pts, T_bin, margin):
        """Points within margin of the bin's outside: its tapered wall (outer_foot at the floor -> lip size
        at the rim; the bin is 2.8 cm narrower per side at the floor than at the lip, a plain box made a plate
        lying 6 mm outside the lip footprint 'collide' before it was lifted, task 7)."""
        m = self.bin_meta
        Pl = (pts - T_bin[:3, 3]) @ T_bin[:3, :3]
        f = np.clip(Pl[:, 2] / m["rim_height"], 0.0, 1.0)
        hx = m["outer_foot"][0] / 2 + (m["size"][0] - m["outer_foot"][0]) / 2 * f + margin
        hy = m["outer_foot"][1] / 2 + (m["size"][1] - m["outer_foot"][1]) / 2 * f + margin
        return (np.abs(Pl[:, 0]) < hx) & (np.abs(Pl[:, 1]) < hy) & (Pl[:, 2] < m["rim_height"] + margin)

    def bin_clearance(self, pts, T_bin):
        """Smallest (box-norm) distance of pts to the bin's tapered outside, negative inside (the
        signed version of in_bin_box: in_bin_box(pts, T, m) == bin_clearance(pts, T) < m per point)."""
        m = self.bin_meta
        Pl = (pts - T_bin[:3, 3]) @ T_bin[:3, :3]
        f = np.clip(Pl[:, 2] / m["rim_height"], 0.0, 1.0)
        hx = m["outer_foot"][0] / 2 + (m["size"][0] - m["outer_foot"][0]) / 2 * f
        hy = m["outer_foot"][1] / 2 + (m["size"][1] - m["outer_foot"][1]) / 2 * f
        d = np.maximum(np.maximum(np.abs(Pl[:, 0]) - hx, np.abs(Pl[:, 1]) - hy), Pl[:, 2] - m["rim_height"])
        return float(d.min())

    def over_opening(self, pts, T_bin, margin=0.015):
        """Points inside the bin's inner opening footprint (shrunk by margin)."""
        m = self.bin_meta
        Pl = (pts - T_bin[:3, 3]) @ T_bin[:3, :3]
        hx, hy = m["inner_top"][0] / 2 - margin, m["inner_top"][1] / 2 - margin
        return (np.abs(Pl[:, 0]) < hx) & (np.abs(Pl[:, 1]) < hy)

    def path_problems(self, qs, T_bin, others, carried=None, grip=0.07, skip_tail=0, floor=0.012):
        """Clearance along a joint path: arm (and carried object) vs bin box, floor and the
        other objects' boxes. carried = (name, T_tcp_obj)."""
        probs = []
        n = len(qs)
        for k in range(0, n, max(1, n // 40)):
            if k >= n - skip_tail:
                break
            pts, tips = self.arm_points(qs[k], grip)
            if self.in_bin_box(pts, T_bin, 0.02).any():
                probs.append(f"arm in bin at sample {k}")
            if (pts[:, 2] < TABLE_Z + floor).any():
                probs.append(f"arm below floor clearance at sample {k}")
            for nm, T in others.items():
                lo, hi = self.obj_box(nm, T)
                inside = np.all((pts > lo - 0.01) & (pts < hi + 0.01), axis=1)
                if inside.any():
                    probs.append(f"arm in {nm} at sample {k}")
            if carried:
                P = self.models[carried[0]].world_pts(self.kin.fk(qs[k]) @ carried[1])
                c = self.bin_clearance(P, T_bin)
                # an object resting (as perceived) closer than the margin to the bin may move off as long
                # as its clearance never shrinks (task 7b: plate 2 mm from the bin, under the lip's flare)
                if k == 0:
                    escaping, c_best = c < CARRY_BIN_CLEAR, c
                elif escaping and c >= CARRY_BIN_CLEAR:
                    escaping = False
                if c < CARRY_BIN_CLEAR and not (escaping and c >= c_best - 0.0005):
                    probs.append(f"{carried[0]} hits the bin at sample {k}")
                c_best = max(c_best, c)
                if (P[:, 2] < TABLE_Z - 0.002).any():
                    probs.append(f"{carried[0]} drags on the floor at sample {k}")
            if probs:
                break
        return probs

    def check_budget(self):
        if self.deadline is not None and time.time() > self.deadline:
            raise RuntimeError("planning time budget exceeded")
        if self.grasp_deadline is not None and time.time() > self.grasp_deadline:
            raise GraspBudget()

    def obj_box(self, name, T):
        P = self.models[name].world_pts(T)
        return P.min(axis=0), P.max(axis=0)

    # --- grasps -----------------------------------------------------------
    def rim_grasps(self, name, T_obj):
        """Candidate TCP grasp poses (world), front-most first. Each: (label, T_tcp)."""
        m = self.models[name].meta
        out = []
        if name == "plate":
            L, W, H = m["size"]
            d, t = m["foot_inset"], m["wall"]
            h_tip = m["floor"] + PLATE_TIP_CLEAR
            # edges: outward normal n (local), along-edge axis e, half lengths; the long
            # divider meets the +y edge at x = 0: grasp beside it there
            edges = [((0, -1, 0), (1, 0, 0), W / 2, [0.0, 0.04, -0.04]),
                     ((0, 1, 0), (1, 0, 0), W / 2, [0.04, -0.04]),
                     ((-1, 0, 0), (0, 1, 0), L / 2, [0.0, 0.03, -0.03]),
                     ((1, 0, 0), (0, 1, 0), L / 2, [0.0, 0.03, -0.03])]
            # first choice: the long divider (vertical, through the middle, so the plate
            # hangs level and the moment on the jaws is small), beside the T-junction at x = 0
            dv = m["dividers"]["long"]
            for xo in (0.02, -0.02, 0.04, -0.04, 0.07, -0.07):
                out.append((f"divider{xo:+.2f}", np.array([xo, dv["y"], h_tip]), np.array([0, 0, -1.0]),
                            np.array([0, 1.0, 0])))
            for n, e, half, offs in edges:
                n, e = np.array(n, float), np.array(e, float)
                for off in offs:
                    # wall mid-surface: from the foot (inset d) to the top edge (inset 0)
                    foot = n * (half - d - t / 2) + e * off
                    top = n * (half - t / 2) + e * off + np.array([0, 0, H])
                    # approach parallel to the 13-deg wall so the pads lie flat on it: a vertical
                    # hand only touches the wall's top (outside) and foot (inside) and the plate
                    # rolls out between those two lines (56 deg in the hand, dropped; T4 dev runs)
                    app = (foot - top) / np.linalg.norm(foot - top)
                    tip = top + app * (H - h_tip) / (-app[2])
                    out.append((f"edge{tuple(int(v) for v in n)}{off:+.2f}", tip, app, n))
        else:   # bowl / cup: rim points around the circumference
            Rt, Rb, H = m["rim_outer_radius"], m["foot_radius"], m["depth"]
            t = m["wall"]
            h_tip = H - RIM_GRASP_DEPTH[name]
            for az in range(0, 360, 15):
                a = math.radians(az)
                n = np.array([math.cos(a), math.sin(a), 0.0])
                top = n * (Rt - t / 2) + np.array([0, 0, H])
                foot = n * (Rb - t / 2)
                app = (foot - top) / np.linalg.norm(foot - top)
                tip = top + app * (H - h_tip) / (-app[2])
                out.append((f"az{az}", tip, app, n))
        res = []
        for label, tip, app, n in out:
            R_l = approach_R(app, n)              # jaws close along the wall normal
            T_l = pose_matrix(tip - app * TIP, R_l)
            T_w = T_obj @ T_l
            n_w = T_obj[:3, :3] @ n
            res.append((label, T_w, n_w))
        # dividers first, then rims facing the robot (outward normal toward -x)
        res.sort(key=lambda r: (not r[0].startswith("divider"), r[2][0]))
        return res

    def tilt_tool(self, T, pitch_deg, heading):
        """Same TCP position, approach re-pitched to pitch_deg below horizontal along heading
        [rad] (minimal rotation, so the object turns with the hand about a horizontal axis)."""
        z = T[:3, 2]
        h = heading
        p = math.radians(pitch_deg)
        z_new = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), -math.sin(p)])
        axis = np.cross(z, z_new)
        s = np.linalg.norm(axis)
        if s < 1e-9:
            return T.copy()
        ang = math.atan2(s, z @ z_new)
        R = pk.axis_angle(axis / s, ang)[:3, :3] @ T[:3, :3]
        return pose_matrix(T[:3, 3], R)

    def ik(self, T, seed):
        q = self.kin.ik(T, seed)
        if q is None:
            q = self.kin.ik_multi(T, [seed] + [np.array(s) for s in SEEDS])
        return q

    def plan_object(self, name, T_obj, T_bin, others, q_now, exclude=()):
        """Full scripted plan for one object (poses 4x4 world, others = {name: T} obstacles,
        q_now = current arm joints, exclude = grasp labels not to use): dict of steps, or raises
        RuntimeError. With planned_moves, a grasp whose scripted move to the pre-grasp is blocked is
        still returned (to_pre None) when the pre-grasp state itself is clear: the caller plans that move."""
        rim_z = T_bin[2, 3] + self.bin_meta["rim_height"]
        tried = []
        for label, T_g, n_w in self.rim_grasps(name, T_obj):
            if label in exclude:
                tried.append(f"{label}: excluded")
                continue
            self.grasp_deadline = None
            self.check_budget()
            self.grasp_deadline = time.time() + GRASP_BUDGET_S
            q_g = self.ik(T_g, q_now)
            if q_g is None:
                tried.append(f"{label}: no IK")
                continue
            T_g = self.kin.fk(q_g)          # the IK may have chosen the 180-deg-flipped twin
            T_pre = T_g.copy()
            T_pre[:3, 3] -= T_g[:3, 2] * PRE
            q_pre = self.kin.ik(T_pre, q_g)
            if q_pre is None:
                tried.append(f"{label}: no pre-grasp IK")
                continue
            approach = self.kin.cartesian_path(q_pre, T_g, speed=APPROACH_SPEED)
            if approach is None:
                tried.append(f"{label}: approach line not feasible")
                continue
            # joint move to the pre-grasp, directly or via a point 15 cm above it
            to_pre, p = None, ["no path"]
            T_hi = T_pre.copy()
            T_hi[2, 3] += 0.15
            q_hi = self.kin.ik(T_hi, q_pre)
            for via in ([], [q_hi] if q_hi is not None else None):
                if via is None:
                    continue
                ts, qs, q = [0.0], [q_now], q_now
                for goal in via + [q_pre]:
                    seg = joint_path(q, goal, vmax=JOINT_VMAX)
                    ts += list(seg[0][1:] + ts[-1])
                    qs += list(seg[1][1:])
                    q = goal
                p = self.path_problems(np.array(qs), T_bin, {name: T_obj, **others})
                if not p:
                    to_pre = (np.array(ts), np.array(qs))
                    break
            pre_why = p[0] if to_pre is None else ""
            if to_pre is None:
                p_state = self.path_problems(np.array([q_pre]), T_bin, {name: T_obj, **others})
                if not self.planned_moves or p_state:
                    tried.append(f"{label}: move to pre-grasp: {p[0]}")
                    continue
            p = self.path_problems(approach[1], T_bin, others, grip=OPEN_W[name], floor=0.0)
            if p:
                tried.append(f"{label}: approach: {p[0]}")
                continue
            T_to = np.linalg.inv(T_g) @ T_obj          # object in the TCP frame (rigid carry)
            try:
                drop = self.find_drop(name, T_g, q_g, T_to, T_bin, rim_z, others)
            except GraspBudget:
                drop, self.last_why = None, f"grasp budget {GRASP_BUDGET_S:.0f} s exceeded"
            if drop is None:
                tried.append(f"{label}: no drop pose / transit ({self.last_why})")
                continue
            self.grasp_deadline = None
            if tried:
                self.say(f"{name}: skipped " + "; ".join(tried))
            if to_pre is None:
                self.say(f"{name}: scripted move to the pre-grasp blocked ({pre_why}): pre-grasp clear, to be planned")
            self.say(f"{name}: grasp {label} at {np.round(T_g[:3, 3], 3).tolist()} "
                    f"(approach {np.round(T_g[:3, 2], 2).tolist()}), drop {drop['desc']}")
            return dict(label=label, T_g=T_g, to_pre=to_pre, q_pre=q_pre, approach=approach, q_g=q_g,
                        T_to=T_to, **drop)
        raise RuntimeError(f"{name}: no feasible grasp: " + "; ".join(tried[:8]))

    def away_dirs(self, name, T_obj, T_bin):
        """Horizontal unit vectors leading the object away from the bin: from the bin centre, and along the
        outward normal of the bin wall the object is nearest to (differ when the bin is turned)."""
        c = self.models[name].world_pts(T_obj).mean(axis=0)
        out = []
        a = c[:2] - T_bin[:2, 3]
        out.append(a / max(np.linalg.norm(a), 1e-9))
        Pl = T_bin[:3, :3].T @ (c - T_bin[:3, 3])
        m = self.bin_meta
        ex, ey = abs(Pl[0]) - m["size"][0] / 2, abs(Pl[1]) - m["size"][1] / 2
        n = T_bin[:2, 0] * np.sign(Pl[0]) if ex > ey else T_bin[:2, 1] * np.sign(Pl[1])
        n = n / np.linalg.norm(n)
        if np.dot(n, out[0]) < 0.999:
            out.append(n)
        return out

    def lift_path(self, q_g, T_g, T_bin, key, dirs):
        """Lift (t, q) for a lift key (z, mode): mode 0 straight up, 1 up + 5 cm away from the bin,
        ("slide", i, d) d m along dirs[i] rising SLIDE_RISE, then straight up. None if IK fails."""
        z, mode = key
        T_lift = T_g.copy()
        T_lift[2, 3] = max(z, T_g[2, 3] + 0.06)
        if mode == 1:
            away = T_g[:2, 3] - T_bin[:2, 3]
            T_lift[:2, 3] += 0.05 * away / np.linalg.norm(away)
        if not isinstance(mode, tuple):
            return self.kin.cartesian_path(q_g, T_lift, speed=LIFT_SPEED)
        _, i, d = mode
        T_s = T_g.copy()
        T_s[:2, 3] += d * dirs[i]
        T_s[2, 3] += SLIDE_RISE
        s1 = self.kin.cartesian_path(q_g, T_s, speed=LIFT_SPEED)
        if s1 is None:
            return None
        T_lift[:2, 3] = T_s[:2, 3]
        s2 = self.kin.cartesian_path(s1[1][-1], T_lift, speed=LIFT_SPEED)
        if s2 is None:
            return None
        return np.concatenate([s1[0], s2[0][1:] + s1[0][-1]]), np.vstack([s1[1], s2[1][1:]])

    def find_drop(self, name, T_g, q_g, T_to, T_bin, rim_z, others):
        """Lift + transit + drop pose with the object predicted over the bin opening."""
        mdl = self.models[name]
        g_pitch = math.degrees(math.asin(-T_g[2, 2]))
        cx, cy = T_bin[0, 3], T_bin[1, 3]
        c_obj = T_g[:3, :3] @ T_to[:3, 3]          # object origin seen from the TCP (world axes)
        # tilt toward the object's side. A grasp near the centre (plate divider) tilts along the jaw
        # closing axis (+-30 deg): tilting ABOUT the closing axis turns the hand around the pinch's
        # hinge line and the plate swings in the jaws (task 7: it hung vertical and hit the bin wall)
        if np.hypot(c_obj[0], c_obj[1]) > 0.08:
            headings = [math.atan2(c_obj[1], c_obj[0])]
        elif not self.hinge_safe:
            headings = [0.0, -math.pi / 2, -math.pi / 4, math.pi / 2]     # task 4's original list
        else:
            h0 = math.atan2(T_g[1, 0], T_g[0, 0])
            headings = [(h0 + d + math.pi) % (2 * math.pi) - math.pi
                        for d in (0.0, math.pi, math.pi / 6, -math.pi / 6, math.pi + math.pi / 6, math.pi - math.pi / 6)]
        cands = []
        for z, heading in itertools.product((0.40, 0.44, 0.36, 0.48), headings):
            # 40 / 30: since task M (arms 11.5 cm lower) the tub drops are reachable only that flat (T3 scan)
            for pitch in sorted({round(g_pitch), 60, 50, 70, 40, 30}, key=lambda p: abs(p - g_pitch)):
                for dx in (-0.12, -0.08, -0.04, 0.0):
                    for dy in (0.0, 0.04, -0.04, 0.08):
                        T = self.tilt_tool(T_g, pitch, heading)
                        T[:3, 3] = (cx + dx, cy + dy, z)
                        P = mdl.world_pts(T @ T_to)
                        if not self.over_opening(P, T_bin).all() or P[:, 2].min() < rim_z + 0.03:
                            continue
                        c = P.mean(axis=0)
                        score = np.hypot(c[0] - cx, c[1] - cy) + 0.5 * (z - 0.36) + 0.002 * abs(pitch - 60)
                        cands.append((score + 0.01 * headings.index(heading), z, pitch, T))
        cands += self.rig_style_drops(mdl, T_g, T_to, T_bin, rim_z)
        cands.sort(key=lambda c: c[0])
        why = {}
        carried = (name, T_to)

        def bump(k):
            why[k] = why.get(k, 0) + 1
        lifts = {}
        # lift straight up (orientation kept), then over to the drop pose; an object standing right
        # beside the bin (task 7 jitter) is lifted up and 5 cm away from the bin instead, or first slid
        # away from the bin (centre-away / nearest-wall normal) and then lifted straight up (task 7b)
        dirs = self.away_dirs(name, T_g @ T_to, T_bin)
        passes = [[(0.15, 0), (0.22, 0), (0.30, 0), (0.10, 0), (0.22, 1), (0.30, 1)],
                  [(z, ("slide", i, d)) for z in (0.30, 0.26, 0.22) for d in SLIDE_DIST for i in range(len(dirs))]]
        # with planned_moves, _search_drop keeps the first drop with a clear lift + drop state but no clear
        # scripted transit in self._planned: used when nothing better is found within the grasp budget
        self._planned = None
        res = None
        for lift_keys in passes:        # slides only when no plain lift works (they cost time)
            # each pass gets half of the grasp's budget (the plain one must not starve the slides)
            end = self.grasp_deadline
            if end is not None:
                self.grasp_deadline = time.time() + GRASP_BUDGET_S / len(passes)
            try:
                res = self._search_drop(name, cands, lift_keys, lifts, dirs, q_g, T_g, T_to, T_bin, rim_z,
                                        others, carried, bump, mdl)
            except GraspBudget:
                bump("pass budget")
            self.grasp_deadline = end
            if res is not None:
                break
        planned, self._planned = self._planned, None
        if res is None:
            res = planned
        if res is not None:
            return res
        self.last_why = f"{len(cands)} candidates over the opening; rejected: {why}"
        return None

    def rig_style_drops(self, mdl, T_g, T_to, T_bin, rim_z):
        """Drop poses as the real rig's bowl carry (real_rig/rig_grasp/carry_plan.py, proven on the arm
        2026-11-04: tilt 40, yaw -45): the grasp orientation tilted phi about the hand's tangential axis
        (TCP y, so the jaw axis stays in the tilt plane: hinge-safe for a centre-held plate too; the
        direction that flattens the approach, both if equal) and turned about world z until the approach
        heads -15..-60 deg (the rig's bowl: -45, out from the right arm toward the tub), the object
        centred over the opening (+- a few cm), its lowest point 3-5 cm above the rim. Needed since task M:
        with the arms 11.5 cm lower, the tub (y -0.74) is reachable only with the approach ~20-35 deg below
        horizontal. Returned first, nearest the shoulder first (reach proxy: few of them have IK, the
        centre-held plate only at 60 deg): the other candidates all fail IK there and ate the grasp budget."""
        cx, cy = T_bin[0, 3], T_bin[1, 3]
        shoulder = self.kin.chain(np.array(pk.HOME))[1][1]
        out = []
        for phi, head in itertools.product((40, 50, 30, 60), (-45, -30, -60, -15)):
            Rs = []
            for a in (math.radians(phi), -math.radians(phi)):
                Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
                R = T_g[:3, :3] @ Ry
                # yaw about world z so that the approach heads `head` (world, deg): out from the arm toward the tub
                b = math.radians(head) - math.atan2(R[1, 2], R[0, 2])
                Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1.0]])
                Rs.append(Rz @ R)
            flat = min(-R[2, 2] for R in Rs)
            for R in Rs:
                if -R[2, 2] > flat + 0.03:
                    continue
                Q = mdl.world_pts(pose_matrix(np.zeros(3), R) @ T_to)      # object, TCP at the origin
                c = Q.mean(axis=0)
                for up, dx, dy in itertools.product((0.03, 0.05), (0.0, -0.04, -0.08, -0.12), (0.0, 0.02, 0.04, 0.06)):
                    T = pose_matrix(np.array([cx + dx - c[0], cy + dy - c[1], rim_z + up - Q[:, 2].min()]), R)
                    if not self.over_opening(Q + T[:3, 3], T_bin).all():
                        continue
                    pitch = round(math.degrees(math.asin(-R[2, 2])))
                    out.append((float(np.linalg.norm(T[:3, 3] - shoulder)) + 0.001 * phi - 100.0, T[2, 3], pitch, T))
        return out

    def _search_drop(self, name, cands, lift_keys, lifts, dirs, q_g, T_g, T_to, T_bin, rim_z, others, carried,
                     bump, mdl):
        for score, z, pitch, T_d in cands:
            self.check_budget()
            for z_lift in lift_keys:
                if z_lift not in lifts:
                    lifts[z_lift] = self.lift_path(q_g, T_g, T_bin, z_lift, dirs)
                    if lifts[z_lift] is not None and self.path_problems(
                            lifts[z_lift][1], T_bin, others, carried, grip=0.0, floor=0.0):
                        lifts[z_lift] = None
                lift = lifts[z_lift]
                if lift is None:
                    bump("lift")
                    continue
                q_d = self.kin.ik_multi(T_d, [lift[1][-1]] + [np.array(v) for v in SEEDS], iters=80)
                if q_d is None:
                    bump("drop IK")
                    break                               # same for every lift height
                if np.linalg.norm(rot_err(self.kin.fk(q_d)[:3, :3], T_d[:3, :3])) > 0.1:
                    # IK took the hand turned 180 deg about the approach: fine if the object,
                    # turned with it, is still over the opening (e.g. a plate held at its middle)
                    T_d = self.kin.fk(q_d)
                    P = mdl.world_pts(T_d @ T_to)
                    if not self.over_opening(P, T_bin).all() or P[:, 2].min() < rim_z + 0.03:
                        bump("flipped drop off the opening")
                        break
                if self.planned_moves and self._planned is None and self.bin_clearance(
                        mdl.world_pts(self.kin.fk(lift[1][-1]) @ T_to), T_bin) >= PLANNED_START_CLEAR \
                        and not self.path_problems(np.array([q_d]), T_bin, others, carried, grip=0.0):
                    T_up = T_d.copy()
                    T_up[:3, 3] -= T_d[:3, 2] * 0.06
                    q_up = self.kin.ik(T_up, q_d, symmetric=False)
                    if q_up is not None:
                        P = mdl.world_pts(T_d @ T_to)
                        self._planned = dict(lift=lift, transit=None, q_d=q_d, q_up=q_up, T_d=T_d,
                                             desc=f"TCP {np.round(T_d[:3, 3], 3).tolist()} pitch {pitch} deg, lift to "
                                                  f"{z_lift}, transit to be planned (no scripted one clear), object z "
                                                  f"{P[:, 2].min():.3f}..{P[:, 2].max():.3f} (rim {rim_z:.3f})")
                # transit: a joint move to the drop pose, or a joint move to 8 cm above and
                # behind it followed by a straight line down/in
                options = [[("joint", q_d)]]
                for off in ((-0.06, 0.0, 0.08), (0.0, 0.0, 0.10)):
                    T_via = T_d.copy()
                    T_via[:3, 3] += off
                    q_via = self.kin.ik(T_via, q_d, symmetric=False)
                    if q_via is not None:
                        options += [[("joint", q_via), ("line", T_d)], [("line", T_via), ("line", T_d)]]
                options.append([("line", T_d)])
                # the real rig's raise-then-carry (carry_plan.py): up to the drop height and into the drop
                # rotation above the lift end (pulled 0/5 cm toward the arm base), then over to the drop. Since
                # task M the tub rim (0.323) is above every lift end: a direct move swept the object into the tub wall
                p_l = self.kin.fk(lift[1][-1])[:3, 3]
                toward = self.kin.T_base[:2, 3] - p_l[:2]
                for pull in (0.0, 0.05):
                    T_r = T_d.copy()
                    T_r[:2, 3] = p_l[:2] + pull * toward / np.linalg.norm(toward)
                    q_r = self.kin.ik(T_r, q_d, symmetric=False)
                    if q_r is not None:
                        options += [[("joint", q_r), ("joint", q_d)], [("joint", q_r), ("line", T_d)]]
                for vias in options:
                    q, ts, qs, okp = lift[1][-1], [], [], True
                    for kind, goal in vias:
                        seg = (joint_path(q, goal, vmax=JOINT_VMAX * 0.6) if kind == "joint" else
                               self.kin.cartesian_path(q, goal, speed=TRANSIT_SPEED))
                        if seg is not None and kind == "line" and np.max(np.abs(np.diff(seg[1], axis=0))) > 0.15:
                            seg = None                  # IK branch jump on the line
                        if seg is None:
                            okp = False
                            bump("transit IK")
                            break
                        t0 = ts[-1] if ts else 0.0
                        ts += list(seg[0][1:] + t0) if ts else list(seg[0])
                        qs += list(seg[1][1:]) if qs else list(seg[1])
                        q = seg[1][-1]
                    if not okp:
                        continue
                    qs = np.array(qs)
                    pr = self.path_problems(qs, T_bin, others, carried, grip=0.0)
                    if pr:
                        bump(pr[0].split(" at ")[0])
                        continue
                    if np.max(np.abs(np.diff(np.vstack([lift[1], qs]), axis=0))) > 0.15:
                        bump("jump")                    # IK branch jump on a line
                        continue
                    T_up = T_d.copy()
                    T_up[:3, 3] -= T_d[:3, 2] * 0.06    # retreat back along the approach
                    q_up = self.kin.ik(T_up, qs[-1], symmetric=False)
                    if q_up is None:
                        bump("retreat IK")
                        continue
                    P = self.models[name].world_pts(T_d @ T_to)
                    self._planned = None
                    return dict(lift=lift, transit=(np.array(ts), qs), q_d=qs[-1], q_up=q_up, T_d=T_d,
                                desc=f"TCP {np.round(T_d[:3, 3], 3).tolist()} pitch {pitch} deg, lift to "
                                     f"{z_lift}, transit {'+'.join(k for k, _ in vias)}, object z "
                                     f"{P[:, 2].min():.3f}..{P[:, 2].max():.3f} (rim {rim_z:.3f})")
        return None
