#!/usr/bin/env python3
"""Task 4: scripted ground-truth table cleaning on the PiperX rig sim.

Runs in the gz image next to `gz sim worlds/piperx_table_clean.sdf` (scripts/sim_test.py
unpauses the world and records the MP4). This is the ONLY pipeline allowed to read sim
ground truth: object poses come from /world/<w>/dynamic_pose/info (SceneBroadcaster).

Per object (plate, then bowl), with the right arm (the only arm that reaches the bin):
  1. grasp from the object pose + its known model (object_models/<name>/model.json):
     plate: vertical pinch of the long divider ridge beside the T-junction (fallback: a
     rim, hand parallel to the 13-deg wall); bowl: the rim point facing the robot,
     fingers straddling the wall 4 cm below the lip, hand parallel to the 25-deg wall;
  2. a drop pose over the bin: TCP poses (x, y, z, pitch) where the carried object,
     predicted rigidly from the grasp, lies over the bin opening above the rim;
  3. scripted motion, no planner: numeric IK (scripts/piperx_ik.py) on waypoints, joint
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
import itertools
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piperx_kin as pk  # noqa: E402
from piperx_ik import ArmKin, approach_R, joint_path, pose_matrix, rot_err  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM = "right"
ORDER = ("plate", "bowl")
# jaw opening for the approach [m]: small for the plate (fingers go between its walls; a hand
# tilted to a rim wall would put its outer finger (w/2 + finger) * sin(13 deg) lower)
OPEN_W = {"plate": 0.04, "bowl": 0.07}
PLATE_TIP_CLEAR = 0.002         # fingertips this far above the plate floor: pads cover both divider bands
TIP = 0.018                     # fingertips are 1.8 cm beyond the TCP (URDF: tcp 0.12, tips 0.138)
APPROACH_SPEED = float(os.environ.get("T4_APPROACH_SPEED", 0.04))   # m/s, last 8 cm
LIFT_SPEED = float(os.environ.get("T4_LIFT_SPEED", 0.05))
TRANSIT_SPEED = float(os.environ.get("T4_TRANSIT_SPEED", 0.10))
JOINT_VMAX = 0.8                # rad/s for free joint moves
PRE = 0.08                      # pre-grasp retreat along the approach axis [m]
LIGHTBOX = dict(x=(0.10, 1.00), y=(-0.69, 0.69))
SEEDS = [pk.HOME, [0.3, 2.0, -0.9, 0.5, 0.0, -1.3], [0.9, 1.9, -0.5, 0.1, 0.2, -0.7],
         [1.27, 2.4, -1.8, 0.9, 0.4, -0.3], [-0.3, 1.9, -2.1, 1.45, -0.1, 1.3],
         [-0.2, 1.75, -1.9, 1.0, -0.1, -0.15], [0, 1.6, -1.4, 1.5, 0, 0]]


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


class Planner:
    """Waypoints + IK + simple clearance checks (no collision planner)."""

    def __init__(self, sim):
        self.sim = sim
        self.rig = pk.Rig()
        self.kin = ArmKin(self.rig, ARM)
        self.models = {n: ObjModel(n) for n in ("plate", "bowl", "bin")}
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
        m = self.bin_meta
        Pl = (pts - T_bin[:3, 3]) @ T_bin[:3, :3]
        hx, hy = m["size"][0] / 2 + margin, m["size"][1] / 2 + margin
        return (np.abs(Pl[:, 0]) < hx) & (np.abs(Pl[:, 1]) < hy) & (Pl[:, 2] < m["rim_height"] + margin)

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
            if (pts[:, 2] < floor).any():
                probs.append(f"arm below floor clearance at sample {k}")
            for nm, T in others.items():
                lo, hi = self.obj_box(nm, T)
                inside = np.all((pts > lo - 0.01) & (pts < hi + 0.01), axis=1)
                if inside.any():
                    probs.append(f"arm in {nm} at sample {k}")
            if carried:
                P = self.models[carried[0]].world_pts(self.kin.fk(qs[k]) @ carried[1])
                if self.in_bin_box(P, T_bin, 0.008).any():
                    probs.append(f"{carried[0]} hits the bin at sample {k}")
                if (P[:, 2] < -0.002).any():
                    probs.append(f"{carried[0]} drags on the floor at sample {k}")
            if probs:
                break
        return probs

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
        else:   # bowl: rim points around the circumference
            Rt, Rb, H = m["rim_outer_radius"], m["foot_radius"], m["depth"]
            t = m["wall"]
            h_tip = H - 0.04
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

    def plan_object(self, name):
        """Full scripted plan for one object: list of steps or raises RuntimeError."""
        sim = self.sim
        T_obj, T_bin = sim.pose(name), sim.pose("bin")
        others = {n: sim.pose(n) for n in ORDER if n != name}
        q_now = sim.q()
        rim_z = T_bin[2, 3] + self.bin_meta["rim_height"]
        tried = []
        for label, T_g, n_w in self.rim_grasps(name, T_obj)[:8]:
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
            if to_pre is None:
                tried.append(f"{label}: move to pre-grasp: {p[0]}")
                continue
            p = self.path_problems(approach[1], T_bin, others, grip=OPEN_W[name], floor=0.0)
            if p:
                tried.append(f"{label}: approach: {p[0]}")
                continue
            T_to = np.linalg.inv(T_g) @ T_obj          # object in the TCP frame (rigid carry)
            drop = self.find_drop(name, T_g, q_g, T_to, T_bin, rim_z, others)
            if drop is None:
                tried.append(f"{label}: no drop pose / transit ({self.last_why})")
                continue
            if tried:
                sim.say(f"{name}: skipped " + "; ".join(tried))
            sim.say(f"{name}: grasp {label} at {np.round(T_g[:3, 3], 3).tolist()} "
                    f"(approach {np.round(T_g[:3, 2], 2).tolist()}), drop {drop['desc']}")
            return dict(label=label, T_g=T_g, to_pre=to_pre, approach=approach, q_g=q_g,
                        T_to=T_to, **drop)
        raise RuntimeError(f"{name}: no feasible grasp: " + "; ".join(tried[:8]))

    def find_drop(self, name, T_g, q_g, T_to, T_bin, rim_z, others):
        """Lift + transit + drop pose with the object predicted over the bin opening."""
        mdl = self.models[name]
        g_pitch = math.degrees(math.asin(-T_g[2, 2]))
        cx, cy = T_bin[0, 3], T_bin[1, 3]
        c_obj = T_g[:3, :3] @ T_to[:3, 3]          # object origin seen from the TCP (world axes)
        # tilt toward the object's side; a grasp near the centre (plate divider) may tilt any way
        headings = ([math.atan2(c_obj[1], c_obj[0])] if np.hypot(c_obj[0], c_obj[1]) > 0.08 else
                    [0.0, -math.pi / 2, -math.pi / 4, math.pi / 2])
        cands = []
        for z, heading in itertools.product((0.40, 0.44, 0.36, 0.48), headings):
            for pitch in sorted({round(g_pitch), 60, 50, 70}, key=lambda p: abs(p - g_pitch)):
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
        cands.sort(key=lambda c: c[0])
        why = {}
        carried = (name, T_to)

        def bump(k):
            why[k] = why.get(k, 0) + 1
        lifts = {}
        for score, z, pitch, T_d in cands:
            for z_lift in (0.15, 0.22, 0.30, 0.10):
                # lift straight up (orientation kept), then over to the drop pose
                if z_lift not in lifts:
                    T_lift = T_g.copy()
                    T_lift[2, 3] = max(z_lift, T_g[2, 3] + 0.06)
                    lifts[z_lift] = self.kin.cartesian_path(q_g, T_lift, speed=LIFT_SPEED)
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
                    return dict(lift=lift, transit=(np.array(ts), qs), q_up=q_up, T_d=T_d,
                                desc=f"TCP {np.round(T_d[:3, 3], 3).tolist()} pitch {pitch} deg, lift to "
                                     f"{z_lift}, transit {'+'.join(k for k, _ in vias)}, object z "
                                     f"{P[:, 2].min():.3f}..{P[:, 2].max():.3f} (rim {rim_z:.3f})")
        self.last_why = f"{len(cands)} candidates over the opening; rejected: {why}"
        return None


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
    plan = Planner(sim)
    T0 = {n: sim.pose(n) for n in ("plate", "bowl", "bin")}
    sim.say("start: " + ", ".join(f"{n} {np.round(T[:3, 3], 3).tolist()}" for n, T in T0.items()))
    checks, events = [], []
    if a.frame:
        ok = save_frame(sim, a.frame)
        sim.say(f"initial scene frame {'saved to ' + a.frame if ok else 'FAILED'}")

    t_start = sim.t()
    for name in ORDER:
        try:
            p = plan.plan_object(name)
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
