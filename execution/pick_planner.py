#!/usr/bin/env python3
"""Task geometry for picking table objects into the tub (numpy only; no IK, no paths, no collision checks).

Grasp candidates from the known object models (task 4's rim / divider pinches), the pre-grasp and lift poses,
the object predicted rigidly in the hand, and drop candidates (TCP poses with the whole carried object over the
tub opening, a few cm above the rim). Every feasibility check of these candidates (IK, collisions, paths) is
MoveIt's: execution/table_clean_loop.py plans them with planning/piperx_moveit.

    g = TaskGeometry()
    for label, T_g, n_w in g.grasps("plate", T_obj): ...
    for T_d in g.drop_candidates("plate", T_g, T_to, T_bin): ...
"""
import itertools
import json
import math
import os

import numpy as np

from planning import piperx_kin as pk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM = "right"
# jaw opening for the approach [m]: small for the plate (fingers go between its walls; a hand
# tilted to a rim wall would put its outer finger (w/2 + finger) * sin(13 deg) lower)
OPEN_W = {"plate": 0.04, "bowl": 0.07, "cup": 0.04}
# bowl / cup rim pinch: fingertips this far below the lip (task S: the cup like the bowl, one finger inside;
# 0.04 m of jaw opening leaves ~2 cm per side to the 3 mm wall, well inside the 0.1 m stroke)
RIM_GRASP_DEPTH = {"bowl": 0.04, "cup": 0.035}
PLATE_TIP_CLEAR = 0.002         # fingertips this far above the plate floor: pads cover both divider bands
TIP = 0.018                     # fingertips are 1.8 cm beyond the TCP (URDF: tcp 0.12, tips 0.138)
# pre-grasp retreat along the approach axis [m]: 8 cm, else 5 cm (a top-down plate pinch 8 cm up needs J4 within
# the 0.10 rad joint-limit margin of MoveIt's bounds)
PRE = (0.08, 0.05)
RETREAT = 0.06                  # after the release: back along the approach [m]
# lifts after the grasp (Pilz LIN with the object attached): straight up, then up + away from the tub (an object
# right beside the tub, task 7b)
LIFTS = ((0.10, 0.0), (0.06, 0.0), (0.06, 0.05))
# drop heights of the object's lowest point vs the rim [m] (negative: lowered into the tub, MoveIt checks the walls)
DROP_UP = (-0.08, -0.04, 0.03, 0.05)
SWING_DEG = 12.0                # the carried object's collision geometry covers this swing in the jaws
DROP_SPREAD = 0.12              # m between the centres of objects dropped one after the other
LIGHTBOX = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}   # inner faces (generated)
TABLE_Z = pk.GEOMETRY["bowl_table_z"]       # lightbox floor top


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def approach_R(z_axis, x_hint):
    """TCP frame with approach axis z_axis and closing axis as close to x_hint as possible."""
    z = np.asarray(z_axis, float)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint, float) - z * (z @ x_hint)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def flip(T):
    """The same parallel-jaw grasp turned 180 deg about the approach axis."""
    return pose_matrix(T[:3, 3], T[:3, :3] @ np.diag([-1.0, -1.0, 1.0]))


def load_obj(path):
    """Vertices (N, 3) and triangles (M, 3) of an OBJ (1-based 'f a b c')."""
    V, F = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith("v "):
                V.append([float(v) for v in ln.split()[1:4]])
            elif ln.startswith("f "):
                F.append([int(v.split("/")[0]) - 1 for v in ln.split()[1:4]])
    return np.array(V), np.array(F, int)


class ObjModel:
    def __init__(self, name):
        d = os.path.join(ROOT, "perception", "object_models", name)
        with open(os.path.join(d, "model.json")) as f:
            self.meta = json.load(f)
        self.name = name
        self.meshes = [load_obj(os.path.join(d, c)) for c in self.meta["collision"]]   # convex pieces
        pts = np.vstack([V for V, _ in self.meshes])
        self.pts = pts[:: max(1, len(pts) // 400)]       # thinned hull vertices: footprint tests

    def world_pts(self, T):
        return self.pts @ T[:3, :3].T + T[:3, 3]


class TaskGeometry:
    def __init__(self):
        self.hinge_safe = True          # drop tilt of a centre-held object along the jaw axis only
        self.models = {n: ObjModel(n) for n in ("plate", "bowl", "cup", "bin")}
        self.bin_meta = self.models["bin"].meta
        self.shoulder = pk.Rig().fk()[f"{ARM}_link2"][:3, 3]     # reach proxy for sorting drop poses

    # --- grasps -----------------------------------------------------------
    def grasps(self, name, T_obj):
        """Candidate TCP grasp poses (world), dividers first, then rims facing the robot. Each: (label, T_tcp, n_w)."""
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
                    # wall mid-surface: from the foot (inset d) to the top edge (inset 0); approach parallel to the
                    # 13-deg wall so the pads lie flat on it (a vertical hand lets the plate roll out, T4)
                    foot = n * (half - d - t / 2) + e * off
                    top = n * (half - t / 2) + e * off + np.array([0, 0, H])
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
            T_l = pose_matrix(tip - app * TIP, approach_R(app, n))     # jaws close along the wall normal
            res.append((label, T_obj @ T_l, T_obj[:3, :3] @ n))
        res.sort(key=lambda r: (not r[0].startswith("divider"), r[2][0]))
        return res

    @staticmethod
    def pre_grasp(T_g, d=PRE[0]):
        T = T_g.copy()
        T[:3, 3] -= T_g[:3, 2] * d
        return T

    @staticmethod
    def retreat(T_d):
        T = T_d.copy()
        T[:3, 3] -= T_d[:3, 2] * RETREAT
        return T

    def lifts(self, T_g, T_bin):
        """Lift end poses (orientation kept): LIFTS = (dz, d_away) away from the tub centre."""
        away = T_g[:2, 3] - T_bin[:2, 3]
        away /= max(np.linalg.norm(away), 1e-9)
        out = []
        for dz, d in LIFTS:
            T = T_g.copy()
            T[2, 3] += dz
            T[:2, 3] += d * away
            out.append(((dz, d), T))
        return out

    # --- drops ------------------------------------------------------------
    def over_opening(self, pts, T_bin, margin=0.015):
        """Points inside the bin's inner opening footprint (shrunk by margin)."""
        m = self.bin_meta
        Pl = (pts - T_bin[:3, 3]) @ T_bin[:3, :3]
        hx, hy = m["inner_top"][0] / 2 - margin, m["inner_top"][1] / 2 - margin
        return (np.abs(Pl[:, 0]) < hx) & (np.abs(Pl[:, 1]) < hy)

    def drop_ok(self, name, T_d, T_to, T_bin, clear=0.03):
        """The carried object (T_to = object in the TCP frame) wholly over the opening, >= clear above the rim."""
        P = self.models[name].world_pts(T_d @ T_to)
        rim_z = T_bin[2, 3] + self.bin_meta["rim_height"]
        return bool(self.over_opening(P, T_bin).all() and P[:, 2].min() >= rim_z + clear - 1e-6)

    @staticmethod
    def tilt_tool(T, pitch_deg, heading):
        """Same TCP position, approach re-pitched to pitch_deg below horizontal along heading [rad] (minimal rotation,
        so the object turns with the hand about a horizontal axis)."""
        z = T[:3, 2]
        p = math.radians(pitch_deg)
        z_new = np.array([math.cos(p) * math.cos(heading), math.cos(p) * math.sin(heading), -math.sin(p)])
        axis = np.cross(z, z_new)
        s = np.linalg.norm(axis)
        if s < 1e-9:
            return T.copy()
        R = pk.axis_angle(axis / s, math.atan2(s, z @ z_new))[:3, :3] @ T[:3, :3]
        return pose_matrix(T[:3, 3], R)

    def drop_candidates(self, name, T_g, T_to, T_bin, avoid=()):
        """TCP drop poses, best first: the real rig's carry poses (tilt about the TCP y axis, approach heading -15..-60
        deg; the object lowered up to 8 cm into the tub or held 3-5 cm above the rim, lower and nearer the shoulder
        first: since task M the tub is reachable only ~20-35 deg below horizontal), then task 4's tilted poses over the
        opening. The carried object stays inside the opening's footprint. avoid: xy of objects dropped before: poses
        that would put this one within DROP_SPREAD of them come later (an object landing on another jacked the tub)."""
        def penalty(T):
            c = self.models[name].world_pts(T @ T_to).mean(axis=0)[:2]
            return 1.0 if any(np.hypot(*(c - np.asarray(a))) < DROP_SPREAD for a in avoid) else 0.0
        cands = self._rig_style(name, T_g, T_to, T_bin) + self._tilted(name, T_g, T_to, T_bin)
        return [T for _, T in sorted(((sc + penalty(T), T) for sc, T in cands), key=lambda c: c[0])]

    @staticmethod
    def swings(T_to):
        """Object-in-TCP poses over a turn of -SWING_DEG..+SWING_DEG about the jaw (x) axis through the fingertips: a
        pinched object hinges there (task 7: a centre-held plate swung ~20 deg and hit the tub rim)."""
        out = []
        for a in (-SWING_DEG, 0.0, SWING_DEG):
            c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.eye(4)
            R[1:3, 1:3] = [[c, -s_], [s_, c]]
            P = np.eye(4)
            P[2, 3] = TIP
            out.append(P @ R @ np.linalg.inv(P) @ T_to)
        return out

    def drop_xy(self, name, T_d, T_to):
        return self.models[name].world_pts(T_d @ T_to).mean(axis=0)[:2]

    def _tilted(self, name, T_g, T_to, T_bin):
        mdl = self.models[name]
        g_pitch = math.degrees(math.asin(-T_g[2, 2]))
        cx, cy = T_bin[0, 3], T_bin[1, 3]
        c_obj = T_g[:3, :3] @ T_to[:3, 3]          # object origin seen from the TCP (world axes)
        # tilt toward the object's side. A grasp near the centre (plate divider) tilts along the jaw closing axis:
        # tilting ABOUT the closing axis turns the hand around the pinch's hinge line and the plate swings (task 7)
        if np.hypot(c_obj[0], c_obj[1]) > 0.08:
            headings = [math.atan2(c_obj[1], c_obj[0])]
        elif not self.hinge_safe:
            headings = [0.0, -math.pi / 2, -math.pi / 4, math.pi / 2]
        else:
            h0 = math.atan2(T_g[1, 0], T_g[0, 0])
            headings = [(h0 + d + math.pi) % (2 * math.pi) - math.pi
                        for d in (0.0, math.pi, math.pi / 6, -math.pi / 6, math.pi + math.pi / 6, math.pi - math.pi / 6)]
        out = []
        for z, heading in itertools.product((0.40, 0.44, 0.36, 0.48), headings):
            for pitch in sorted({round(g_pitch), 60, 50, 70, 40, 30}, key=lambda p: abs(p - g_pitch)):
                for dx, dy in itertools.product((-0.12, -0.08, -0.04, 0.0), (0.0, 0.04, -0.04, 0.08)):
                    T = self.tilt_tool(T_g, pitch, heading)
                    T[:3, 3] = (cx + dx, cy + dy, z)
                    if not self.drop_ok(name, T, T_to, T_bin):
                        continue
                    c = mdl.world_pts(T @ T_to).mean(axis=0)
                    score = np.hypot(c[0] - cx, c[1] - cy) + 0.5 * (z - 0.36) + 0.002 * abs(pitch - 60)
                    out.append((score + 0.01 * headings.index(heading), T))
        return out

    def _rig_style(self, name, T_g, T_to, T_bin):
        """The real rig's bowl carry (2026-11-04: tilt 40, yaw -45): the grasp orientation tilted phi about the hand's
        tangential axis (TCP y: the jaw axis stays in the tilt plane, hinge-safe for a centre-held plate) and turned
        about world z until the approach heads -15..-60 deg, the object centred over the opening, 3-5 cm above the rim."""
        mdl = self.models[name]
        cx, cy = T_bin[0, 3], T_bin[1, 3]
        rim_z = T_bin[2, 3] + self.bin_meta["rim_height"]
        out = []
        for phi, head in itertools.product((40, 50, 30, 60), (-45, -30, -60, -15)):
            Rs = []
            for a in (math.radians(phi), -math.radians(phi)):
                Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
                R = T_g[:3, :3] @ Ry
                b = math.radians(head) - math.atan2(R[1, 2], R[0, 2])
                Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1.0]])
                Rs.append(Rz @ R)
            flat = min(-R[2, 2] for R in Rs)
            for R in Rs:
                if -R[2, 2] > flat + 0.03:       # the direction that flattens the approach (both if equal)
                    continue
                Q = mdl.world_pts(pose_matrix(np.zeros(3), R) @ T_to)      # object, TCP at the origin
                c = Q.mean(axis=0)
                for up, dx, dy in itertools.product(DROP_UP, (0.0, -0.04, -0.08, -0.12), (0.0, 0.02, 0.04, 0.06)):
                    T = pose_matrix(np.array([cx + dx - c[0], cy + dy - c[1], rim_z + up - Q[:, 2].min()]), R)
                    if not self.over_opening(Q + T[:3, 3], T_bin).all():
                        continue
                    out.append((float(np.linalg.norm(T[:3, 3] - self.shoulder)) + 0.001 * phi + 0.5 * up - 100.0, T))
        return out
