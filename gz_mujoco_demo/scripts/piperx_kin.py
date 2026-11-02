"""Kinematics of the bimanual PiperX rig, read from the rig's expanded URDF
(rig_description/urdf/bimanual_rig.urdf, rendered from the calibrated xacro).

numpy only (no Gazebo): used by gen_piperx_rig.py (SDF generation), by
piperx_rig_system.py (gravity compensation) and by rig_test.py (the reference
the sim is checked against).

  rig = Rig()                         # parses the URDF
  T = rig.fk({"left_joint1": 0.1})    # 4x4 world transform of every link
  rig.gravity_torques("left", q6, grip_width)
"""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.environ.get("PIPERX_URDF", os.path.join(HERE, "..", "rig_description", "urdf",
                                                    "bimanual_rig.urdf"))
ARMS = ("left", "right")
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGERS = ("gripper_joint1", "gripper_joint2")
# arms_ll_bringup/config/arms_ll.yaml (rig): the arms' home pose
HOME = [-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405]
GRAVITY = np.array([0.0, 0.0, -9.81])


def rpy_matrix(r, p, y):
    """URDF / SDF fixed-axis roll-pitch-yaw: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                              math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(R):
    """Inverse of rpy_matrix."""
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), p, 0.0


def tf(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_angle(axis, a):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    T = np.eye(4)
    T[:3, :3] = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
    return T


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _vec(s, n=3, default=0.0):
    return [float(v) for v in s.split()] if s else [default] * n


class Rig:
    def __init__(self, urdf=URDF):
        self.path = urdf
        root = ET.parse(urdf).getroot()
        self.links, self.joints, self.child_joint = {}, {}, {}
        for ln in root.findall("link"):
            self.links[ln.get("name")] = ln
        for j in root.findall("joint"):
            o = j.find("origin")
            ax = j.find("axis")
            lim = j.find("limit")
            mim = j.find("mimic")
            d = dict(name=j.get("name"), type=j.get("type"),
                     parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                     origin=tf(_vec(o.get("xyz") if o is not None else ""),
                               _vec(o.get("rpy") if o is not None else "")),
                     axis=np.array(_vec(ax.get("xyz") if ax is not None else "", default=0.0)
                                   if ax is not None else [1.0, 0, 0]),
                     lower=float(lim.get("lower", 0)) if lim is not None else 0.0,
                     upper=float(lim.get("upper", 0)) if lim is not None else 0.0,
                     mimic=(mim.get("joint"), float(mim.get("multiplier", 1)),
                            float(mim.get("offset", 0))) if mim is not None else None)
            self.joints[d["name"]] = d
            self.child_joint[d["child"]] = d
        self._inertial, self._subtree = {}, {}
        self.root = next(n for n in self.links if n not in self.child_joint)
        self.order = []           # links, parents before children
        todo = [self.root]
        while todo:
            n = todo.pop(0)
            self.order.append(n)
            todo += [j["child"] for j in self.joints.values() if j["parent"] == n]

    # --- geometry ------------------------------------------------------------
    def inertial(self, link):
        """(mass, com xyz in link frame, 3x3 inertia about com in link frame) or None."""
        if link not in self._inertial:
            self._inertial[link] = self._read_inertial(link)
        return self._inertial[link]

    def _read_inertial(self, link):
        i = self.links[link].find("inertial")
        if i is None:
            return None
        o = i.find("origin")
        T = tf(_vec(o.get("xyz") if o is not None else ""), _vec(o.get("rpy") if o is not None else ""))
        a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
        I = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]],
                      [a["ixz"], a["iyz"], a["izz"]]])
        R = T[:3, :3]
        return float(i.find("mass").get("value")), T[:3, 3], R @ I @ R.T

    def joint_values(self, q):
        """Complete a {joint: value} dict with mimic joints."""
        q = dict(q)
        for j in self.joints.values():
            if j["mimic"] and j["name"] not in q:
                src, mul, off = j["mimic"]
                q[j["name"]] = mul * q.get(src, 0.0) + off
        return q

    def joint_motion(self, j, v):
        if j["type"] in ("revolute", "continuous"):
            return axis_angle(j["axis"], v)
        if j["type"] == "prismatic":
            T = np.eye(4)
            T[:3, 3] = np.asarray(j["axis"]) / np.linalg.norm(j["axis"]) * v
            return T
        return np.eye(4)

    def fk(self, q=None, arm=None):
        """World (root) transform of every link for joint values q (missing = 0).
        arm: only that arm's links (faster)."""
        q = self.joint_values(q or {})
        T = {self.root: np.eye(4)}
        links = self.order[1:]
        if arm:
            sub = set(self.subtree(f"{arm}_world"))
            links = [n for n in links if n in sub]
            T.update({n: self.fk_static(n) for n in [self.child_joint[f"{arm}_world"]["parent"]]})
        for n in links:
            j = self.child_joint[n]
            T[n] = T[j["parent"]] @ j["origin"] @ self.joint_motion(j, q.get(j["name"], 0.0))
        return T

    def arm_q(self, arm, q6, grip=0.0):
        """{joint: value} for one arm from its 6 joints and gripper opening [m]."""
        q = {f"{arm}_{n}": float(v) for n, v in zip(ARM_JOINTS, q6)}
        q[f"{arm}_gripper"] = float(grip)
        return q

    def gravity_torques(self, arm, q6, grip=0.0, T=None):
        """Torques (6 arm joints) and forces (2 fingers) that cancel gravity."""
        q = self.joint_values(self.arm_q(arm, q6, grip))
        T = T if T is not None else self.fk(q, arm=arm)
        out = []
        for n in ARM_JOINTS + list(FINGERS):
            j = self.joints[f"{arm}_{n}"]
            Tj = T[j["child"]]                       # joint frame = child link frame
            a = Tj[:3, :3] @ (j["axis"] / np.linalg.norm(j["axis"]))
            g = 0.0
            for ln in self.subtree(j["child"]):
                inr = self.inertial(ln)
                if inr is None:
                    continue
                m, com, _ = inr
                c = T[ln][:3, :3] @ com + T[ln][:3, 3]
                F = m * GRAVITY
                g += (np.cross(a, c - Tj[:3, 3]) @ F) if j["type"] == "revolute" else a @ F
            out.append(-g)
        return np.array(out)

    def fk_static(self, link):
        """World transform of a link at zero joints (cached)."""
        if not hasattr(self, "_T0"):
            self._T0 = self.fk()
        return self._T0[link]

    def subtree(self, link):
        if link in self._subtree:
            return self._subtree[link]
        out, todo = [], [link]
        while todo:
            n = todo.pop()
            out.append(n)
            todo += [j["child"] for j in self.joints.values() if j["parent"] == n]
        self._subtree[link] = out
        return out

    # --- bodies: links merged across fixed joints (what the SDF / MuJoCo sees) ---
    def body_of(self, link):
        """The link a link is welded to: nearest ancestor (inclusive) whose parent
        joint moves, or the root."""
        while link != self.root and self.child_joint[link]["type"] == "fixed":
            link = self.child_joint[link]["parent"]
        return link

    def bodies(self, skip=()):
        """{body: dict(members=[(link, T_body_link)], mass, com, inertia, joint)}.
        Links in skip (and their subtrees) are left out."""
        skipped = set()
        for s in skip:
            skipped |= set(self.subtree(s))
        out = {}
        T0 = self.fk()
        for n in self.order:
            if n in skipped:
                continue
            b = self.body_of(n)
            Tb = np.linalg.inv(T0[b]) @ T0[n]
            d = out.setdefault(b, dict(members=[], joint=self.child_joint.get(b)))
            d["members"].append((n, Tb))
        for b, d in out.items():
            m_tot, mc, parts = 0.0, np.zeros(3), []
            for n, Tb in d["members"]:
                inr = self.inertial(n)
                if inr is None:
                    continue
                m, c, I = inr
                R = Tb[:3, :3]
                parts.append((m, R @ c + Tb[:3, 3], R @ I @ R.T))
                m_tot += m
                mc += m * parts[-1][1]
            com = mc / m_tot if m_tot else np.zeros(3)
            I_tot = np.zeros((3, 3))
            for m, c, I in parts:
                r = c - com
                I_tot += I + m * (r @ r * np.eye(3) - np.outer(r, r))
            d.update(mass=m_tot, com=com, inertia=I_tot)
        return out


class ArmGravity:
    """Fast gravity compensation for one arm (6 joints + 2 fingers), from the
    merged bodies: ~20x faster than Rig.gravity_torques, for the 1 kHz loop."""

    def __init__(self, rig, arm):
        bodies = rig.bodies()
        self.T_base = rig.fk_static(rig.body_of(f"{arm}_base_link"))
        names = [f"{arm}_{n}" for n in ARM_JOINTS + list(FINGERS)]
        self.joints = [rig.joints[n] for n in names]
        self.body = [rig.body_of(j["child"]) for j in self.joints]
        self.parent_body = [rig.body_of(j["parent"]) for j in self.joints]
        T0 = rig.fk()
        # joint origin relative to its parent body
        self.origin = [np.linalg.inv(T0[pb]) @ T0[j["parent"]] @ j["origin"]
                       for j, pb in zip(self.joints, self.parent_body)]
        self.mass = np.array([bodies[b]["mass"] for b in self.body])
        self.com = [bodies[b]["com"] for b in self.body]
        self.axis = [j["axis"] / np.linalg.norm(j["axis"]) for j in self.joints]
        self.revolute = [j["type"] == "revolute" for j in self.joints]
        idx = {b: i for i, b in enumerate(self.body)}
        # bodies moved by joint i: its own and every body below it
        below = [set() for _ in self.joints]
        for i, b in enumerate(self.body):
            k = i
            while True:
                below[k].add(i)
                pb = self.parent_body[k]
                if pb not in idx:
                    break
                k = idx[pb]
        self.below = [sorted(s) for s in below]
        self.idx = idx

    def torques(self, q8):
        """q8: 6 arm joints + 2 finger joints (as the sim reports them)."""
        T, p, a, c = {}, [], [], []
        for i, j in enumerate(self.joints):
            pb = self.parent_body[i]
            Tp = T[self.idx[pb]] if pb in self.idx else self.T_base
            Tj = Tp @ self.origin[i]
            p.append(Tj[:3, 3])
            a.append(Tj[:3, :3] @ self.axis[i])
            if self.revolute[i]:
                M = axis_angle(self.axis[i], q8[i])
            else:
                M = np.eye(4)
                M[:3, 3] = self.axis[i] * q8[i]
            T[i] = Tj @ M
            c.append(T[i][:3, :3] @ self.com[i] + T[i][:3, 3])
        F = self.mass[:, None] * GRAVITY[None, :]
        out = np.zeros(len(self.joints))
        for i in range(len(self.joints)):
            ks = self.below[i]
            if self.revolute[i]:
                out[i] = -sum(np.cross(a[i], c[k] - p[i]) @ F[k] for k in ks)
            else:
                out[i] = -sum(a[i] @ F[k] for k in ks)
        return out
