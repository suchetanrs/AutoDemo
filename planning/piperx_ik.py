"""Numeric IK for one PiperX arm (numpy only, no ROS / MoveIt).

Used by the ground-truth pick-and-place driver (tools/tests/table_clean_gt.py), which
runs in the gz image next to the sim. No collision checking: the caller chooses
collision-free waypoints. The MoveIt API (planning/piperx_moveit) is the collision-
aware alternative.

  kin = ArmKin(pk.Rig(), "right")
  T = kin.fk(q6)                      # 4x4 world pose of <arm>_tcp
  q = kin.ik(T_goal, seed=q6)         # None if not reachable within tolerance
  ts, qs = kin.cartesian_path(q0, T_goal, speed=0.05)   # straight TCP line
"""
import math

import numpy as np

from planning import piperx_kin as pk


def pose_matrix(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def top_down_R(yaw):
    """TCP pointing straight down; fingers close along world (cos yaw, sin yaw, 0)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def approach_R(z_axis, x_hint):
    """TCP frame with approach axis z_axis and closing axis as close to x_hint as possible."""
    z = np.asarray(z_axis, float)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint, float) - z * (z @ x_hint)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def rot_err(Ra, Rb):
    """Rotation vector taking Rb to Ra (world frame)."""
    R = Ra @ Rb.T
    a = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - a < 1e-6:            # 180 deg: axis from the symmetric part
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, np.argmax(w)] * a
    return v / (2 * math.sin(a)) * a


class ArmKin:
    def __init__(self, rig, arm):
        self.arm = arm
        js = [rig.joints[f"{arm}_{n}"] for n in pk.ARM_JOINTS]
        T0 = rig.fk()
        self.T_base = T0[js[0]["parent"]]
        # joint i origin relative to joint i-1's child link
        self.origin = [j["origin"] for j in js]
        self.axis = [j["axis"] / np.linalg.norm(j["axis"]) for j in js]
        self.lo = np.array([j["lower"] for j in js])
        self.hi = np.array([j["upper"] for j in js])
        self.T_tcp = np.linalg.inv(T0[js[-1]["child"]]) @ T0[f"{arm}_tcp"]

    def chain(self, q):
        T, P, A = self.T_base, [], []
        for o, ax, v in zip(self.origin, self.axis, q):
            T = T @ o
            P.append(T[:3, 3].copy())
            A.append(T[:3, :3] @ ax)
            T = T @ pk.axis_angle(ax, v)
        return T @ self.T_tcp, P, A

    def fk(self, q):
        return self.chain(q)[0]

    def jacobian(self, q):
        T, P, A = self.chain(q)
        p = T[:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(A[i], p - P[i])
            J[3:, i] = A[i]
        return T, J

    def ik(self, T_goal, seed, iters=200, pos_tol=5e-4, rot_tol_deg=0.5, symmetric=True):
        """Damped least squares from seed, joint limits clamped. symmetric: a goal turned
        180 deg about the approach axis is the same parallel-jaw grasp (closer one wins)."""
        goals = [T_goal]
        if symmetric:
            G = T_goal.copy()
            G[:3, :3] = T_goal[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            goals.append(G)
        best = None
        for G in goals:
            q = np.clip(np.array(seed, float), self.lo, self.hi)
            for _ in range(iters):
                T, J = self.jacobian(q)
                e = np.concatenate([G[:3, 3] - T[:3, 3], rot_err(G[:3, :3], T[:3, :3])])
                if (np.linalg.norm(e[:3]) < pos_tol and
                        math.degrees(np.linalg.norm(e[3:])) < rot_tol_deg):
                    d = np.linalg.norm(q - seed)
                    if best is None or d < best[0]:
                        best = (d, q.copy())
                    break
                lam = 0.02
                dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
                n = np.linalg.norm(dq)
                if n > 0.3:
                    dq *= 0.3 / n
                q = np.clip(q + dq, self.lo, self.hi)
        return None if best is None else best[1]

    def ik_multi(self, T_goal, seeds, **kw):
        """IK from several seeds; the solution closest to the first seed."""
        best = None
        for s in seeds:
            q = self.ik(T_goal, s, **kw)
            if q is not None:
                d = np.linalg.norm(q - seeds[0])
                if best is None or d < best[0]:
                    best = (d, q)
        return None if best is None else best[1]

    def cartesian_path(self, q0, T_goal, speed=0.05, dt=0.02, rot_speed=0.6):
        """Joint path along a straight TCP line (orientation slerped) from fk(q0) to T_goal
        at `speed` m/s; returns (t, q) or None when IK fails on the way."""
        T0 = self.fk(q0)
        dp = T_goal[:3, 3] - T0[:3, 3]
        rv = rot_err(T_goal[:3, :3], T0[:3, :3])
        dur = max(np.linalg.norm(dp) / speed, np.linalg.norm(rv) / rot_speed, dt)
        n = int(math.ceil(dur / dt))
        q, qs = np.array(q0, float), [np.array(q0, float)]
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)               # smoothstep: zero velocity at both ends
            T = np.eye(4)
            T[:3, 3] = T0[:3, 3] + s * dp
            ang = np.linalg.norm(rv)
            T[:3, :3] = (pk.axis_angle(rv / ang, s * ang)[:3, :3] if ang > 1e-9 else np.eye(3)) @ T0[:3, :3]
            q = self.ik(T, q, symmetric=False)
            if q is None:
                return None
            qs.append(q)
        return np.linspace(0, n * dt, n + 1), np.array(qs)


def joint_path(q0, q1, vmax=0.8, amax=1.5, dt=0.02):
    """Straight joint-space move with a trapezoid/triangle velocity profile (sync'd joints)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = np.max(np.abs(q1 - q0))
    if d < 1e-6:
        return np.array([0.0, dt]), np.array([q0, q1])
    ta = vmax / amax
    if d < vmax * ta:                 # triangle
        ta = math.sqrt(d / amax)
        T = 2 * ta
        vm = amax * ta
    else:
        T = d / vmax + ta
        vm = vmax
    ts = np.arange(0.0, T + dt, dt)
    s = np.empty_like(ts)
    for i, t in enumerate(np.minimum(ts, T)):
        if t < ta:
            s[i] = 0.5 * amax * t * t
        elif t > T - ta:
            s[i] = d - 0.5 * amax * (T - t) ** 2
        else:
            s[i] = 0.5 * amax * ta * ta + vm * (t - ta)
    s = np.clip(s / d, 0, 1)
    return ts, q0 + s[:, None] * (q1 - q0)
