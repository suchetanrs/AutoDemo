"""Pose helpers (numpy only; no ROS, no MoveIt). A pose is (x, y, z, qw, qx, qy, qz) in the world frame (rig frame:
lightbox floor, midway between the arm bases; x into the lightbox, y to the left arm, z up), or a 4x4 matrix.
TCP convention (<arm>_tcp, between the fingertips): z = approach (out of the jaws), x = finger closing direction."""
import math

import numpy as np


def quat_from_matrix(R):
    """(qw, qx, qy, qz) of a 3x3 rotation matrix (Shepperd: stable for every angle, also 180 deg)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > max(R[0, 0], R[1, 1], R[2, 2]):
        s = 2 * math.sqrt(1 + t)
        q = (s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2 * math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
        q = ((R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] >= R[2, 2]:
        s = 2 * math.sqrt(1 - R[0, 0] + R[1, 1] - R[2, 2])
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s)
    else:
        s = 2 * math.sqrt(1 - R[0, 0] - R[1, 1] + R[2, 2])
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4)
    q = np.array(q) * (1 if q[0] >= 0 else -1)
    return tuple(float(v) for v in q / np.linalg.norm(q))


def matrix_from_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose7(T):
    """4x4 (or a 7-tuple, returned as floats) -> (x, y, z, qw, qx, qy, qz)."""
    T = np.asarray(T, float)
    if T.shape == (7,):
        return tuple(float(v) for v in T)
    return tuple(float(v) for v in T[:3, 3]) + quat_from_matrix(T[:3, :3])


def matrix(pose):
    """(x, y, z, qw, qx, qy, qz) (or a 4x4) -> 4x4."""
    p = np.asarray(pose, float)
    if p.shape == (4, 4):
        return p
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = matrix_from_quat(p[3:7]), p[:3]
    return T


def top_down(x, y, z, yaw=0.0):
    """TCP pose pointing straight down; fingers close along world (cos yaw, sin yaw, 0)."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])   # columns: x, y, z of the TCP
    return (x, y, z) + quat_from_matrix(R)


def tilted(x, y, z, pitch_deg, heading_deg=0.0, roll_deg=0.0):
    """TCP pose whose approach axis points along heading (from world x, about z), pitched pitch_deg below horizontal
    (90 = straight down), rolled about the approach axis."""
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    zt = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), -math.sin(p)])
    up = np.array([0.0, 0.0, 1.0]) if abs(zt[2]) < 0.99 else np.array([math.cos(h), math.sin(h), 0.0])
    xt = np.cross(up, zt)
    xt /= np.linalg.norm(xt)
    yt = np.cross(zt, xt)
    r = math.radians(roll_deg)
    xr, yr = math.cos(r) * xt + math.sin(r) * yt, -math.sin(r) * xt + math.cos(r) * yt
    return (x, y, z) + quat_from_matrix(np.column_stack([xr, yr, zt]))


def flip(pose):
    """The same TCP pose turned 180 deg about its approach (z) axis (a parallel gripper is symmetric)."""
    R = matrix_from_quat(pose[3:7]) @ np.diag([-1.0, -1.0, 1.0])
    return tuple(pose[:3]) + quat_from_matrix(R)


def back(pose, d):
    """The pose moved d [m] back along its approach (z) axis (a pre-grasp / retreat pose); same type as the input."""
    T = matrix(pose).copy()
    T[:3, 3] -= T[:3, 2] * d
    return T if np.asarray(pose).shape == (4, 4) else pose7(T)


def pose_error(a, b, symmetric=False):
    """(position error [m], rotation error [deg]) between two poses; symmetric: b's 180-deg twin counts too."""
    Ta, Tb = matrix(a), matrix(b)
    dp = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    rots = [Tb[:3, :3]] + ([Tb[:3, :3] @ np.diag([-1.0, -1.0, 1.0])] if symmetric else [])
    dr = min(math.degrees(math.acos(float(np.clip((np.trace(Ta[:3, :3].T @ R) - 1) / 2, -1, 1)))) for R in rots)
    return dp, dr
