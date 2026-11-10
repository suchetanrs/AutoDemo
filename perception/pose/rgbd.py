"""Capture I/O for step 1 (any object): calibrated RGB-D cameras of a capture dir -> world points, and the table plane.

A capture dir (simulation/bridge/capture_frames.py, real_rig/convert.py) holds <cam>/{color.png, depth.npy (float32 m) or
depth.npz (uint16 0.1 mm), camera_info.json (colour + depth K, sizes, camera pose in the world)} and meta.json. Never
reads <capture>/gt/ (scorer only).
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import ndimage

ROOT = os.environ.get("AUTODEMO_ROOT",
                      os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODELS = os.path.join(ROOT, "perception", "object_models")
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
# floor area used for the table plane: the lightbox's inner faces (planning/robot_description/rig_geometry.json, generated)
_GEO = os.path.join(ROOT, "planning", "robot_description", "rig_geometry.json")
LIGHTBOX = ({k: tuple(v) for k, v in json.load(open(_GEO))["lightbox_inner"].items() if k in "xy"}
            if os.path.exists(_GEO) else dict(x=(0.10, 1.00), y=(-0.69, 0.69)))
EDGE_M, EDGE_REL = 0.005, 0.015   # depth edge: 3x3 depth range > EDGE_M + EDGE_REL * z (noise grows with z)


def pose_matrix(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_depth(d):
    """<cam dir>/depth.npy (float32 m) or depth.npz (uint16 0.1 mm, the packed tools/fixtures/ form) -> float64 m."""
    if os.path.exists(os.path.join(d, "depth.npy")):
        return np.load(os.path.join(d, "depth.npy")).astype(np.float64)
    return np.load(os.path.join(d, "depth.npz"))["depth_0p1mm"].astype(np.float64) * 1e-4


def load_cam(capture, cam):
    d = os.path.join(capture, cam)
    ci = json.load(open(os.path.join(d, "camera_info.json")))
    depth = load_depth(d)
    p7 = ci["T_world_optical"]["pose7_xyz_wxyz"]
    T_gz = pose_matrix(p7[:3], q2R(*p7[3:7]))
    T_opt = T_gz @ np.linalg.inv(R_OPT_GZ)      # gz camera frame -> optical frame (z fwd, x right, y down)
    if "T_color_depth" in ci:                   # real Orbbec: depth-to-colour extrinsic, if dumped
        T_cd = np.array(ci["T_color_depth"])
    else:
        T_cd = np.eye(4)                        # sim: colour and depth share the optical frame
    return dict(depth=depth, Kd=np.array(ci["depth"]["K"]), Kc=np.array(ci["color"]["K"]),
                color_hw=(ci["color"]["height"], ci["color"]["width"]), T_world_color=T_opt, T_color_depth=T_cd)


def depth_points(cam, stride=1):
    """All valid, non-edge depth pixels -> (points in the colour optical frame Nx3, colour pixel coords (u, v) int Nx2)."""
    d = cam["depth"]
    valid = d > 0
    dmax = ndimage.maximum_filter(np.where(valid, d, 0), 3)
    dmin = ndimage.minimum_filter(np.where(valid, d, 1e9), 3)
    valid &= (dmax - dmin) < EDGE_M + EDGE_REL * d
    v, u = np.nonzero(valid[::stride, ::stride])
    v, u = v * stride, u * stride
    z = d[v, u]
    K = cam["Kd"]
    P = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    T = cam["T_color_depth"]
    P = P @ T[:3, :3].T + T[:3, 3]
    Kc = cam["Kc"]
    uc = np.round(Kc[0, 0] * P[:, 0] / P[:, 2] + Kc[0, 2]).astype(int)
    vc = np.round(Kc[1, 1] * P[:, 1] / P[:, 2] + Kc[1, 2]).astype(int)
    h, w = cam["color_hw"]
    ok = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h) & (P[:, 2] > 0)
    return P[ok], np.column_stack([uc[ok], vc[ok]])


def to_world(cam, P):
    T = cam["T_world_color"]
    return P @ T[:3, :3].T + T[:3, 3]


def capture_cams(capture):
    meta = os.path.join(capture, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))["cams"]
    return sorted(c for c in os.listdir(capture) if os.path.exists(os.path.join(capture, c, "depth.npy"))
                  or os.path.exists(os.path.join(capture, c, "depth.npz")))


def fit_plane(P, thr=0.004, iters=300, seed=0):
    """RANSAC plane (Open3D when available) -> {normal (z up), d, inliers}."""
    try:
        import open3d as o3d
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc = pc.voxel_down_sample(0.01)
        (a, b, c, d), inl = pc.segment_plane(thr, 3, iters)
        n = np.array([a, b, c])
        ninl = len(inl)
    except ImportError:
        rng = np.random.default_rng(seed)
        best = (0, None)
        for _ in range(iters):
            s = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            k = int((np.abs((P - s[0]) @ n) < thr).sum())
            if k > best[0]:
                best = (k, (n, -n @ s[0]))
        ninl, (n, d) = best
    s = 1.0 if n[2] > 0 else -1.0
    n, d = n * s / np.linalg.norm(n), d * s / np.linalg.norm(n)
    return dict(normal=n, d=float(d), inliers=int(ninl))
