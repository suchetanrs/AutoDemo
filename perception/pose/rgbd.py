"""RGB-D geometry for step 1 (any object): calibrated cameras of one synchronized set (perception/ros_capture.Frames:
depth in m, colour + depth K, camera poses by URDF FK at the joint states) -> world points, and the table plane."""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import ndimage

from assets import ASSETS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = str(ASSETS)
# floor area used for the table plane: the lightbox's inner faces (planning/robot_description/rig_geometry.json, generated)
LIGHTBOX = {k: tuple(v) for k, v in json.load(open(os.path.join(ROOT, "planning", "robot_description", "rig_geometry.json")))
            ["lightbox_inner"].items() if k in "xy"}
EDGE_M, EDGE_REL = 0.005, 0.015   # depth edge: 3x3 depth range > EDGE_M + EDGE_REL * z (noise grows with z)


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


def capture_cams(frames):
    """Cameras of the set that have depth."""
    return [c for c in frames.names() if frames[c].get("depth") is not None]


def fit_plane(P, thr=0.004, iters=300):
    """RANSAC plane (Open3D) -> {normal (z up), d, inliers}."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc = pc.voxel_down_sample(0.01)
    (a, b, c, d), inl = pc.segment_plane(thr, 3, iters)
    n = np.array([a, b, c])
    ninl = len(inl)
    s = 1.0 if n[2] > 0 else -1.0
    n, d = n * s / np.linalg.norm(n), d * s / np.linalg.norm(n)
    return dict(normal=n, d=float(d), inliers=int(ninl))
