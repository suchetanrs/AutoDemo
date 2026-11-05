"""Task 6: grasp poses (plate, bowl) and the bin drop point from perception only.

Inputs, all available on the real rig too:
  - a capture dir (simulation/bridge/capture_frames.py): <cam>/{color.png, depth.npy, camera_info.json}
    (colour + depth intrinsics, camera pose in the world from the rig FK);
  - masks in the colour image (task 5 segmenter): <masks>/<cam>/<obj>_mask.png, or a dict;
  - the known object meshes perception/object_models/<obj>/ (visual OBJ + model.json).
Never reads <capture>/gt/ (scorer only) or any sim object pose.

Method (model-free + known-mesh refinement, CPU only):
  1. per camera: depth pixels -> 3D (depth K) -> projected into the colour image (colour K, same
     optical frame) -> kept if inside the eroded mask and not a depth edge -> world (camera pose);
     clouds of all views with enough mask pixels are fused; voxel + statistical outlier filter;
  2. table plane: RANSAC on the scene-camera points outside every mask -> the objects' base height;
  3. initial pose: plate / bin = PCA oriented box of the cloud (centre, yaw mod 180), bowl = circle
     fit of the rim; then ICP of the mesh (visible-side samples) with x, y, yaw free and the base on
     the table plane, from every yaw hypothesis (plate k*90 deg: the 3-compartment plate is
     asymmetric, the best fit picks the flip; bin 0/90; bowl symmetric, yaw fixed at 0);
  4. grasps = task 4's grasp definitions (object frame, tools/tests/table_clean_gt.py) mapped by the
     estimated pose: plate divider pinch beside the T-junction (then the other divider / rim
     candidates), bowl front-wall pinch 4 cm below the lip with the hand along the 25-deg wall;
     bin -> drop point = opening centre at rim height (+ the bin pose for drop planning);
  5. reachability of each grasp (+ 8 cm pre-grasp) for the right arm with planning/piperx_ik.py.

  from perception.pose.grasp_pose import estimate
  r = estimate(capture_dir, "plate", masks=masks_dir)
  r["grasp"]["T"]       # 4x4 TCP pose in the world (the 180-deg turn about its z is the same grasp)
  r["confidence"]       # 0..1;  r["T_obj"] the estimated object pose (bottom-centre frame)
  estimate(capture_dir, "bin", masks=masks_dir)["drop_point"]   # [x, y, z] world
CLI: python -m perception.pose.grasp_pose --capture DIR [--masks DIR] [--objects plate,bowl,bin] [--out DIR]
     (no --masks: segments the capture first; `./run.sh grasp-estimate CAPTURE [OUT]`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = os.environ.get("AUTODEMO_ROOT",
                      os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODELS = os.path.join(ROOT, "perception", "object_models")
OBJECTS = ("plate", "bowl", "bin", "cup")
PICKABLE = ("plate", "bowl", "cup")
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
# floor area used for the table plane: the lightbox's inner faces (planning/robot_description/rig_geometry.json, generated)
_GEO = os.path.join(ROOT, "planning", "robot_description", "rig_geometry.json")
LIGHTBOX = ({k: tuple(v) for k, v in json.load(open(_GEO))["lightbox_inner"].items() if k in "xy"}
            if os.path.exists(_GEO) else dict(x=(0.10, 1.00), y=(-0.69, 0.69)))
MIN_MASK_PX = 1500          # views with fewer mask pixels are ignored (image-edge slivers)
ERODE_PX = 3                # mask erosion in the colour image (mixed / flying pixels at edges)
EDGE_M, EDGE_REL = 0.005, 0.015   # depth edge: 3x3 depth range > EDGE_M + EDGE_REL * z (noise grows with z)
VOXEL = 0.003
TIP = 0.018                 # fingertips beyond the TCP (URDF: tcp 0.12, tips 0.138), as task 4
PLATE_TIP_CLEAR = 0.002     # task 4: fingertips 2 mm above the plate floor
PRE = 0.08                  # pre-grasp retreat along the approach (task 4)
RIM_GRASP_DEPTH = {"bowl": 0.04, "cup": 0.035}   # fingertips below the lip (= execution/pick_planner.py)


# ---------------------------------------------------------------- small math
def pose_matrix(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def T_xyz_yaw(x, y, z, yaw):
    return pose_matrix([x, y, z], Rz(yaw))


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def approach_R(z_axis, x_hint):
    """TCP frame with approach axis z and closing axis x as close to x_hint as possible (task 4)."""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, float) - z * (z @ x_hint)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def grasp_rot_err_deg(Ra, Rb):
    """Angle between two TCP orientations; a turn of 180 deg about the approach axis (z) is the
    same parallel-jaw grasp."""
    best = 180.0
    for F in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):
        R = Ra @ (Rb @ F).T
        best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))))
    return best


# ---------------------------------------------------------------- object models
class ObjectModel:
    """Known mesh (perception/object_models/<name>/): metadata + area-weighted surface samples that a camera
    above the table can see (faces not pointing down)."""

    def __init__(self, name, spacing=0.002, seed=0):
        d = os.path.join(MODELS, name)
        self.name = name
        self.meta = json.load(open(os.path.join(d, "model.json")))
        V, F = [], []
        for ln in open(os.path.join(d, self.meta["visual"])):
            if ln.startswith("v "):
                V.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith("f "):
                idx = [int(x.split("/")[0]) - 1 for x in ln.split()[1:]]
                F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
        V, F = np.array(V), np.array(F)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1) / 2
        nrm = cr / np.maximum(2 * area[:, None], 1e-12)
        keep = nrm[:, 2] > -0.3            # bottoms / overhang undersides are never seen from above
        a, b, c, area, nrm = a[keep], b[keep], c[keep], area[keep], nrm[keep]
        rng = np.random.default_rng(seed)
        n = max(30000, int(area.sum() / spacing ** 2))     # NN residual ~ spacing / 2 (bin: ~300k)
        f = rng.choice(len(area), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        self.pts = (1 - s)[:, None] * a[f] + (s * (1 - r2))[:, None] * b[f] + (s * r2)[:, None] * c[f]
        self.normals = nrm[f]
        self.tree = cKDTree(self.pts)
        self.size = np.array(self.meta["size"])


_MODELS = {}


def model(name):
    if name not in _MODELS:
        _MODELS[name] = ObjectModel(name)
    return _MODELS[name]


# ---------------------------------------------------------------- grasps (object frame, = task 4)
def object_grasps(name):
    """Task 4's grasp candidates in the object frame (execution/pick_planner.py Planner.rim_grasps),
    in its preference order: [(label, T_obj_tcp 4x4, outward normal n (obj frame))].
    The bowl is symmetric: its candidates are given at azimuths 0..345 (15 deg); bowl_front_grasp()
    gives the one facing the robot exactly."""
    m = model(name).meta
    out = []
    if name == "plate":
        L, W, H = m["size"]
        d, t = m["foot_inset"], m["wall"]
        h_tip = m["floor"] + PLATE_TIP_CLEAR
        dv = m["dividers"]["long"]
        for xo in (0.02, -0.02, 0.04, -0.04, 0.07, -0.07):
            out.append((f"divider{xo:+.2f}", np.array([xo, dv["y"], h_tip]), np.array([0, 0, -1.0]),
                        np.array([0, 1.0, 0])))
        edges = [((0, -1, 0), (1, 0, 0), W / 2, [0.0, 0.04, -0.04]),
                 ((0, 1, 0), (1, 0, 0), W / 2, [0.04, -0.04]),
                 ((-1, 0, 0), (0, 1, 0), L / 2, [0.0, 0.03, -0.03]),
                 ((1, 0, 0), (0, 1, 0), L / 2, [0.0, 0.03, -0.03])]
        for n, e, half, offs in edges:
            n, e = np.array(n, float), np.array(e, float)
            for off in offs:
                foot = n * (half - d - t / 2) + e * off
                top = n * (half - t / 2) + e * off + np.array([0, 0, H])
                app = (foot - top) / np.linalg.norm(foot - top)
                tip = top + app * (H - h_tip) / (-app[2])
                out.append((f"edge{tuple(int(v) for v in n)}{off:+.2f}", tip, app, n))
    elif name in RIM_GRASP_DEPTH:
        for az in range(0, 360, 15):
            out.append(_rim_grasp(m, math.radians(az), f"az{az}", RIM_GRASP_DEPTH[name]))
    else:
        return []
    return [(lab, pose_matrix(tip - app * TIP, approach_R(app, n)), n) for lab, tip, app, n in out]


def _rim_grasp(m, az, label, depth):
    """Bowl / cup wall pinch at azimuth az, fingertips depth below the lip, hand along the wall."""
    Rt, Rb, H, t = m["rim_outer_radius"], m["foot_radius"], m["depth"], m["wall"]
    h_tip = H - depth
    n = np.array([math.cos(az), math.sin(az), 0.0])
    top = n * (Rt - t / 2) + np.array([0, 0, H])
    foot = n * (Rb - t / 2)
    app = (foot - top) / np.linalg.norm(foot - top)
    tip = top + app * (H - h_tip) / (-app[2])
    return label, tip, app, n


def world_grasps(name, T_obj):
    """Grasp candidates in the world, task 4's order (dividers first, then rims facing the robot).
    Bowl / cup: the front grasp (outward normal = world -x, the side facing the arms), then +-15/30 deg."""
    if name in RIM_GRASP_DEPTH:
        m = model(name).meta
        yaw = yaw_of(T_obj[:3, :3])
        res = []
        for d in (0, 15, -15, 30, -30):
            lab, tip, app, n = _rim_grasp(m, math.pi - yaw + math.radians(d), f"front{d:+d}", RIM_GRASP_DEPTH[name])
            T_l = pose_matrix(tip - app * TIP, approach_R(app, n))
            res.append((lab, T_obj @ T_l, T_obj[:3, :3] @ n))
        return res
    res = [(lab, T_obj @ T_l, T_obj[:3, :3] @ n) for lab, T_l, n in object_grasps(name)]
    res.sort(key=lambda r: (not r[0].startswith("divider"), r[2][0]))
    return res


# ---------------------------------------------------------------- capture -> clouds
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
    """All valid, non-edge depth pixels -> (points in the colour optical frame Nx3, colour pixel
    coords (u, v) int Nx2)."""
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


def load_masks(masks, cam, h, w):
    """masks: dir (<dir>/<cam>/<obj>_mask.png) or {cam: {obj: HxW bool}} -> {obj: bool HxW}."""
    if isinstance(masks, dict):
        return {o: np.asarray(m, bool) for o, m in masks.get(cam, {}).items()}
    out = {}
    d = os.path.join(masks, cam)
    for obj in OBJECTS:
        p = os.path.join(d, f"{obj}_mask.png")
        if os.path.exists(p):
            m = np.array(Image.open(p).convert("L")) > 127
            if m.shape == (h, w):
                out[obj] = m
    return out


def exclusive_masks(ms):
    """Pixels claimed by several masks go to the smallest one (task S: a box prompt on the plate can
    swallow the cup standing on it; the smaller mask is the object in front). -> {obj: bool HxW}."""
    if len(ms) < 2:
        return ms
    out = {}
    for o, m in ms.items():
        m = m.copy()
        for o2, m2 in ms.items():
            if o2 != o and m2.sum() < m.sum():
                m &= ~m2
        out[o] = m
    return out


def capture_cams(capture):
    meta = os.path.join(capture, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))["cams"]
    return sorted(c for c in os.listdir(capture) if os.path.exists(os.path.join(capture, c, "depth.npy"))
                  or os.path.exists(os.path.join(capture, c, "depth.npz")))


class Scene:
    """Clouds of one capture: per object (fused over views) + the table plane."""

    def __init__(self, capture, masks, cams=None, scene_cam="cam_335lg", min_mask_px=MIN_MASK_PX):
        self.capture = capture
        self.views = {}
        self.clouds = {o: [] for o in OBJECTS}
        self.scene_cam = scene_cam
        self.used = {o: [] for o in OBJECTS}
        floor_pts = None
        for c in cams or capture_cams(capture):
            cam = load_cam(capture, c)
            h, w = cam["color_hw"]
            ms = exclusive_masks(load_masks(masks, c, h, w))
            P, uv = depth_points(cam)
            Pw = to_world(cam, P)
            any_mask = np.zeros(len(P), bool)
            for obj, m in ms.items():
                inside = m[uv[:, 1], uv[:, 0]]
                any_mask |= ndimage.binary_dilation(m, iterations=6)[uv[:, 1], uv[:, 0]]
                if m.sum() < min_mask_px:
                    continue
                me = ndimage.binary_erosion(m, iterations=ERODE_PX)
                sel = me[uv[:, 1], uv[:, 0]] & inside
                if sel.sum() >= 50:
                    self.clouds[obj].append(Pw[sel])
                    self.used[obj].append(f"{c}:{int(sel.sum())}")
            if c == scene_cam:
                fl = (~any_mask & (Pw[:, 0] > LIGHTBOX["x"][0]) & (Pw[:, 0] < LIGHTBOX["x"][1]) &
                      (Pw[:, 1] > LIGHTBOX["y"][0]) & (Pw[:, 1] < LIGHTBOX["y"][1]) & (np.abs(Pw[:, 2]) < 0.05))
                floor_pts = Pw[fl]
            self.views[c] = cam
        self.floor = fit_plane(floor_pts) if floor_pts is not None and len(floor_pts) > 500 else None

    def table_z(self, x, y):
        if self.floor is None:
            return 0.0                            # world floor (rig URDF) if no plane was found
        n, d = self.floor["normal"], self.floor["d"]
        return float(-(n[0] * x + n[1] * y + d) / n[2])

    def cloud(self, obj, cams=None):
        """Fused, cleaned cloud of obj (all used views, or only `cams`)."""
        parts = [P for P, u in zip(self.clouds[obj], self.used[obj]) if cams is None or u.split(":")[0] in cams]
        if not parts:
            return np.zeros((0, 3))
        return clean_cloud(np.vstack(parts))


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


def clean_cloud(P):
    """Voxel downsample + statistical outlier removal (Open3D; numpy fallback)."""
    try:
        import open3d as o3d
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc = pc.voxel_down_sample(VOXEL)
        pc, _ = pc.remove_statistical_outlier(20, 2.0)
        return np.asarray(pc.points)
    except ImportError:
        k = np.floor(P / VOXEL).astype(np.int64)
        _, idx = np.unique(k, axis=0, return_index=True)
        P = P[idx]
        dd, _ = cKDTree(P).query(P, 21)
        m = dd[:, 1:].mean(1)
        return P[m < m.mean() + 2 * m.std()]


# ---------------------------------------------------------------- registration
def icp_planar(P, mdl, T0, fix_yaw=False, dists=(0.04, 0.02, 0.01, 0.006, 0.004), iters=12):
    """ICP of the cloud P (world) onto the model surface; unknowns x, y, yaw (z fixed by T0 = the
    table height: objects rest on the table). Returns (T_world_obj, stats)."""
    T = T0.copy()
    for dmax in dists:
        for _ in range(iters):
            Pl = (P - T[:3, 3]) @ T[:3, :3]       # cloud in the object frame
            dd, idx = mdl.tree.query(Pl, distance_upper_bound=dmax)
            ok = np.isfinite(dd)
            if ok.sum() < 30:
                break
            A, B = Pl[ok][:, :2], mdl.pts[idx[ok]][:, :2]
            ca, cb = A.mean(0), B.mean(0)
            if fix_yaw:
                a = 0.0
            else:
                H = (A - ca).T @ (B - cb)
                a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            R2 = Rz(a)[:2, :2]
            t2 = cb - R2 @ ca
            D = np.eye(4)
            D[:2, :2], D[:2, 3] = R2, t2           # maps cloud (obj frame) toward the model
            T = T @ np.linalg.inv(D)
            if abs(a) < 1e-5 and np.linalg.norm(t2) < 1e-5:
                break
    Pl = (P - T[:3, 3]) @ T[:3, :3]
    dd, _ = mdl.tree.query(Pl)
    stats = dict(rmse_inl_mm=float(np.sqrt(np.mean(dd[dd < 0.005] ** 2)) * 1000) if (dd < 0.005).any() else None,
                 inlier_5mm=float((dd < 0.005).mean()), trunc_mean_mm=float(np.minimum(dd, 0.01).mean() * 1000),
                 median_mm=float(np.median(dd) * 1000), n=int(len(P)))
    return T, stats


def fit_z(P, mdl, T, span=0.012, step=0.001):
    """Base height of T by a 1-D search (truncated mean distance of P to the model surface)."""
    best = (np.inf, T)
    for dz in np.arange(-span, span + 1e-9, step):
        T2 = T.copy()
        T2[2, 3] += dz
        dd, _ = mdl.tree.query((P - T2[:3, 3]) @ T2[:3, :3])
        cost = float(np.minimum(dd, 0.01).mean())
        if cost < best[0]:
            best = (cost, T2)
    return best[1]


def pca_box(P):
    """Oriented box in xy: centre (mid of the 2..98 % extents along the principal axes), yaw of the
    long axis (mod 180 deg), extents."""
    xy = P[:, :2]
    c = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c).T))
    ax = V[:, np.argmax(w)]
    yaw = math.atan2(ax[1], ax[0])
    R2 = Rz(yaw)[:2, :2]
    L = (xy - c) @ R2
    lo, hi = np.percentile(L, 2, 0), np.percentile(L, 98, 0)
    centre = c + R2 @ ((lo + hi) / 2)
    return centre, yaw, hi - lo


def fit_circle(xy):
    """Algebraic (Kasa) circle fit -> centre, radius."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = s[:2]
    return c, float(math.sqrt(max(s[2] + c @ c, 0.0)))


def grid_hypotheses(P, mdl, c, z0, n=4):
    """Coarse search (yaw every 5 deg, centre +-2 cm in 1 cm steps) of the truncated mean distance:
    the n best distinct yaws as extra ICP starts. The plate is square since task M (0.21 x 0.21):
    its PCA axis is arbitrary and planar ICP from the four PCA starts converged 78 deg off on the
    nominal capture although the GT pose is the cost minimum."""
    Ps = P[np.random.default_rng(1).choice(len(P), min(len(P), 1500), replace=False)]
    cand = []
    for yd in range(0, 360, 5):
        for dx in (-0.02, -0.01, 0.0, 0.01, 0.02):
            for dy in (-0.02, -0.01, 0.0, 0.01, 0.02):
                T = T_xyz_yaw(c[0] + dx, c[1] + dy, z0, math.radians(yd))
                dd, _ = mdl.tree.query((Ps - T[:3, 3]) @ T[:3, :3], distance_upper_bound=0.01)
                cand.append((float(np.minimum(dd, 0.01).mean()), yd, T))
    cand.sort(key=lambda r: r[0])
    out = []
    for cost, yd, T in cand:
        if all(abs(wrap(math.radians(yd - y2))) > math.radians(20) for _, y2 in out):
            out.append((T, yd))
        if len(out) == n:
            break
    return [(f"grid{yd:+d}", T) for T, yd in out]


def register(obj, P, z0, P_init=None):
    """Pose of obj from its cloud P: initial guess(es) from P_init (default P; the scene camera's
    full view: a close-up wrist view alone biases the box / circle) + planar ICP on P from every
    hypothesis; returns the hypotheses best first (T, stats) and the initial-guess info."""
    mdl = model(obj)
    hyps = []
    info = {}
    if len(P) > 8000:                       # ICP cost; 8k points still cover every surface densely
        P = P[np.random.default_rng(0).choice(len(P), 8000, replace=False)]
    Pi = P if P_init is None or len(P_init) < 80 else P_init
    if obj == "cup":
        # the cup may stand on the plate (task S): base height from the rim instead of the table plane
        # (refined by fit_z after the planar ICP), centre from a circle fit of the rim band
        rim = float(np.percentile(Pi[:, 2], 99.5))
        z0 = rim - mdl.meta["depth"]
        top = Pi[Pi[:, 2] > rim - 0.012]
        c, r = fit_circle(top[:, :2]) if len(top) > 20 else (Pi[:, :2].mean(0), 0.0)
        info.update(rim_z=round(rim, 4), rim_circle_centre=c.round(4).tolist(), rim_circle_radius=round(r, 4))
        hyps.append(("yaw fixed (symmetric)", T_xyz_yaw(c[0], c[1], z0, 0.0)))
    elif obj == "bowl":
        top = Pi[Pi[:, 2] > Pi[:, 2].max() - 0.012]
        c, r = fit_circle(top[:, :2]) if len(top) > 20 else (Pi[:, :2].mean(0), 0.0)
        info.update(rim_circle_centre=c.round(4).tolist(), rim_circle_radius=round(r, 4))
        hyps.append(("yaw fixed (symmetric)", T_xyz_yaw(c[0], c[1], z0, 0.0)))
    else:
        c, yaw, ext = pca_box(Pi)
        info.update(pca_centre=c.round(4).tolist(), pca_yaw_deg=round(math.degrees(yaw), 1),
                    pca_extent=ext.round(4).tolist())
        ks = (0, 1, 2, 3) if obj == "plate" else (0, 1)
        for k in ks:
            hyps.append((f"pca{k * 90:+d}", T_xyz_yaw(c[0], c[1], z0, yaw + k * math.pi / 2)))
        if obj == "plate":
            hyps += grid_hypotheses(P, mdl, c, z0)
    res = []
    for lab, T0 in hyps:
        T, st = icp_planar(P, mdl, T0, fix_yaw=(obj in ("bowl", "cup")))
        if obj == "cup":
            T = fit_z(P, mdl, T)
            T, st = icp_planar(P, mdl, T, fix_yaw=True, dists=(0.006, 0.004))
        res.append(dict(label=lab, T=T, stats=st, yaw_deg=round(math.degrees(yaw_of(T[:3, :3])), 2)))
    res.sort(key=lambda r: r["stats"]["trunc_mean_mm"])
    return res, info


def confidence(obj, best, second, n_pts):
    """Heuristic 0..1: fit quality (inliers within 5 mm), number of points and, for the plate,
    how clearly the chosen yaw hypothesis beats the next distinct one."""
    st = best["stats"]
    c = min(1.0, st["inlier_5mm"] / 0.8) * min(1.0, n_pts / 300)
    if second is not None and obj == "plate":
        dyaw = abs(wrap(math.radians(best["yaw_deg"] - second["yaw_deg"])))
        if dyaw > math.radians(20):            # a different flip, not the same optimum
            margin = second["stats"]["trunc_mean_mm"] - st["trunc_mean_mm"]
            c *= min(1.0, max(0.0, margin / 0.3))   # ~0.5 mm on clean sim depth, ~0.3 mm at 2-4 mm noise
    return round(float(c), 3)


# ---------------------------------------------------------------- reachability (task 3/4 numeric IK)
_KIN = {}
SEEDS = [[-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405], [0.3, 2.0, -0.9, 0.5, 0.0, -1.3],
         [0.9, 1.9, -0.5, 0.1, 0.2, -0.7], [1.27, 2.4, -1.8, 0.9, 0.4, -0.3], [-0.3, 1.9, -2.1, 1.45, -0.1, 1.3],
         [-0.2, 1.75, -1.9, 1.0, -0.1, -0.15], [0, 1.6, -1.4, 1.5, 0, 0]]   # = table_clean_gt.SEEDS


def reachable(T_tcp, arm="right"):
    """IK (no collision check; planning/piperx_ik.py, as task 4) for the grasp and its pre-grasp
    8 cm back along the approach. -> (bool, q_grasp or None)."""
    if arm not in _KIN:
        sys.path.insert(0, ROOT)
        from planning import piperx_kin as pk
        from planning.piperx_ik import ArmKin
        _KIN[arm] = ArmKin(pk.Rig(), arm)
    kin = _KIN[arm]
    q = kin.ik_multi(T_tcp, [np.array(s) for s in SEEDS])
    if q is None:
        return False, None
    T_g = kin.fk(q)
    T_pre = T_g.copy()
    T_pre[:3, 3] -= T_g[:3, 2] * PRE
    return kin.ik(T_pre, q) is not None, q


# ---------------------------------------------------------------- top level
def estimate(capture, obj, masks, scene: Scene | None = None, check_reach=True, arm="right"):
    """Grasp pose(s) (plate, bowl) or drop point (bin) of one object, world frame.
    Returns a dict: ok, T_obj (4x4 list), pose {x, y, z, yaw_deg}, confidence, cloud size, views,
    and grasps [{label, T, reachable}] + grasp (first reachable, task 4 order) or drop_point."""
    t0 = time.time()
    sc = scene or Scene(capture, masks)
    P = sc.cloud(obj)
    out = dict(object=obj, ok=False, views=sc.used[obj], n_points=int(len(P)))
    if len(P) < 80:
        out["error"] = f"too few points ({len(P)}) in the {obj} masks"
        return out
    c_xy = P[:, :2].mean(0)
    z0 = sc.table_z(*c_xy)
    res, info = register(obj, P, z0, sc.cloud(obj, cams=[sc.scene_cam]) if len(sc.used[obj]) > 1 else None)
    z_tab = z0
    best = res[0]
    T = best["T"]
    out.update(ok=True, T_obj=T.round(6).tolist(), table_z=round(z_tab, 4), init=info,
               base_above_table=round(float(T[2, 3]) - z_tab, 4), size=[round(v, 4) for v in model(obj).size],
               pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4), z=round(float(T[2, 3]), 4),
                         yaw_deg=round(math.degrees(yaw_of(T[:3, :3])), 2)),
               fit=best["stats"], hypotheses=[dict(label=r["label"], yaw_deg=r["yaw_deg"], **r["stats"]) for r in res],
               confidence=confidence(obj, best, res[1] if len(res) > 1 else None, len(P)))
    if obj == "bin":
        m = model("bin").meta
        dp = T @ np.array([0, 0, m["rim_height"], 1.0])
        out["drop_point"] = dp[:3].round(4).tolist()
        out["opening"] = m["inner_top"]
    else:
        gl = []
        for lab, Tg, _ in world_grasps(obj, T):
            g = dict(label=lab, T=Tg.round(6).tolist())
            if check_reach:
                ok, q = reachable(Tg, arm)
                g.update(reachable=bool(ok), q=None if q is None else np.round(q, 4).tolist())
            gl.append(g)
        out["grasps"] = gl
        pick = [g for g in gl if g.get("reachable", True)]
        out["grasp"] = pick[0] if pick else gl[0]
        if not pick:
            out["warning"] = "no reachable grasp candidate (IK)"
    out["runtime_s"] = round(time.time() - t0, 3)
    return out


def in_bin(sc, res, obj):
    """Task 7: is obj (its fused cloud) inside the estimated bin's outer footprint, i.e. already
    cleared? None when obj or the bin was not found. Uses the cloud, not obj's pose estimate
    (that assumes the object stands on the table)."""
    b = res.get("bin") or {}
    P = sc.cloud(obj)
    if not b.get("ok") or len(P) < 80:
        return None
    T = np.array(b["T_obj"])
    hx, hy = model("bin").size[:2] / 2
    c = np.median((P - T[:3, 3]) @ T[:3, :3], axis=0)
    return bool(abs(c[0]) < hx and abs(c[1]) < hy)


def footprint_contains(T, size, xy, shrink=0.0):
    """Is the world point xy inside the oriented top footprint (size[0] x size[1]) of an object at T?"""
    d = T[:3, :3].T @ np.array([xy[0] - T[0, 3], xy[1] - T[1, 3], 0.0])
    return bool(abs(d[0]) <= size[0] / 2 - shrink and abs(d[1]) <= size[1] / 2 - shrink)


def relations(sc, res):
    """Task S: support relations between objects still on the table, from perception only:
    A on_top_of B when A's estimated centre lies inside B's estimated footprint, A's lowest points
    are no lower than B's base and no higher than 2 cm above B's top, and A is the smaller object
    (B carries A). -> [{subject, relation, object, evidence}] (A's estimated base height above the
    table is reported too; it is only ~3 mm for a cup standing in the plate)."""
    out = []
    objs = [o for o in PICKABLE if res.get(o, {}).get("ok") and not res[o].get("in_bin")]
    for a in objs:
        Pa = sc.cloud(a)
        if len(Pa) < 80:
            continue
        xy = np.array(res[a]["T_obj"])[:2, 3]
        z_lo = float(np.percentile(Pa[:, 2], 2))
        for b in objs:
            if b == a:
                continue
            Tb, sb = np.array(res[b]["T_obj"]), model(b).size
            if np.prod(model(a).size[:2]) >= np.prod(sb[:2]) or not footprint_contains(Tb, sb, xy):
                continue
            Pb = sc.cloud(b)
            top_b = float(np.percentile(Pb[:, 2], 98)) if len(Pb) else Tb[2, 3] + sb[2]
            if Tb[2, 3] - 0.005 <= z_lo <= top_b + 0.02:
                inside = float(np.mean([footprint_contains(Tb, sb, p) for p in Pa[::max(1, len(Pa) // 200), :2]]))
                out.append(dict(subject=a, relation="on_top_of", object=b,
                                evidence=dict(subject_xy=xy.round(4).tolist(), subject_cloud_inside_footprint=round(inside, 2),
                                              subject_low_z=round(z_lo, 4), object_top_z=round(top_b, 4),
                                              subject_base_above_table=res[a].get("base_above_table"))))
    return out


def estimate_all(capture, masks, objects=OBJECTS, check_reach=True):
    t0 = time.time()
    sc = Scene(capture, masks)
    t_cloud = time.time() - t0
    res = {o: estimate(capture, o, masks, scene=sc, check_reach=check_reach) for o in objects}
    res["_meta"] = dict(cloud_s=round(t_cloud, 3), total_s=round(time.time() - t0, 3),
                        floor=None if sc.floor is None else dict(normal=sc.floor["normal"].round(5).tolist(),
                                                                 d=round(sc.floor["d"], 5)))
    return res, sc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture", required=True)
    ap.add_argument("--masks", default="", help="dir with <cam>/<obj>_mask.png (task 5 output); "
                    "default: segment the capture now (task 5 segmenter, GPU) into OUT/masks")
    ap.add_argument("--seg-model", default="gdino-base+sam2.1-large+siglip")
    ap.add_argument("--objects", default=",".join(OBJECTS))
    ap.add_argument("--out", default="", help="write grasps.json (+ renders) here")
    ap.add_argument("--no-reach", action="store_true")
    a = ap.parse_args()
    masks = a.masks
    if not masks:
        from perception.capture_io import segment_capture
        from perception.segmentation.segmenter import make_segmenter
        masks = os.path.join(a.out or os.path.join(a.capture, "t6"), "masks")
        segment_capture(make_segmenter(a.seg_model), a.capture, masks)
    res, sc = estimate_all(a.capture, masks, a.objects.split(","), not a.no_reach)
    js = json.dumps(res, indent=1)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "grasps.json"), "w").write(js)
        from perception.pose.grasp_render import render_all
        render_all(sc, res, a.out)
    for o in a.objects.split(","):
        r = res[o]
        if not r["ok"]:
            print(f"{o}: FAILED {r.get('error')}")
            continue
        p = r["pose"]
        extra = (f"drop point {r['drop_point']}" if o == "bin" else
                 f"grasp {r['grasp']['label']} at {np.round(np.array(r['grasp']['T'])[:3, 3], 4).tolist()} "
                 f"reachable {r['grasp'].get('reachable')}")
        print(f"{o}: pose x {p['x']} y {p['y']} yaw {p['yaw_deg']} deg, conf {r['confidence']}, "
              f"{r['n_points']} pts from {r['views']}; {extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
