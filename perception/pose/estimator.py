"""Generic 6D pose of any known mesh: (rgb, depth, K, mask, mesh) -> pose of the mesh frame.

No object names and no per-object branches in this file: everything object-specific comes from
assets/objects.yaml (mesh dir, prompt, instances, symmetry, up_axis) and the model dir's model.json
(colours for render-and-compare). A new asset = a model dir + one objects.yaml entry.

Pipeline (estimate_capture, one capture = several calibrated RGB-D cameras + instance masks <cam>/<key>[_i]_mask.png):
  1. per (camera, instance mask): a learned model-based registration (NVlabs FoundationPose,
     252 render-and-compare hypotheses, refined and scored; GPU image autodemo-perception-pose) on the colour image, the
     depth registered into it and the mask -> the best few hypotheses in the camera frame -> world (camera pose);
  2. every hypothesis: short generic 6-DoF point-to-plane ICP of the mesh on the object's cloud fused over all cameras
     (depth inside that object's masks, normals facing the camera that saw the point);
  3. score = depth consistency of the posed mesh rendered into every camera (agreeing / (agreeing + seen-through));
     mask check (perception/pose/mask_check.py): the posed mesh's silhouette vs the object's 2D instance mask in every
     camera that has one (IoU, precision, recall); a hypothesis below perception/config.yaml mask_check.min_score is
     rejected (the next hypothesis / mask is tried);
     candidates of one object from all cameras/masks are clustered by position (one cluster = one physical instance:
     instance masks are not matched across cameras) and the best of each cluster is kept (up to `instances`);
  4. symmetry canonicalisation from the metadata (canonicalize): z_continuous -> mesh x closest to world x;
     z_discrete N -> yaw folded into (-180/N, 180/N]; none -> unchanged.
Objects with an objects.yaml `pose_part` (an opaque part of an object whose rest breaks depth, e.g. a clear body; on when
perception/config.yaml pose_part.enabled, default on; $POSE_PART=0 off): steps 1-3 run on the PART (its own masks
<cam>/part/<key>[_i]_mask.png from the part prompt, its mesh = one visual mesh of the model dir, in the object frame);
every part hypothesis is expanded into the object poses the part cannot tell apart (part_candidates: turns about the
part axis, end-over-end flip, part x / y as the axis, all about the part centre), each one scored with the FULL mesh by
the mask check against the object's masks united with the part masks; the best is kept (below the mask threshold, or
a full-mesh depth consistency < POSE_MIN_SCORE, i.e. unsettled: rejected), then refined by the ICP of the full mesh on
the object's cloud if the mask check agrees at least as well
and the part stays within pose_part.refine_tol_m / refine_tol_deg. The object's normal (full mesh) path runs too and
challenges each part-path instance by mask IoU (merge_paths); no part masks for an object -> only the normal path.
Never reads <capture>/gt/ or any sim object pose.

  from perception.pose.estimator import estimate_capture, load_specs
  specs, scenes = load_specs()
  res = estimate_capture(frames, masks_dir, scenes["<scene>"])    # frames: perception/ros_capture.Frames -> {instance key: result}
"""
from __future__ import annotations

import functools
import json
import math
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from perception.pose import mask_check, rgbd

MODELS = rgbd.MODELS
OBJECTS_YAML = os.path.join(MODELS, "objects.yaml")
FP_DIR = os.environ.get("FOUNDATIONPOSE_DIR", "/opt/FoundationPose")
MIN_MASK_PX = 150           # instance masks with fewer pixels (colour image) are not registered
MIN_DEPTH_PX = 50           # ... or with fewer valid depth pixels inside
TOP_K = 3                   # hypotheses per registration that get the ICP polish + scoring
MIN_SCORE = float(os.environ.get("POSE_MIN_SCORE", "0.6"))   # depth consistency below this = not that object
MASK_DEPTH_DILATE = int(os.environ.get("POSE_MASK_DEPTH_DILATE", "8"))   # px; -1 = full depth to the registration
ICP_DISTS = (0.010, 0.006, 0.004, 0.003, 0.002)
_PCFG = yaml.safe_load(open(os.path.join(rgbd.ROOT, "perception", "config.yaml"))).get("pose_part") or {}
PART_ENABLED = os.environ.get("POSE_PART", "1" if _PCFG.get("enabled") else "0") == "1"
PART_REFINE_M = float(_PCFG.get("refine_tol_m", 0.03))
PART_REFINE_DEG = float(_PCFG.get("refine_tol_deg", 30.0))
PART_REFINE_IOU = float(_PCFG.get("refine_iou_drop", 0.05))
PART_IOU_TIE = float(_PCFG.get("iou_tie", 0.1))


# ---------------------------------------------------------------- config + meshes
def load_specs(path=OBJECTS_YAML, scene=None):
    """objects.yaml -> ({key: spec with defaults}, {scene: [keys]}). A scene given as {key: n} sets those instance counts
    in the specs returned for `scene=` that scene."""
    y = yaml.safe_load(open(path))
    specs = {}
    for k, v in (y.get("objects") or {}).items():
        v = dict(v or {})
        v.setdefault("model", k)
        v.setdefault("instances", 1)
        v.setdefault("symmetry", "none")
        v.setdefault("up_axis", "z")
        v.setdefault("prompt", [k])
        specs[k] = v
    scenes = y.get("scenes") or {}
    for k, n in (scenes.get(scene) or {}).items() if isinstance(scenes.get(scene), dict) else ():
        specs[k]["instances"] = int(n)
    return specs, {s: list(v) for s, v in scenes.items()}


def read_obj(path):
    V, F = [], []
    for ln in open(path):
        if ln.startswith("v "):
            V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("f "):
            idx = [int(x.split("/")[0]) - 1 for x in ln.split()[1:]]
            F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F, np.int64)


class Mesh:
    """A model dir: vertices / faces / per-vertex colours (model.json `visuals` parts or `visual` + colour_rgb), dense
    area-weighted surface samples with normals (all faces) in a KD-tree, size and diameter."""

    def __init__(self, model_dir, spacing=0.0015, seed=0, part=None):
        self.dir = model_dir if os.path.isabs(model_dir) else os.path.join(MODELS, model_dir)
        self.key = self.dir if part is None else f"{self.dir}:{part}"
        self.meta = json.load(open(os.path.join(self.dir, "model.json")))
        parts = self.meta.get("visuals") or [dict(mesh=self.meta["visual"], colour_rgb=self.meta.get("colour_rgb", [0.6] * 3))]
        if part is not None:          # one visual mesh of the model (objects.yaml pose_part), same frame as the model
            parts = [p for p in parts if p["mesh"] == part] or [dict(mesh=part, colour_rgb=self.meta.get("colour_rgb", [0.6] * 3))]
        V, F, C = [], [], []
        for p in parts:
            v, f = read_obj(os.path.join(self.dir, p["mesh"]))
            F.append(f + sum(len(x) for x in V))
            V.append(v)
            C.append(np.tile(np.asarray(p.get("colour_rgb", [0.6] * 3), float)[:3], (len(v), 1)))
        self.V, self.F, self.C = np.vstack(V), np.vstack(F), np.vstack(C)
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1) / 2
        ok = area > 1e-12
        a, b, c, cr, area = a[ok], b[ok], c[ok], cr[ok], area[ok]
        nrm = cr / (2 * area[:, None])
        rng = np.random.default_rng(seed)
        n = int(np.clip(area.sum() / spacing ** 2, 20000, 150000))
        f = rng.choice(len(area), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        self.pts = (1 - s)[:, None] * a[f] + (s * (1 - r2))[:, None] * b[f] + (s * r2)[:, None] * c[f]
        self.nrm = nrm[f]
        self.tree = cKDTree(self.pts)
        self.lo, self.hi = self.V.min(0), self.V.max(0)
        self.size = self.hi - self.lo
        self.centre = (self.lo + self.hi) / 2
        self.diameter = float(np.linalg.norm(self.size))


_MESHES = {}


def mesh(model_dir, part=None):
    if (model_dir, part) not in _MESHES:
        _MESHES[(model_dir, part)] = Mesh(model_dir, part=part)
    return _MESHES[(model_dir, part)]


# ---------------------------------------------------------------- small geometry
def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def axis_vec(up_axis):
    s = -1.0 if up_axis.startswith("-") else 1.0
    return s * np.eye(3)["xyz".index(up_axis[-1])]


def tilt_deg(T, up_axis="z"):
    """Angle of the mesh up axis from the horizontal plane [deg]: 90 = standing normally, 0 = lying."""
    a = T[:3, :3] @ axis_vec(up_axis)
    return math.degrees(math.asin(max(-1.0, min(1.0, a[2]))))


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def canonicalize(T, symmetry):
    """One member of the symmetry set (about the mesh z axis) per physical pose: none -> T; z_continuous -> mesh x as
    close to world x as possible (world y if the axis is along world x); {z_discrete: N} -> the turn k*360/N whose mesh
    x has the smallest world yaw (folded into (-180/N, 180/N])."""
    T = np.array(T, float)
    R = T[:3, :3]
    if symmetry in (None, "none"):
        return T
    z = R[:, 2]
    if symmetry == "z_continuous":
        ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
        x = ref - z * (z @ ref)
        x /= np.linalg.norm(x)
        R2 = np.column_stack([x, np.cross(z, x), z])
    else:
        n = int(symmetry["z_discrete"])
        best = None
        for k in range(n):
            Rk = R @ _Rz(2 * math.pi * k / n)
            yaw = abs(math.atan2(Rk[1, 0], Rk[0, 0]))
            if best is None or yaw < best[0] - 1e-9:
                best = (yaw, Rk)
        R2 = best[1]
    # rotation about the mesh z axis through the mesh origin (model frames: bottom centre, so the axis is the symmetry axis)
    out = T.copy()
    out[:3, :3] = R2
    return out


def sym_rot_err_deg(R, R_gt, symmetry):
    """Rotation error modulo the symmetry (scorer helper, same metadata as canonicalize)."""
    if symmetry in (None, "none"):
        return rot_angle_deg(R.T @ R_gt)
    if symmetry == "z_continuous":
        return math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 2] @ R_gt[:, 2])))))
    n = int(symmetry["z_discrete"])
    return min(rot_angle_deg((R @ _Rz(2 * math.pi * k / n)).T @ R_gt) for k in range(n))


# ---------------------------------------------------------------- one capture's views
class View:
    """One camera of a synchronized set (perception/ros_capture.Frames): colour image + depth registered into it, both at the depth resolution (colour K scaled),
    world pose, and the fused-cloud points (edge-filtered depth -> world)."""

    def __init__(self, frames, cam):
        self.name = cam
        c = frames[cam]
        self.T_world_cam = c["T_world_color"]
        h, w = c["color_hw"]
        self.s = s = min(1.0, c["depth"].shape[1] / w)
        self.hw = (int(round(h * s)), int(round(w * s)))
        K = np.array(c["Kc"], float)
        K[:2] *= s
        self.K = K
        rgb = Image.fromarray(c["rgb"])
        self.rgb = np.array(rgb.resize(self.hw[::-1], Image.BILINEAR)) if s < 1 else np.array(rgb)
        d = c["depth"]
        v, u = np.nonzero(d > 0)
        z = d[v, u]
        Kd = c["Kd"]
        P = np.column_stack([(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z])
        Tcd = c["T_color_depth"]
        P = P @ Tcd[:3, :3].T + Tcd[:3, 3]
        self.depth = self.zbuffer(P)
        Pe, uv = rgbd.depth_points(c)                 # edge-filtered, colour pixel coords at full colour resolution
        self.cloud = rgbd.to_world(c, Pe)
        self.cloud_uv = np.minimum((uv * s).astype(int), [self.hw[1] - 1, self.hw[0] - 1])
        self.centre = self.T_world_cam[:3, 3]

    def project(self, P_cam):
        z = P_cam[:, 2]
        u = np.round(self.K[0, 0] * P_cam[:, 0] / np.maximum(z, 1e-6) + self.K[0, 2]).astype(int)
        v = np.round(self.K[1, 1] * P_cam[:, 1] / np.maximum(z, 1e-6) + self.K[1, 2]).astype(int)
        ok = (z > 0.01) & (u >= 0) & (u < self.hw[1]) & (v >= 0) & (v < self.hw[0])
        return u, v, z, ok

    def zbuffer(self, P_cam):
        u, v, z, ok = self.project(P_cam)
        D = np.full(self.hw, np.inf)
        np.minimum.at(D, (v[ok], u[ok]), z[ok])
        D[~np.isfinite(D)] = 0.0
        return D

    def mask(self, m_full):
        """Colour-resolution bool mask -> this view's resolution."""
        if m_full.shape == self.hw:
            return m_full
        return np.array(Image.fromarray(m_full.astype(np.uint8) * 255).resize(self.hw[::-1], Image.NEAREST)) > 127


def load_masks(masks, cam):
    """<masks>/<cam>/<key>_mask.png -> {key: bool HxW} (every mask file; keys <object> or <object>_<i>)."""
    d = os.path.join(masks, cam)
    out = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith("_mask.png"):
                out[f[:-len("_mask.png")]] = np.array(Image.open(os.path.join(d, f)).convert("L")) > 127
    return out


def key_class(key, classes):
    base = key.rsplit("_", 1)
    return base[0] if len(base) == 2 and base[1].isdigit() and base[0] in classes else key


def exclusive(ms):
    """Pixels claimed by several masks go to the smallest mask (the object in front / inside)."""
    keys = sorted(ms, key=lambda k: ms[k].sum())
    out, taken = {}, None
    for k in keys:
        m = ms[k].copy() if taken is None else ms[k] & ~taken
        out[k] = m
        taken = ms[k].copy() if taken is None else taken | ms[k]
    return out


# ---------------------------------------------------------------- refinement + scoring (generic)
def icp_polish(T, mdl, P, C, dists=ICP_DISTS, iters=6, damping=1e-4):
    """6-DoF point-to-plane ICP of the mesh at T (world) onto the cloud P (world, Nx3; C = centre of the camera that saw
    each point): cloud -> nearest mesh sample whose normal faces that camera. Returns (T, stats)."""
    T = np.array(T, float)
    if len(P) < 30:
        return T, dict(n=int(len(P)), inlier=0.0, rmse_mm=None)
    for dmax in dists:
        for _ in range(iters):
            R, t = T[:3, :3], T[:3, 3]
            Pl = (P - t) @ R                      # cloud in the mesh frame
            Vl = (C - t) @ R - Pl                 # toward the camera, mesh frame
            dd, idx = mdl.tree.query(Pl, k=6, distance_upper_bound=dmax, workers=-1)
            ok = np.isfinite(dd)
            idx_c = np.where(ok, idx, 0)
            face = (mdl.nrm[idx_c] * Vl[:, None, :]).sum(-1) > 0
            good = ok & face
            j = np.argmax(good, axis=1)
            has = good[np.arange(len(Pl)), j]
            if has.sum() < 30:
                break
            p = Pl[has]
            q = mdl.pts[idx_c[has, j[has]]]
            n = mdl.nrm[idx_c[has, j[has]]]
            # moving the cloud by (w, v) in the mesh frame: residual ((p + w x p + v) - q) . n
            A = np.hstack([np.cross(p, n), n])
            b = ((q - p) * n).sum(1)
            x = np.linalg.solve(A.T @ A + damping * len(p) * np.eye(6), A.T @ b)
            w, v = x[:3], x[3:]
            th = np.linalg.norm(w)
            Rd = np.eye(3) if th < 1e-12 else _rodrigues(w / th, th)
            D = np.eye(4)
            D[:3, :3], D[:3, 3] = Rd, v           # cloud (mesh frame) -> moved cloud
            T = T @ np.linalg.inv(D)
            if th < 1e-5 and np.linalg.norm(v) < 1e-5:
                break
    Pl = (P - T[:3, 3]) @ T[:3, :3]
    dd, _ = mdl.tree.query(Pl, workers=-1)
    inl = dd < 0.004
    return T, dict(n=int(len(P)), inlier=round(float(inl.mean()), 3),
                   rmse_mm=round(float(np.sqrt(np.mean(dd[inl] ** 2)) * 1000), 2) if inl.any() else None)


def _rodrigues(k, th):
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def depth_consistency(T, mdl, views, stride=2):
    """Render the posed mesh samples into every view (z-buffer) and compare with the observed depth: agree within
    max(5 mm, 1 % z); 'seen through' = observed depth behind the model surface (the model claims space that is
    empty). -> (agree / (agree + seen through), agree pixel count). Occluded pixels (observed in front) are ignored."""
    Pw = mdl.pts @ T[:3, :3].T + T[:3, 3]
    agree = viol = 0
    for v in views:
        Tc = np.linalg.inv(v.T_world_cam)
        Pc = Pw @ Tc[:3, :3].T + Tc[:3, 3]
        u, vv, z, ok = v.project(Pc)
        if ok.sum() < 20:
            continue
        hw = ((v.hw[0] + stride - 1) // stride, (v.hw[1] + stride - 1) // stride)
        Z = np.full(hw, np.inf)
        np.minimum.at(Z, (vv[ok] // stride, u[ok] // stride), z[ok])
        D = v.depth[::stride, ::stride]
        m = np.isfinite(Z) & (D > 0)
        tol = np.maximum(0.005, 0.01 * Z[m])
        dz = D[m] - Z[m]
        agree += int((np.abs(dz) < tol).sum())
        viol += int((dz > tol).sum())
    return (agree / max(agree + viol, 1)), agree


# ---------------------------------------------------------------- learned registration
class FoundationPoseBackend:
    """NVlabs FoundationPose (model-based registration), loaded once; one estimator per mesh (cached)."""

    def __init__(self, iteration=int(os.environ.get("POSE_FP_ITER", "5"))):
        sys.path.insert(0, FP_DIR)
        import logging
        import nvdiffrast.torch as dr
        import trimesh
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor   # noqa: E402 (FoundationPose repo)
        logging.getLogger().setLevel(logging.WARNING)
        self.trimesh, self.FP = trimesh, FoundationPose
        self.scorer, self.refiner, self.glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
        self.iteration = iteration
        self.est = {}

    def _est(self, mdl):
        if mdl.key not in self.est:
            tm = self.trimesh.Trimesh(mdl.V, mdl.F, vertex_colors=np.clip(np.hstack([mdl.C, np.ones((len(mdl.C), 1))]) * 255,
                                      0, 255).astype(np.uint8), process=False)
            self.est[mdl.key] = self.FP(model_pts=tm.vertices, model_normals=tm.vertex_normals, mesh=tm, scorer=self.scorer,
                                        refiner=self.refiner, glctx=self.glctx, debug=0, debug_dir="/tmp/foundationpose_debug")
        return self.est[mdl.key]

    def register(self, mdl, rgb, depth, K, mask, top_k=TOP_K):
        """-> [(T_cam_obj 4x4, score)] best first (distinct hypotheses only)."""
        import torch
        est = self._est(mdl)
        est.register(K=K, rgb=rgb, depth=depth.astype(np.float32), ob_mask=mask.astype(bool), iteration=self.iteration)
        tf = est.get_tf_to_centered_mesh()        # register() keeps every hypothesis, best first, in est.poses / est.scores
        Ts = (torch.as_tensor(est.poses) @ tf).detach().cpu().numpy()
        sc = torch.as_tensor(est.scores).detach().cpu().numpy()
        out = []
        for T, s in zip(Ts, sc):
            if all(np.linalg.norm(T[:3, 3] - T2[:3, 3]) > 0.005 or rot_angle_deg(T[:3, :3].T @ T2[:3, :3]) > 10
                   for T2, _ in out):
                out.append((T.astype(float), float(s)))
            if len(out) == top_k:
                break
        return out


@functools.lru_cache(maxsize=1)
def foundationpose():
    return FoundationPoseBackend()


def crop_cloud(cloud, T, mdl, margin=0.02):
    """The cloud points within the posed mesh's bounding box + margin (other instances' points are not this object)."""
    P, C = cloud
    if len(P) == 0:
        return P, C
    Pl = (P - T[:3, 3]) @ T[:3, :3]
    ok = np.all((Pl > mdl.lo - margin) & (Pl < mdl.hi + margin), axis=1)
    return P[ok], C[ok]


def floor_plane(views, vm):
    """Table plane (scene geometry, for the planning-scene table box): RANSAC on every view's points outside all
    (dilated) masks, inside the lightbox footprint, within 5 cm of z = 0. -> {normal, d} or None."""
    L, P = rgbd.LIGHTBOX, []
    for v in views:
        any_m = np.zeros(v.hw, bool)
        for m in vm[v.name].values():
            any_m |= m
        any_m = ndimage.binary_dilation(any_m, iterations=6)
        Q = v.cloud[~any_m[v.cloud_uv[:, 1], v.cloud_uv[:, 0]]]
        P.append(Q[(Q[:, 0] > L["x"][0]) & (Q[:, 0] < L["x"][1]) & (Q[:, 1] > L["y"][0]) & (Q[:, 1] < L["y"][1])
                   & (np.abs(Q[:, 2]) < 0.05)])
    P = np.vstack(P) if P else np.zeros((0, 3))
    if len(P) < 500:
        return None
    f = rgbd.fit_plane(P[:: max(1, len(P) // 200000)])
    return dict(normal=np.round(f["normal"], 6).tolist(), d=round(float(f["d"]), 6))


def visible_agree(T, mdl, v):
    """Pixels of view v where the posed mesh is visible AND the observed depth agrees with it (the part of the image this
    pose explains), at v's resolution."""
    Tc = np.linalg.inv(v.T_world_cam) @ T
    Pc = mdl.pts @ Tc[:3, :3].T + Tc[:3, 3]
    u, vv, z, ok = v.project(Pc)
    Z = np.full(v.hw, np.inf)
    np.minimum.at(Z, (vv[ok], u[ok]), z[ok])
    Z = ndimage.grey_erosion(Z, size=3)            # fill the gaps between samples
    fin = np.isfinite(Z)
    out = np.zeros(v.hw, bool)
    out[fin] = (v.depth[fin] > 0) & (np.abs(v.depth[fin] - Z[fin]) < np.maximum(0.005, 0.01 * Z[fin]))
    return out


def polish(T, mdl, views, vm, obj, specs):
    """ICP on the gated cloud (gated_cloud); a coarse start that explains no mask uses every mask of the object inside
    the posed bbox first, then once more on the cloud gated at the refined pose."""
    P, C, used = gated_cloud(T, mdl, views, vm, obj, specs)
    if len(P) >= 100:
        return (*icp_polish(T, mdl, P, C), used)
    P, C, used = gated_cloud(T, mdl, views, vm, obj, specs, frac=0.0)
    T, st = icp_polish(T, mdl, P, C)
    P, C, used2 = gated_cloud(T, mdl, views, vm, obj, specs)
    if len(P) >= 100:
        T, st = icp_polish(T, mdl, P, C, dists=ICP_DISTS[2:])
        used = used2
    return T, st, used


def gated_cloud(T, mdl, views, vm, obj, specs, frac=0.3):
    """The object's cloud for the polish at pose T: in every view, the points of this object's masks that T explains
    (>= frac of the mask agrees with the posed mesh: a mislabelled mask or another instance's mask is not used),
    cropped to the posed bbox. -> (P, C, used views)."""
    P, C, used = [], [], []
    for v in views:
        vis = None
        for key, m in vm[v.name].items():
            if key_class(key, specs) != obj or m.sum() < MIN_MASK_PX:
                continue
            if vis is None and frac > 0:
                vis = visible_agree(T, mdl, v)
            if frac > 0 and (m & vis).sum() < frac * (m & (v.depth > 0)).sum():
                continue
            me = ndimage.binary_erosion(m, iterations=2)
            sel = me[v.cloud_uv[:, 1], v.cloud_uv[:, 0]]
            if sel.sum() >= 30:
                P.append(v.cloud[sel])
                C.append(np.tile(v.centre, (int(sel.sum()), 1)))
                used.append(f"{v.name}:{key}:{int(sel.sum())}")
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3)), used
    P, C = np.vstack(P), np.vstack(C)
    if len(P) > 20000:
        k = np.random.default_rng(0).choice(len(P), 20000, replace=False)
        P, C = P[k], C[k]
    P, C = crop_cloud((P, C), T, mdl)
    return P, C, used


def hyp_list(cands, n=12):
    return [dict(src=h["src"], consistency=h["consistency"], backend_score=h["backend_score"], icp=h["icp"],
                 T=h["T"].round(5).tolist(), T_backend=h["T0"].round(5).tolist(), t_reg=h["t_reg"], t_icp=h["t_icp"],
                 cloud=h["used"], own=h.get("own"), mask_score=h.get("mask_score"), mask_iou=h.get("mask_iou"),
                 mask_views=h.get("mask_views"),
                 mask_ok=h.get("mask_ok"), part=h.get("part")) for h in cands[:n]]


def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def part_candidates(T_part, pmdl, part, symmetry):
    """Object poses (world) a posed part cannot tell apart: R = A F Rz(k 360/turns) about the part's bbox centre, with
    F in {identity, end-over-end flip} (pose_part.flip, default on) and A in {identity, part x as the axis, part y as the
    axis} (pose_part.axis_swap, default on: a squat part's axis is ambiguous); duplicates under the object's symmetry
    dropped. The part mesh is in the object frame, so the identity candidate is T_part itself."""
    turns = int(part.get("turns", 4))
    Fs = [np.eye(3), _Rx(math.pi)] if part.get("flip", True) else [np.eye(3)]
    As = [np.eye(3), _Ry(math.pi / 2), _Rx(math.pi / 2)] if part.get("axis_swap", True) else [np.eye(3)]
    c = pmdl.centre
    out = []
    for A in As:
        for F in Fs:
            for k in range(turns):
                R = A @ F @ _Rz(2 * math.pi * k / turns)
                D = np.eye(4)
                D[:3, :3], D[:3, 3] = R, c - R @ c
                T = T_part @ D
                if all(np.linalg.norm(T[:3, 3] - T2[:3, 3]) > 1e-4
                       or sym_rot_err_deg(T[:3, :3], T2[:3, :3], symmetry) > 1.0 for T2 in out):
                    out.append(T)
    return out


def merge_part_masks(vm_cam, pm_cam, obj, specs, raw_cam=None):
    """One camera's masks for the full-mesh mask check of an object posed from its part: each part mask is united with
    the object's instance masks it lies in or that lie in it (overlap >= half the smaller mask: the segmenter can return
    one copy twice, whole and part only, and the check would match a pose to the part-only mask), else with the one it
    touches; a part mask touching none is not used (a part alone cannot judge the whole object's silhouette: it favours
    poses seen end-on); other objects' masks lose the part's pixels. Overlaps are measured on raw_cam (the masks before
    `exclusive`, which hands a whole-copy mask's part pixels to the smaller part-only mask, so the two no longer overlap)."""
    out = dict(vm_cam)
    for pk, p in pm_cam.items():
        if key_class(pk, specs) != obj:
            continue
        for k in list(out):
            if key_class(k, specs) != obj:
                out[k] = out[k] & ~p
        raw = raw_cam or {}
        mine = sorted(((int(raw.get(k, out[k]).sum()), k) for k in out if key_class(k, specs) == obj), reverse=True)
        same = [k for a, k in mine if (raw.get(k, out[k]) & p).sum() >= 0.5 * min(a, int(p.sum()))]
        if not same:
            pd = ndimage.binary_dilation(p, iterations=2)
            touch = sorted(((int((out[k] & pd).sum()), k) for _, k in mine), reverse=True)
            same = [touch[0][1]] if touch and touch[0][0] > 0 else []
        if same:
            u = p.copy()
            for k in same:
                u |= out.pop(k)
            out[same[0]] = u
    return out


def pose_from_part(Tp, pmdl, mdl, part, sp, views, vm, mvm, obj, specs, glctx, mask_min):
    """Object pose from a polished part pose: the best of part_candidates by the full-mesh mask check against the merged
    masks: of the candidates above the mask threshold (those with a full-mesh depth consistency >= POSE_MIN_SCORE if
    any), those within pose_part.iou_tie of the best mask IoU (IoU, not the
    score: a candidate buried in the support is mostly hidden, and its small visible silhouette keeps a high precision;
    the IoU is coarse where instance masks are missing or mismatched across views), the best by full-mesh depth
    consistency, then the full-mesh ICP on the object's cloud, kept only if
    the part stays within the pose_part refine tolerances, the mask score stays above the threshold and the mask IoU
    drops by at most pose_part.refine_iou_drop (2D masks are coarser than the depth ICP at the mm level). -> (T, mask check, info)."""
    cs = []
    for i, T in enumerate(part_candidates(Tp, pmdl, part, sp["symmetry"])):
        mc = mask_check.check(T, mdl, views, mvm, obj, specs, glctx, key_class)
        q = depth_consistency(T, mdl, views)[0]
        cs.append((mc["score"] is None or mc["score"] >= mask_min, mc["iou"] if mc["iou"] is not None else -1.0, q, i, T, mc))
    ok = [c for c in cs if c[0] and c[2] >= MIN_SCORE] or [c for c in cs if c[0]] or cs
    top = max(c[1] for c in ok)
    _, _, kq, i, T, mc = max((c for c in ok if c[1] >= top - PART_IOU_TIE), key=lambda c: (c[2], c[1]))
    # settled only if the full mesh's depth agrees (>= POSE_MIN_SCORE): a part registered off its object (floating above
    # it) can still pass the mask check with a turned candidate whose silhouette lies on other copies' masks
    seen = any(r["checked"] and r["key"] in vm.get(cam, {}) for cam, r in mc["views"].items())
    info = dict(T_part=Tp.round(5).tolist(), candidate=i, mask_score=mc["score"], mask_iou=mc["iou"], consistency=round(kq, 4),
                refined=False, object_mask_seen=seen, settled=kq >= MIN_SCORE)
    if not info["settled"] or (mc["score"] is not None and mc["score"] < mask_min):
        return T, mc, info
    Tr, st, used = polish(T, mdl, views, vm, obj, specs)
    c = pmdl.centre
    shift = float(np.linalg.norm((Tr[:3, :3] @ c + Tr[:3, 3]) - (T[:3, :3] @ c + T[:3, 3])))
    turn = sym_rot_err_deg(Tr[:3, :3], T[:3, :3], sp["symmetry"])
    mr = mask_check.check(Tr, mdl, views, mvm, obj, specs, glctx, key_class)
    info.update(refine_shift_mm=round(shift * 1000, 2), refine_turn_deg=round(turn, 2), refine_mask_score=mr["score"],
                refine_mask_iou=mr["iou"], refine_icp=st)
    # the mask is the referee: the full-mesh ICP (depth of the whole object, unreliable where the part was needed) may
    # move the part (a short part's position along its axis is weakly constrained by its own depth) as long as the
    # silhouette agrees at least as well
    if shift <= PART_REFINE_M and turn <= PART_REFINE_DEG and (mc["score"] is None or (
            (mr["score"] or 0) >= mask_min and (mr["iou"] or 0) >= mc["iou"] - PART_REFINE_IOU)):
        info["refined"] = True
        return Tr, mr, info
    return T, mc, info


def merge_paths(part_run, full_run, mdl, pmdl, views, mvm, obj, specs, glctx, n_inst):
    """Instances of an object with a part from both paths: each part-path instance, unless the full-mesh path posed the
    same copy (object centres, or part centres, within max(2 cm, diameter / 4); nearest pairs first) with a better mask
    IoU (full mesh vs the merged masks; higher by more than pose_part.iou_tie, or within it and a higher full-mesh depth
    consistency: a short part's axis can be off where the whole object is plainly visible); unmatched part-path instances unless they duplicate a kept copy; then
    full-path instances no kept one explains, up to `instances`. -> (kept, cands, number from the full path)."""
    (kp, cp), (kf, cf) = part_run, full_run
    d = max(0.02, 0.25 * mdl.diameter)

    def ctr(c):
        return c["T"][:3, :3] @ mdl.centre + c["T"][:3, 3]

    def pctr(c):          # where the part is (a part-path pose: the posed part; a full-path pose: its part)
        T = c.get("Treg") if c.get("part") else c["T"]
        return T[:3, :3] @ pmdl.centre + T[:3, 3]

    def dist(f, c):
        return min(np.linalg.norm(ctr(f) - ctr(c)), np.linalg.norm(pctr(f) - pctr(c)))

    def iou(c):
        if "_iou_m" not in c:
            c["_iou_m"] = mask_check.check(c["T"], mdl, views, mvm, obj, specs, glctx, key_class)["iou"]
        return -1.0 if c["_iou_m"] is None else c["_iou_m"]
    pairs = sorted((dist(f, c), i, j) for i, c in enumerate(kp) for j, f in enumerate(kf) if dist(f, c) < d)
    match, used = {}, set()
    for _, i, j in pairs:                         # nearest pairs first, one to one
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    out, n_full = [], 0
    for i, c in sorted(match.items()):
        f, ip = kf[c], (kp[i]["mask_iou"] if kp[i]["mask_iou"] is not None else -1.0)
        qp = depth_consistency(kp[i]["T"], mdl, views)[0]
        if iou(f) > ip + PART_IOU_TIE or (iou(f) >= ip - PART_IOU_TIE and f["consistency"] > qp):
            print(f"[pose_part] {obj}: full-mesh pose kept over the part's (mask iou {iou(f):.3f} vs {kp[i]['mask_iou']}, "
                  f"consistency {f['consistency']:.3f} vs {qp:.3f})", flush=True)
            out.append(f)
            n_full += 1
        else:
            out.append(kp[i])
    for i, c in enumerate(kp):                    # unmatched: kept unless it duplicates a kept copy
        if i not in match and all(dist(o, c) >= d for o in out):
            out.append(c)
    for j, f in enumerate(kf):
        if j not in used and len(out) < n_inst and all(dist(f, o) >= d for o in out):
            out.append(f)
            n_full += 1
    return out, cp + cf, n_full


def estimate_capture(frames, masks, objects, specs=None, cams=None, good=0.8):
    """All instances of `objects` (objects.yaml keys) in one synchronized camera set (perception/ros_capture.Frames).
    masks: dir <masks>/<cam>/<key>[_i]_mask.png; cams: cameras used (default every camera with depth).
    Instance masks are visited largest first; a mask that an accepted instance already explains (>= half of it) is not
    registered again; the search for a single-instance object stops at the first pose with consistency >= good.
    -> {instance key (key, or key_1.. when instances > 1): {ok, T_obj (4x4 list, world, canonical), pose{x,y,z,yaw_deg},
        tilt_deg, score, mask_score + mask_iou (mask check, lowest over the checked views), mask_views, n_points, views, size,
        hypotheses, runtime_s, object, model}}
       + "_meta" {views, views_s, per_object, floor, total_s}."""
    t0 = time.time()
    specs = specs or load_specs()[0]
    views = [View(frames, c) for c in (cams or rgbd.capture_cams(frames))]
    vmap = {v.name: v for v in views}
    t_views = time.time() - t0
    raw = {v.name: {k: v.mask(m) for k, m in load_masks(masks, v.name).items()} for v in views}
    vm = {c: exclusive(ms) for c, ms in raw.items()}
    pm = {v.name: exclusive({k: v.mask(m) for k, m in load_masks(masks, os.path.join(v.name, "part")).items()})
          for v in views} if PART_ENABLED else {v.name: {} for v in views}
    be = foundationpose()
    out, per_obj = {}, {}
    for obj in objects:
        t1 = time.time()
        sp = specs[obj]
        n_inst = int(sp["instances"])
        mdl = mesh(sp["model"])
        mask_min = mask_check.min_score(obj, specs)
        part = sp.get("pose_part") if PART_ENABLED else None
        if part and not any(key_class(k, specs) == obj and m.sum() >= MIN_MASK_PX for c in pm for k, m in pm[c].items()):
            part = None                                # part not segmented anywhere: the full mesh path
        # with a part: the part path AND the object's normal (full mesh) path, then merge_paths
        part0, runs = part, {}
        mvm_p = {c: merge_part_masks(vm[c], pm[c], obj, specs, raw[c]) for c in vm} if part0 else vm
        for part in ([part0, None] if part0 else [None]):
            # rmdl / rvm: the mesh registered, polished and depth-scored and its masks (the part's, or the object's own)
            rmdl, rvm = (mesh(sp["model"], part["mesh"]), pm) if part else (mdl, vm)
            mvm = mvm_p if part else vm
            cands, kept = [], []
            todo = sorted(((int((m & (vmap[c].depth > 0)).sum()), c, k) for c in rvm for k, m in rvm[c].items()
                           if key_class(k, specs) == obj and m.sum() >= MIN_MASK_PX), reverse=True)
            d_min = max(0.02, 0.5 * float(np.min(rmdl.size)))
            todo = [(npx, cam, key, rvm[cam][key]) for npx, cam, key in todo]
            while todo:
                npx, cam, key, m = todo.pop(0)
                if npx < MIN_DEPTH_PX:
                    continue
                v = vmap[cam]
                if any((m & visible_agree(k["Treg"], rmdl, v)).sum() >= 0.5 * npx for k in kept):
                    continue                               # already explained by an accepted instance
                t2 = time.time()
                # depth outside the (dilated) mask is zeroed for the registration: a neighbouring copy of the same object
                # inside the refiner's crop (copies side by side) otherwise attracts it; the polish uses the full cloud
                dm = v.depth * ndimage.binary_dilation(m, iterations=MASK_DEPTH_DILATE) if MASK_DEPTH_DILATE >= 0 else v.depth
                hy = be.register(rmdl, v.rgb, dm, v.K, m)
                t_reg = time.time() - t2
                mine = []
                for T, s in hy:
                    t2 = time.time()
                    Tw = v.T_world_cam @ T
                    Tp, st, used = polish(Tw, rmdl, views, rvm, obj, specs)
                    q, n_agree = depth_consistency(Tp, rmdl, views)
                    own = (m & visible_agree(Tp, rmdl, v)).sum() / npx
                    To, pinfo = Tp, None
                    if part:
                        To, mc, pinfo = pose_from_part(Tp, rmdl, mdl, part, sp, views, vm, mvm, obj, specs, be.glctx, mask_min)
                    else:
                        mc = mask_check.check(Tp, mdl, views, vm, obj, specs, be.glctx, key_class)
                    mok = (mc["score"] is None or mc["score"] >= mask_min) and (pinfo is None or pinfo["settled"])
                    mine.append(dict(T=To, Treg=Tp, T0=Tw, src=f"{cam}:{key}", backend_score=round(s, 4), consistency=round(q, 4),
                                     n_agree=n_agree, icp=st, used=used, own=round(float(own), 3), t_reg=round(t_reg, 3),
                                     t_icp=round(time.time() - t2, 3), mask_score=mc["score"], mask_iou=mc["iou"],
                                     mask_views=mc["views"], mask_ok=mok, part=pinfo))
                    per_view = ", ".join(f"{k} iou {r['iou']:.3f} p {r['precision']:.3f} r {r['recall']:.3f}"
                                         + ("" if r["checked"] else " (unchecked)") for k, r in mc["views"].items())
                    print(f"[mask_check] {obj}{' (from part)' if part else ''} {cam}:{key} consistency {q:.3f} mask_score {mc['score']} mask_iou {mc['iou']} "
                          f"[{per_view}] {'ok' if mok else f'REJECT (< {mask_min})'}", flush=True)
                mine = [c for c in mine if c["own"] >= 0.5] or mine
                if not mine:
                    continue
                cands += mine
                mine = [c for c in mine if c["mask_ok"]]      # silhouette disagrees with the masks: not that pose
                if not mine:
                    continue
                c = max(mine, key=lambda c: (c["consistency"], c["n_agree"]))
                if c["consistency"] < MIN_SCORE:
                    continue
                if n_inst > 1 and c["own"] < 0.7:
                    # one mask over several copies (merged instances): register again on the part this pose leaves unexplained.
                    # Only a residual at least a quarter smaller than the mask (a pose that explains none of it, e.g. one of
                    # another region, would queue the same mask again forever): the splits shrink and terminate.
                    res = m & ~ndimage.binary_dilation(visible_agree(c["Treg"], rmdl, v), iterations=3)
                    res = ndimage.binary_opening(res, iterations=2)
                    n_res = int((res & (v.depth > 0)).sum())
                    if max(MIN_DEPTH_PX, 0.25 * npx) <= n_res <= 0.75 * npx and res.sum() >= MIN_MASK_PX:
                        todo.insert(0, (n_res, cam, key + "~rest", res))
                ctr = c["Treg"][:3, :3] @ rmdl.centre + c["Treg"][:3, 3]
                near = [i for i, k in enumerate(kept) if np.linalg.norm(k["ctr"] - ctr) < d_min]
                c["ctr"], c["members"] = ctr, [c["src"]]
                if near:
                    k = kept[near[0]]
                    k["members"].append(c["src"])
                    if (c["consistency"], c["n_agree"]) > (k["consistency"], k["n_agree"]):
                        c["members"] = k["members"]
                        kept[near[0]] = c
                elif len(kept) < n_inst:
                    kept.append(c)
                if n_inst == 1 and kept and kept[0]["consistency"] >= good:
                    break
            runs["part" if part else "full"] = (kept, cands)
        part = part0
        if part:
            kept, cands, n_full = merge_paths(runs["part"], runs["full"], mdl, mesh(sp["model"], part["mesh"]), views, mvm_p, obj, specs, be.glctx, n_inst)
        kept.sort(key=lambda c: -c["consistency"])
        cands.sort(key=lambda c: (-c["consistency"], -c["n_agree"]))
        names = [obj] if n_inst == 1 else [f"{obj}_{i + 1}" for i in range(n_inst)]
        for name, c in zip(names, kept):
            T = canonicalize(c["T"], sp["symmetry"])
            out[name] = dict(ok=True, object=obj, model=sp["model"], T_obj=T.round(6).tolist(),
                             pose=dict(x=round(float(T[0, 3]), 4), y=round(float(T[1, 3]), 4), z=round(float(T[2, 3]), 4),
                                       yaw_deg=round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 2)),
                             tilt_deg=round(tilt_deg(T, sp["up_axis"]), 2), score=c["consistency"], icp=c["icp"],
                             mask_score=c["mask_score"], mask_iou=c["mask_iou"], mask_views=c["mask_views"],
                             n_points=c["icp"]["n"], views=c["used"], sources=c["members"],
                             size=[round(float(x), 4) for x in mdl.size], hypotheses=hyp_list(cands),
                             **({"part": c["part"]} if c.get("part") else {}))
        if not kept and n_inst == 1:
            out[obj] = dict(ok=False, object=obj, model=sp["model"], views=[], n_points=0,
                            hypotheses=hyp_list(cands),
                            error=f"no {obj} pose ({len(cands)} hypotheses, best consistency "
                                  f"{cands[0]['consistency'] if cands else None}, "
                                  f"{sum(not c['mask_ok'] for c in cands)} rejected by the mask check)")
        per_obj[obj] = dict(s=round(time.time() - t1, 3), registrations=len({c["src"] for c in cands}),
                            **({"from_part": len(kept) - n_full, "from_full": n_full} if part else {}))
        for name in names:
            if name in out:
                out[name]["runtime_s"] = per_obj[obj]["s"]
    out["_meta"] = dict(views=[v.name for v in views], views_s=round(t_views, 3), per_object=per_obj, floor=floor_plane(views, vm),
                        total_s=round(time.time() - t0, 3))
    return out
