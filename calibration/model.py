"""Shared bits of calibration/ (laptop side, numpy + cv2 + yaml): SE(3) helpers, the rig's kinematic chains from our URDF
(planning/piperx_kin.py), the desk tags from tags.yaml, the capture folder format and tag detection.

Capture folder (written by capture.py on the rig, by synth.py offline, read by fit.py):
  cameras.json  {cam: {width, height, K[9], D[], model, frame_id}}            (colour camera_info as published)
  views.json    [{id, cam, arm, images: [jpg...], q: {left: [6], right: [6]}, q_cmd: {arm: [6]} | null, q_std: {...}, stamp}]
                arm = the arm that carries `cam` (null for the head cam); q = mean measured joints while the images were taken.
  img/*.jpg
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from planning import piperx_kin as pk  # noqa: E402

ARMS = ("left", "right")
WRIST_CAM = {"left": "cam_305g", "right": "cam_305g_b"}
HEAD_CAM = "cam_335lg"
HOME = np.array(pk.HOME)


# ---- SE(3) -----------------------------------------------------------------------------------------------------------
def rot(w):
    """Rotation matrix of a rotation vector."""
    w = np.asarray(w, float)
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3) + skew(w)
    k = w / a
    K = skew(k)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def logrot(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-9:
        return v / 2
    if a > math.pi - 1e-6:                      # 180 deg: axis from the symmetric part
        k = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k[1] *= 1 if R[0, 1] >= 0 else -1
        k[2] *= 1 if R[0, 2] >= 0 else -1
        return k * a
    return v * a / (2 * math.sin(a))


def se3(p):
    """[rx, ry, rz, tx, ty, tz] -> 4x4 (rotation vector, translation)."""
    T = np.eye(4)
    T[:3, :3] = rot(p[:3])
    T[:3, 3] = p[3:6]
    return T


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rz(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def pose_err(Ta, Tb):
    """(translation mm, rotation deg) between two 4x4."""
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1e3), pk.rot_err_deg(Ta[:3, :3], Tb[:3, :3])


def xyz_rpy(T):
    return [float(v) for v in T[:3, 3]], [float(v) for v in pk.matrix_rpy(T[:3, :3])]


# ---- rig ---------------------------------------------------------------------------------------------------------------
class Chains:
    """Both arms' chains, cameras and gravity model from our URDF (= the rig's tf_publisher URDF after RUF)."""

    def __init__(self, urdf=pk.URDF):
        self.urdf = urdf
        self.rig = rig = pk.Rig(urdf)
        T0 = self.T0 = rig.fk()
        self.base, self.org, self.lim, self.gb, self.cam, self.tcp, self.grav = {}, {}, {}, {}, {}, {}, {}
        for a in ARMS:
            js = [rig.joints[f"{a}_joint{i}"] for i in range(1, 7)]
            assert all(np.allclose(j["axis"], [0, 0, 1]) for j in js), "chain assumes joint axes = z"
            self.base[a] = T0[f"{a}_base_link"]
            self.org[a] = [j["origin"] for j in js]
            self.lim[a] = np.array([[j["lower"], j["upper"]] for j in js])
            self.gb[a] = inv(T0[f"{a}_link6"]) @ T0[f"{a}_gripper_base"]            # link6 -> gripper_base
            self.cam[a] = inv(T0[f"{a}_gripper_base"]) @ T0[f"{WRIST_CAM[a]}_color"]  # gripper_base -> colour optical
            self.tcp[a] = inv(T0[f"{a}_gripper_base"]) @ T0[f"{a}_tcp"]
            self.grav[a] = pk.ArmGravity(rig, a)
        self.head = T0[f"{HEAD_CAM}_color"]

    def links(self, arm, q, base=None, org=None):
        """World poses of link1..link6 for joints q (true joint angles); org: replacement joint origins."""
        T = self.base[arm] if base is None else base
        out = []
        for o, qi in zip(org or self.org[arm], q):
            T = T @ o @ rz(qi)
            out.append(T)
        return out

    def T_gb(self, arm, q, base=None, org=None):
        return self.links(arm, q, base, org)[-1] @ self.gb[arm]

    def tau(self, arm, q):
        """Gravity-compensation torques [N m] of joints 1..6 (grippers closed)."""
        return np.array(self.grav[arm].torques(list(q) + [0.0, 0.0])[:6])

    def ik(self, arm, T_goal, q0, iters=150, frame="gb"):
        """Damped least squares to a gripper_base (or tcp) pose; returns (q, pos err m, rot err deg)."""
        off = np.eye(4) if frame == "gb" else self.tcp[arm]
        q = np.array(q0, float)
        lo, hi = self.lim[arm][:, 0], self.lim[arm][:, 1]
        for _ in range(iters):
            L = self.links(arm, q)
            T = L[-1] @ self.gb[arm] @ off
            ep = T_goal[:3, 3] - T[:3, 3]
            w = logrot(T_goal[:3, :3] @ T[:3, :3].T)
            if np.linalg.norm(ep) < 1e-6 and np.linalg.norm(w) < 1e-6:
                break
            if _ == 60 and np.linalg.norm(ep) > 0.02:   # not converging: give up early (planner tries other seeds)
                break
            J = np.zeros((6, 6))
            for i in range(6):                     # joint i axis = z of the frame after origin i
                F = (L[i - 1] if i else self.base[arm]) @ self.org[arm][i]
                z, p = F[:3, 2], F[:3, 3]
                J[:3, i] = np.cross(z, T[:3, 3] - p)
                J[3:, i] = z
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[ep, w])
            n = np.abs(dq).max()
            q = np.clip(q + (dq * 0.3 / n if n > 0.3 else dq), lo, hi)
        return q, float(np.linalg.norm(ep)), math.degrees(float(np.linalg.norm(w)))


# ---- tags --------------------------------------------------------------------------------------------------------------
def load_tags(path=os.path.join(HERE, "tags.yaml")):
    """-> dict(size={id: m}, sheets={name: dict(ids, T_sheet_tag={id: 4x4}, T_nominal)}, desk_z)."""
    y = yaml.safe_load(open(path))
    L = y["board_layout_mm"]
    size, sheets = {}, {}
    for name, s in y["sheets"].items():
        ids = list(range(s["ids"][0], s["ids"][1] + 1))
        f = s["size"] / s["nominal_size"]               # printer scale of this sheet
        Ts = {}
        for i, tid in enumerate(ids):
            size[tid] = float(y.get("sizes", {}).get(tid, s["size"]))
            T = np.eye(4)
            if s["layout"] == "board":
                r, k = divmod(i, L["cols"])
                T[:2, 3] = [(k - (L["cols"] - 1) / 2) * L["pitch_x"] * f * 1e-3, (L["row0_dy"] - r * L["pitch_y"]) * f * 1e-3]
            Ts[tid] = T
        x, yy, yaw = s["nominal"]
        a = math.radians(yaw)
        Tn = np.eye(4)
        Tn[:3, :3] = np.array([[math.sin(a), math.cos(a), 0], [-math.cos(a), math.sin(a), 0], [0, 0, 1]])  # cols: page right, up, z
        Tn[:3, 3] = [x, yy, y["desk_z"]]
        sheets[name] = dict(ids=ids, T_sheet_tag=Ts, T_nominal=Tn)
    return dict(size=size, sheets=sheets, desk_z=y["desk_z"], family=y["family"])


def tag_corners(s):
    """Corners in the tag frame (x page right, y page up, z out of the paper) in OpenCV aruco order TL, TR, BR, BL."""
    h = s / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def nominal_tags(tags):
    """{id: T_world_tag} from the nominal sheet placement."""
    return {tid: sh["T_nominal"] @ T for sh in tags["sheets"].values() for tid, T in sh["T_sheet_tag"].items()}


# ---- cameras + detection -----------------------------------------------------------------------------------------------
def cam_KD(info):
    return np.array(info["K"], float).reshape(3, 3), np.array(info["D"], float)


def undistort(uv, K, D):
    """Pixels -> normalized pinhole coords (iterative, tight: the 305g rational model has k1 = -1.17)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    h = 1e-6
    for _ in range(8):                         # Newton on project(n) = uv (OpenCV's own iteration stops early at the edges)
        f0 = _proj_n(n, K, D)
        e = uv - f0
        if np.abs(e).max() < 1e-6:
            break
        jx = (_proj_n(n + [h, 0], K, D) - f0) / h
        jy = (_proj_n(n + [0, h], K, D) - f0) / h
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        n = n + np.c_[(jy[:, 1] * e[:, 0] - jy[:, 0] * e[:, 1]) / det, (-jx[:, 1] * e[:, 0] + jx[:, 0] * e[:, 1]) / det]
    return n


def _proj_n(n, K, D):
    return project(np.c_[n, np.ones(len(n))], K, D)


def project(Pc, K, D):
    uv, _ = cv2.projectPoints(np.asarray(Pc, float).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)


def _detector():
    if tuple(int(v) for v in cv2.__version__.split(".")[:2]) < (4, 7):
        print(f"WARNING: OpenCV {cv2.__version__}: its aruco AprilTag detector finds far fewer tags (real head-cam frame: 30 vs 40"
              " of 40 at 2x). Use OpenCV >= 4.7 (CALPY in calibration/README.md).")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    p = cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "DetectorParameters") and hasattr(cv2.aruco, "ArucoDetector") \
        else cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # (other parameters: OpenCV defaults)
    if hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)[:2]
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)[:2]


_DET = None


def detect(gray, ids_known, upscale=1.0):
    """{id: (4, 2) corners px (TL, TR, BR, BL)} for known ids. upscale > 1: detect on a resized image (small far tags:
    the head cam misses ~18 px tags at native resolution), corners scaled back to the original pixels."""
    global _DET
    _DET = _DET or _detector()
    if upscale != 1.0:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    corners, ids = _DET(gray)
    # pixel centres: x_orig = (x_up + 0.5) / s - 0.5
    corners = [(c + 0.5) / upscale - 0.5 for c in corners] if upscale != 1.0 and ids is not None else corners
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        if int(i) in ids_known and int(i) not in out:
            out[int(i)] = c.reshape(4, 2).astype(float)
    return out


def load_capture(d):
    cams = json.load(open(os.path.join(d, "cameras.json")))
    views = json.load(open(os.path.join(d, "views.json")))
    return cams, views


HEAD_UPSCALE = 2.0


def detect_view(d, view, ids_known):
    """Detect in every image of a view (head cam upscaled HEAD_UPSCALE x); average the corners of tags seen in at least
    half of the images."""
    acc = {}
    for f in view["images"]:
        g = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        for tid, c in detect(g, ids_known, HEAD_UPSCALE if view["cam"] == HEAD_CAM else 1.0).items():
            acc.setdefault(tid, []).append(c)
    n = len(view["images"])
    return {tid: np.mean(cs, 0) for tid, cs in acc.items() if len(cs) * 2 >= n}


def nominal_cameras():
    """cameras.json-style intrinsics of the three colour cameras from planning/robot_description/cameras.yaml (real camera_info)."""
    y = yaml.safe_load(open(os.path.join(pk.DESC, "cameras.yaml")))["cameras"]
    out = {}
    for cam, c in y.items():
        k = c["color"]
        out[cam] = dict(width=k["width"], height=k["height"], K=[k["fx"], 0, k["cx"], 0, k["fy"], k["cy"], 0, 0, 1],
                        D=list(k["d"]), model=k["distortion_model"], frame_id=f"{cam}_color")
    return out
