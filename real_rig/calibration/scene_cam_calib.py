#!/usr/bin/env python3
"""Scene-camera (cam_335lg) extrinsic calibration for the real rig from AprilTags at known table positions.
Read-only on the rig: it only reads captures (or grabs one through real_rig/description/rig_live_dump.py: a throwaway --rm
container, subscriptions only). It never commands anything and never edits planning/robot_description/: it prints the
values to put into real_rig/description/measured.yaml (then run real_rig/description/gen_rig_description.py). See CALIBRATION.md.

Modes
  extrinsic  static tags (tag36h11) flat on the table at known world positions (TAGS yaml) -> T_world_cam_335lg_link,
             reprojection error, difference to rig_description, suggested measured.yaml values.
               scene_cam_calib.py extrinsic --tags tags.yaml --capture RAW_CAP [RAW_CAP ...] [--out DIR]
               scene_cam_calib.py extrinsic --tags tags.yaml --live [--rig HOST] [--out DIR]
  handeye    (for later; needs the user to move an arm by teleop / by hand) one tag rigidly on a gripper, N >= 8
             captures at different arm poses. eye-to-hand for the scene camera: the camera in the ARM'S base frame
             (= the camera-to-arm residual measured directly); eye-in-hand for a wrist camera: wrist mount -> camera.
               scene_cam_calib.py handeye --arm right --tag-id 7 --tag-size 0.06 --capture CAP1 ... [--camera cam_305g_b]
  selftest   synthetic images with tags at known poses through the same detection + solve (no rig, no files)

RAW_CAP = a capture dir of real_rig_grab.py / rig_grasp grab.py: meta_raw.json (camera_info, tf_static, joint_states)
+ <cam>_color.jpg. Host python3: numpy, PyYAML, OpenCV with aruco (4.6+).
"""
import argparse
import base64
import json
import math
import os
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from planning import piperx_kin as pk  # noqa: E402
from real_rig.description.gen_rig_description import T_of, live_cmd, rot_x, rot_y  # noqa: E402

CAM = "cam_335lg"
DICTS = {"tag36h11": cv2.aruco.DICT_APRILTAG_36h11, "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
         "aruco4x4": cv2.aruco.DICT_4X4_50}


# ------------------------------------------------------------------ detection / geometry
def detect(gray, family):
    d = cv2.aruco.getPredefinedDictionary(DICTS[family])
    if hasattr(cv2.aruco, "ArucoDetector"):            # OpenCV >= 4.7
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(gray)
    else:
        p = cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=p)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def marker_image(family, tag_id, px):
    d = cv2.aruco.getPredefinedDictionary(DICTS[family])
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, tag_id, px)
    return cv2.aruco.drawMarker(d, tag_id, px)


def tag_corners(size):
    """Tag frame: x = the printed tag's left -> right, y = bottom -> top, z out of the tag. OpenCV's corner
    order: top-left, top-right, bottom-right, bottom-left (of the black square)."""
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def table_tag_world(t, size, table_z):
    """World corners of a tag lying face up: centre (x, y[, z]), yaw = direction of the tag's +x in the world."""
    c = np.array([t["x"], t["y"], t.get("z", table_z)], float)
    a = math.radians(t.get("yaw_deg", 0.0))
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return tag_corners(size) @ R.T + c


def rodrigues_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.ravel(tvec)
    return T


def cam_link_angles(R):
    """Inverse of gen_rig_description's R = Rx(roll) Ry(pitch) Rz(yaw) (degrees)."""
    pitch = math.asin(max(-1.0, min(1.0, R[0, 2])))
    yaw = math.atan2(-R[0, 1], R[0, 0])
    roll = math.atan2(-R[1, 2], R[2, 2])
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


# ------------------------------------------------------------------ inputs
def load_capture(cap, cam=CAM):
    m = json.load(open(os.path.join(cap, "meta_raw.json")))
    info = m["cams"][cam]["color"]["info"]
    img = cv2.imread(os.path.join(cap, f"{cam}_color.jpg"))
    if img is None:
        raise SystemExit(f"{cap}: no {cam}_color.jpg")
    return dict(img=img, K=np.array(info["k"], float).reshape(3, 3), D=np.array(info["d"], float),
                tf={(t["parent"], t["child"]): T_of(t["xyz_wxyz"]) for t in m["tf_static"]},
                joints={a: dict(zip(js["name"], js["position"])) for a, js in m.get("joint_states", {}).items()},
                name=os.path.basename(os.path.normpath(cap)))


def grab_live(rig, out, cam=CAM):
    """One read-only capture: rig_live_dump.py --color CAM in a throwaway container on the rig."""
    cmd = live_cmd(rig)
    cmd[-1] = cmd[-1].replace("python3 -'", f"python3 - --color {cam}'")
    script = ROOT / "real_rig" / "description" / "rig_live_dump.py"
    res = subprocess.run(cmd, stdin=open(script), capture_output=True, text=True, timeout=150)
    if "@@RIG_DUMP_BEGIN@@" not in res.stdout:
        raise SystemExit(f"live grab failed (rc {res.returncode}):\n{res.stderr[-2000:]}")
    d = json.loads(res.stdout.split("@@RIG_DUMP_BEGIN@@\n", 1)[1].split("\n@@RIG_DUMP_END@@", 1)[0])
    cap = pathlib.Path(out) / "live_capture"
    cap.mkdir(parents=True, exist_ok=True)
    (cap / f"{cam}_color.jpg").write_bytes(base64.b64decode(d["color_jpeg"][cam]))
    ci = d["camera_info"][f"{cam}/color"]
    meta = {"wall": d["wall"], "cams": {cam: {"color": {"info": ci}}}, "tf_static": d["tf_static"],
            "joint_states": d["joint_states"]}
    (cap / "meta_raw.json").write_text(json.dumps(meta))
    return str(cap)


def rig_link_color(tf, urdf=None):
    """T_link_color of the scene camera: link -> depth (URDF) -> colour (tf_static)."""
    rig = pk.Rig(urdf) if urdf else pk.Rig()
    T = rig.fk_static
    T_ld = np.linalg.inv(T(f"{CAM}_link")) @ T(f"{CAM}_depth")
    T_dc = tf.get((f"{CAM}_depth", f"{CAM}_color"), np.linalg.inv(T(f"{CAM}_depth")) @ T(f"{CAM}_color"))
    return T_ld @ T_dc, rig


# ------------------------------------------------------------------ extrinsic
def solve_extrinsic(caps, tags_cfg, T_link_color, T_ref_link=None, draw_dir=None):
    fam, size = tags_cfg.get("family", "tag36h11"), float(tags_cfg["size"])
    table_z = float(tags_cfg.get("table_z", pk.GEOMETRY["bowl_table_z"]))
    known = {int(k): v for k, v in tags_cfg["tags"].items()}
    W, I, per = [], [], []
    K, D = caps[0]["K"], caps[0]["D"]
    for c in caps:
        det = detect(cv2.cvtColor(c["img"], cv2.COLOR_BGR2GRAY), fam)
        used = sorted(set(det) & set(known))
        per.append({"capture": c["name"], "detected": sorted(det), "used": used})
        for i in used:
            W.append(table_tag_world(known[i], size, table_z))
            I.append(det[i])
    n_tags = sum(len(p["used"]) for p in per)
    if n_tags < 2:
        raise SystemExit(f"need >= 2 known tags in view, got {n_tags}: {per}")
    W, I = np.vstack(W), np.vstack(I).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(W, I, K, D, flags=cv2.SOLVEPNP_SQPNP if hasattr(cv2, "SOLVEPNP_SQPNP")
                                  else cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(W, I, K, D, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    proj = cv2.projectPoints(W, rvec, tvec, K, D)[0].reshape(-1, 2)
    err = np.linalg.norm(proj - I, axis=1)
    T_color_world = rodrigues_T(rvec, tvec)
    T_world_color = np.linalg.inv(T_color_world)
    T_world_link = T_world_color @ np.linalg.inv(T_link_color)
    roll, pitch, yaw = cam_link_angles(T_world_link[:3, :3])
    res = {"n_tags": n_tags, "n_points": len(W), "reproj_rms_px": float(np.sqrt(np.mean(err ** 2))),
           "reproj_max_px": float(err.max()), "per_capture": per,
           "T_world_cam_335lg_link": T_world_link.tolist(),
           "link_xyz": [round(float(v), 5) for v in T_world_link[:3, 3]],
           "roll_deg": round(roll, 3), "pitch_deg": round(pitch, 3), "yaw_deg": round(yaw, 3),
           "optical_centre_above_table": round(float(T_world_color[2, 3] - table_z), 5)}
    if T_ref_link is not None:
        r0, p0, y0 = cam_link_angles(T_ref_link[:3, :3])
        res["vs_rig_description"] = {
            "dxyz_m": [round(float(v), 5) for v in T_world_link[:3, 3] - T_ref_link[:3, 3]],
            "droll_deg": round(roll - r0, 3), "dpitch_deg": round(pitch - p0, 3), "dyaw_deg": round(yaw - y0, 3),
            "rot_err_deg": round(pk.rot_err_deg(T_world_link[:3, :3], T_ref_link[:3, :3]), 3)}
    if draw_dir:
        img = caps[0]["img"].copy()
        for p, q in zip(I[:4 * len(per[0]["used"])], proj[:4 * len(per[0]["used"])]):
            cv2.circle(img, tuple(int(v) for v in p), 6, (0, 255, 0), 2)
            cv2.drawMarker(img, tuple(int(v) for v in q), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        cv2.imwrite(os.path.join(draw_dir, "extrinsic_check.png"), img)
    return res


def suggest_measured(res, arm_table_z):
    """measured.yaml scene_camera values that make gen_rig_description reproduce this extrinsic."""
    return {"pitch_deg": res["pitch_deg"], "roll_deg": res["roll_deg"],
            "note": f"link at {res['link_xyz']} (generator: x, y from tf_static, height from the lens); if x / y / "
                    f"yaw differ by more than ~1 cm / 0.5 deg from tf_static, the rig's URDF mount needs updating, "
                    f"or add an explicit override to gen_rig_description. Optical centre "
                    f"{res['optical_centre_above_table']:.4f} m above the table (arm table z {arm_table_z})."}


# ------------------------------------------------------------------ hand-eye
def handeye(caps, arm, tag_id, size, family, camera, rig):
    """eye-to-hand (scene camera, tag on the gripper) or eye-in-hand (wrist camera, tag fixed on the table)."""
    Rg, tg, Rt, tt, used = [], [], [], [], []
    obj = tag_corners(size)
    for c in caps:
        det = detect(cv2.cvtColor(c["img"], cv2.COLOR_BGR2GRAY), family)
        if tag_id not in det:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, det[tag_id].astype(np.float64), c["K"], c["D"],
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        js = c["joints"].get(arm, {})
        q = {k: v for k, v in js.items() if not k.endswith("gripper")}
        if not ok or len(q) < 6:
            continue
        T = rig.fk(q)
        T_base_flange = np.linalg.inv(T[f"{arm}_base_link"]) @ T[f"{arm}_link6"]
        T_cam_tag = rodrigues_T(rvec, tvec)
        if camera == CAM:          # eye-to-hand: feed base->gripper as "gripper->base" (OpenCV's documented trick)
            Tg = np.linalg.inv(T_base_flange)
        else:
            Tg = T_base_flange
        Rg.append(Tg[:3, :3]); tg.append(Tg[:3, 3]); Rt.append(T_cam_tag[:3, :3]); tt.append(T_cam_tag[:3, 3])
        used.append(c["name"])
    if len(used) < 3:
        raise SystemExit(f"hand-eye needs >= 3 (better >= 8) views of tag {tag_id} with joint states; got {len(used)}")
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=cv2.CALIB_HAND_EYE_PARK)
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
    T_world_base = rig.fk({})[f"{arm}_base_link"]
    out = {"mode": "eye-to-hand" if camera == CAM else "eye-in-hand", "camera": camera, "arm": arm, "views": used}
    if camera == CAM:
        T_world_cam_color = T_world_base @ X          # the camera as the ARM sees it
        out["T_world_color_via_arm"] = T_world_cam_color.tolist()
        out["note"] = ("compare with the extrinsic mode's T_world_color: the difference is the camera-to-arm "
                       "residual (measured.yaml scene_camera.residual_cam_minus_arm)")
    else:
        out["T_flange_camera_color"] = X.tolist()
        out["note"] = "compare with the URDF chain <arm>_link6 -> <camera>_color"
    return out


# ------------------------------------------------------------------ self test
def selftest():
    """Render tags with a known camera, run detect + solve, compare."""
    K = np.array([[612.75, 0, 638.7], [0, 612.58, 361.15], [0, 0, 1]])
    D = np.zeros(5)
    size, fam = 0.08, "tag36h11"
    cfg = {"family": fam, "size": size, "table_z": 0.010,
           "tags": {0: {"x": 0.30, "y": 0.25}, 1: {"x": 0.30, "y": -0.25, "yaw_deg": 90},
                    2: {"x": 0.65, "y": 0.30}, 3: {"x": 0.65, "y": -0.35, "yaw_deg": -30}, 4: {"x": 0.45, "y": 0.0}}}
    T_link_color = np.eye(4)
    T_link_color[:3, :3] = pk.rpy_matrix(-math.pi / 2, 0, -math.pi / 2)
    T_link_color[:3, 3] = [0.02, -0.0237, 0]
    T_true = np.eye(4)
    T_true[:3, :3] = rot_x(math.radians(0.3)) @ rot_y(math.radians(50.8))
    T_true[:3, 3] = [-0.23, 0.0, 0.9386]
    T_cw = np.linalg.inv(T_true @ T_link_color)
    img = np.full((720, 1280), 200, np.uint8)
    px = 400
    for i, t in cfg["tags"].items():
        mk = cv2.copyMakeBorder(marker_image(fam, i, px), px // 4, px // 4, px // 4, px // 4,
                                cv2.BORDER_CONSTANT, value=255)
        Wq = table_tag_world(t, size * 1.5, cfg["table_z"])     # the marker + its white border (1/4 per side)
        P = (T_cw[:3, :3] @ Wq.T).T + T_cw[:3, 3]
        uv = (K @ (P / P[:, 2:3]).T).T[:, :2].astype(np.float32)
        n = mk.shape[0]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), uv)
        warped = cv2.warpPerspective(mk, H, (1280, 720), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(mk, 255), H, (1280, 720)) > 0
        img[mask] = warped[mask]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    caps = [dict(img=cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), K=K, D=D, tf={}, joints={}, name="synthetic")]
    res = solve_extrinsic(caps, cfg, T_link_color, T_true)
    d = res["vs_rig_description"]
    ok = (max(abs(v) for v in d["dxyz_m"]) < 0.005 and d["rot_err_deg"] < 0.3 and res["n_tags"] == 5)
    print(json.dumps({k: res[k] for k in ("n_tags", "reproj_rms_px", "link_xyz", "pitch_deg", "roll_deg",
                                          "yaw_deg", "vs_rig_description")}, indent=1))
    print("SELFTEST", "PASS" if ok else "FAIL", "(5 synthetic tags; |dxyz| < 5 mm, rotation < 0.3 deg)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("extrinsic", "handeye", "selftest"))
    ap.add_argument("--capture", nargs="*", default=[])
    ap.add_argument("--live", action="store_true", help="grab one capture from the rig (read-only)")
    ap.add_argument("--rig", default="clutterbot@100.103.65.90")
    ap.add_argument("--tags", help="extrinsic: tag layout yaml (tags_example.yaml)")
    ap.add_argument("--urdf", help="rig URDF for the camera chain / FK (default rig_description)")
    ap.add_argument("--out", default=str(ROOT / "output" / "calibration"))
    ap.add_argument("--arm", choices=pk.ARMS, default="right")
    ap.add_argument("--camera", default=CAM)
    ap.add_argument("--tag-id", type=int, default=0)
    ap.add_argument("--tag-size", type=float, default=0.06)
    ap.add_argument("--family", default="tag36h11", choices=tuple(DICTS))
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    os.makedirs(a.out, exist_ok=True)
    caps_dirs = list(a.capture)
    if a.live:
        caps_dirs.append(grab_live(a.rig, a.out, a.camera))
    if not caps_dirs:
        ap.error("give --capture DIR(s) or --live")
    caps = [load_capture(c, a.camera) for c in caps_dirs]
    T_link_color, rig = rig_link_color(caps[0]["tf"], a.urdf)
    if a.mode == "extrinsic":
        if not a.tags:
            ap.error("extrinsic needs --tags")
        cfg = yaml.safe_load(open(a.tags))
        T_ref = rig.fk_static(f"{CAM}_link")
        res = solve_extrinsic(caps, cfg, T_link_color, T_ref, a.out)
        res["suggested_measured_yaml"] = suggest_measured(res, pk.GEOMETRY["arm_table_z"])
    else:
        res = handeye(caps, a.arm, a.tag_id, a.tag_size, a.family, a.camera, rig)
    (pathlib.Path(a.out) / f"{a.mode}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("T_")}, indent=1))
    print("wrote", pathlib.Path(a.out) / f"{a.mode}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
