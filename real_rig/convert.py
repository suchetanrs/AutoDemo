#!/usr/bin/env python3
"""Raw rig grab (dds_capture.py) -> T5/T6 capture dirs: <cap>/<cam>/{color.png, depth.npy, depth_vis.png,
camera_info.json}, <cap>/meta.json.

Camera poses: rig URDF FK (planning/piperx_kin.py) at the recorded joint states, then
<cam>_depth -> <cam>_color from the driver's /tf_static. camera_info.json gets the real K (colour and
depth), the distortion, and T_color_depth (maps depth-frame points into the colour optical frame).

  python3 convert.py RAW_DIR OUT_DIR [--undistort] [--pitch-deg D] [--roll-deg R] [--wrist-unit M]
D/R override the scene-cam rotation (pitch about world y, then roll about world x; the bowl pipeline fits them to the
table plane per run, starting at 50.8 / 0.3 deg, the values the camera-to-arm residual was measured with).
Wrist-cam poses are plain URDF FK: on 2026-11-03 they were ~13-17 cm off (see that file), so fuse the scene camera only.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from planning.piperx_kin import Rig, ARM_JOINTS  # noqa: E402

R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
# camera_hal publishes the raw device unit (no scale in the message): 335Lg 1 mm, 305g 0.1 mm
# (orbbec_camera.cpp: "Verified on the 305 at its 0.1 mm unit"); checked against the table plane.
DEPTH_UNIT = {"cam_335lg": 1e-3, "cam_305g": 1e-4, "cam_305g_b": 1e-4}
NEAR_FAR = {"cam_335lg": (0.34, 6.0), "cam_305g": (0.04, 1.0), "cam_305g_b": (0.04, 1.0)}


def rvl_decode(buf):
    """compressed_depth_image_transport 'rvl': 12-byte ConfigHeader, int32 cols, rows, RVL stream."""
    cols, rows = np.frombuffer(buf[12:20], "<i4")
    words = np.frombuffer(buf[20:20 + (len(buf) - 20) // 4 * 4], "<u4")
    nib = ((words[:, None] >> np.array([28, 24, 20, 16, 12, 8, 4, 0], np.uint32)) & 0xF).ravel().astype(np.int64)
    end = (nib & 8) == 0
    gid = np.concatenate([[0], np.cumsum(end)[:-1]])
    first = np.concatenate([[True], end[:-1]])
    pos = np.arange(len(nib)) - np.maximum.accumulate(np.where(first, np.arange(len(nib)), 0))
    vals = np.zeros(int(gid[-1]) + 1, np.int64)
    np.add.at(vals, gid, (nib & 7) << (3 * pos))
    n = int(cols) * int(rows)
    out = np.zeros(n, np.int64)
    i = o = 0
    prev = 0
    while o < n:
        z = vals[i]; i += 1
        o += z
        if o >= n:
            break
        nz = vals[i]; i += 1
        p = vals[i:i + nz]; i += nz
        delta = (p >> 1) ^ -(p & 1)
        cur = prev + np.cumsum(delta)
        out[o:o + nz] = cur
        prev = int(cur[-1])
        o += nz
    return out.reshape(rows, cols).astype(np.uint16)


def T_of(xyz_wxyz):
    x, y, z, w, qx, qy, qz = xyz_wxyz
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy)],
                  [2 * (qx * qy + w * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx)],
                  [2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [x, y, z]
    return T


def quat_wxyz(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def false_colour(d, near, far):
    t = np.clip((d - near) / (far - near), 0, 1)
    rgb = np.stack([255 * t, 255 * (1 - abs(2 * t - 1)), 255 * (1 - t)], -1).astype(np.uint8)
    rgb[d <= 0] = 0
    return rgb


def convert(raw, out, undistort=False, pitch_deg=None, rig=None, units=None, roll_deg=0.0, offset=None):
    """offset: the scene camera's world position minus this (rr.CAM_OFFSET: scene cloud minus right-arm FK), so its
    points land on the arm frame."""
    units = units or DEPTH_UNIT
    rig = rig or Rig()
    m = json.load(open(os.path.join(raw, "meta_raw.json")))
    q = {}
    arms = {}
    for a, js in m["joint_states"].items():
        jp = dict(zip(js["name"], js["position"]))
        q.update({k: v for k, v in jp.items() if not k.endswith("gripper")})
        arms[a] = {"q": [jp[f"{a}_{j}"] for j in ARM_JOINTS], "grip": jp.get(f"{a}_gripper", 0.0)}
    T = rig.fk(q)
    if pitch_deg is not None:       # scene camera extrinsic override (rotate cam_335lg_link about world y)
        Tl = T["cam_335lg_link"]
        Tl_new = Tl.copy()
        a = math.radians(pitch_deg)
        Tl_new[:3, :3] = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        r = math.radians(roll_deg)      # rig_grasp: roll about world x (after the pitch)
        Tl_new[:3, :3] = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]]) @ Tl_new[:3, :3]
        T["cam_335lg_depth"] = Tl_new @ np.linalg.inv(Tl) @ T["cam_335lg_depth"]
    tfs = {(t["parent"], t["child"]): T_of(t["xyz_wxyz"]) for t in m["tf_static"]}
    os.makedirs(out, exist_ok=True)
    cams = []
    for cam, kinds in m["cams"].items():
        d_out = os.path.join(out, cam)
        os.makedirs(d_out, exist_ok=True)
        ci_c, ci_d = kinds["color"]["info"], kinds["depth"]["info"]
        rgb = np.array(Image.open(os.path.join(raw, f"{cam}_color.jpg")).convert("RGB"))
        Kc = np.array(ci_c["k"]).reshape(3, 3)
        if undistort:
            import cv2
            rgb = cv2.undistort(rgb, Kc, np.array(ci_c["d"]))
        Image.fromarray(rgb).save(os.path.join(d_out, "color.png"))
        dmm = rvl_decode(open(os.path.join(raw, f"{cam}_depth.rvl"), "rb").read())
        near, far = NEAR_FAR[cam]
        d = (dmm.astype(np.float64) * units[cam]).astype(np.float32)
        d[(d < near) | (d > far)] = 0.0
        np.save(os.path.join(d_out, "depth.npy"), d)
        Image.fromarray(false_colour(d, near, far)).save(os.path.join(d_out, "depth_vis.png"))
        T_dc = tfs.get((f"{cam}_depth", f"{cam}_color"))
        if T_dc is None:            # no /tf_static in the capture: the generated URDF has the driver's depth->colour
            T_dc = np.linalg.inv(T[f"{cam}_depth"]) @ T[f"{cam}_color"]
        T_wc = T[f"{cam}_depth"] @ T_dc
        if offset is not None and cam == "cam_335lg":
            T_wc = T_wc.copy()
            T_wc[:3, 3] -= np.asarray(offset, float)
        Tg = T_wc @ R_OPT_GZ
        ci = {"stamp": kinds["color"]["stamp"], "source": "real rig ROS camera_info + URDF FK",
              "color": {"width": ci_c["width"], "height": ci_c["height"], "K": Kc.tolist(),
                        "D": ci_c["d"], "distortion_model": ci_c["distortion_model"], "undistorted": bool(undistort),
                        "frame_id": ci_c["frame_id"]},
              "depth": {"width": ci_d["width"], "height": ci_d["height"],
                        "K": np.array(ci_d["k"]).reshape(3, 3).tolist(), "D": ci_d["d"],
                        "frame_id": ci_d["frame_id"], "near": near, "far": far, "units": f"m (driver 16UC1 raw x {units[cam]})",
                        "stamp": kinds["depth"]["stamp"]},
              "T_color_depth": np.linalg.inv(T_dc).tolist(),
              "T_world_optical": {"pose7_xyz_wxyz": list(Tg[:3, 3]) + quat_wxyz(Tg[:3, :3]),
                                  "note": "colour sensor, gz convention (x fwd, y left, z up); optical = R_OPT_GZ"},
              "pitch_override_deg": pitch_deg, "roll_override_deg": roll_deg,
              "offset_subtracted": None if offset is None or cam != "cam_335lg" else list(offset)}
        json.dump(ci, open(os.path.join(d_out, "camera_info.json"), "w"), indent=1)
        cams.append(cam)
    order = [c for c in ("cam_335lg", "cam_305g", "cam_305g_b") if c in cams]
    json.dump({"world": "real_rig", "cams": order, "arms": arms, "wall": m["wall"], "raw": os.path.abspath(raw)},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--undistort", action="store_true")
    ap.add_argument("--pitch-deg", type=float, default=None)
    ap.add_argument("--roll-deg", type=float, default=0.0, help="with --pitch-deg: extra roll about world x")
    ap.add_argument("--wrist-unit", type=float, default=1e-4, help="metres per raw unit of the 305g depth")
    a = ap.parse_args()
    rig = Rig()
    caps = sorted(c for c in os.listdir(a.raw) if c.startswith("cap") and os.path.isdir(os.path.join(a.raw, c)))
    for c in caps:
        convert(os.path.join(a.raw, c), os.path.join(a.out, c), a.undistort, a.pitch_deg, rig,
                dict(DEPTH_UNIT, cam_305g=a.wrist_unit, cam_305g_b=a.wrist_unit), a.roll_deg)
        print("converted", c)


if __name__ == "__main__":
    main()
