"""The capture directory format perception reads (perception/capture_io.py), shared by the scorer-only gz-side capture
(simulation/bridge/capture_frames.py --gt) and the pipeline's ROS 2 camera (simulation/backends.SimCamera).
numpy + yaml only (no gz, no ROS, no PIL).
  DIR/<cam>/color.png        RGB uint8
  DIR/<cam>/depth.npy        float32 metres, 0 = invalid (outside near..far, like the Orbbec)
  DIR/<cam>/depth_mm.png     uint16 mm (same data), depth_vis.png false colour
  DIR/<cam>/camera_info.json color/depth intrinsics (K 3x3, size, frame), stamp, camera pose in the world, T_color_depth
  DIR/meta.json              world, sim time, arm joint positions (proprioception)
"""
import json
import os
import struct
import zlib

import numpy as np
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CAMS = yaml.safe_load(open(os.path.join(ROOT, "planning", "robot_description", "cameras.yaml")))["cameras"]
# gz camera frame (x forward, y left, z up) in the optical frame (z forward, x right, y down)
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def write_png(path, a):
    """Minimal PNG writer (no PIL in the image): uint8 HxW / HxWx3, uint16 HxW."""
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.dtype == np.uint16:
        depth, ctype, raw = 16, 0, a.astype(">u2").tobytes()
        row = w * 2
    else:
        ctype = 2 if a.ndim == 3 else 0
        depth, raw = 8, a.astype(np.uint8).tobytes()
        row = w * (3 if ctype == 2 else 1)
    data = b"".join(b"\x00" + raw[i * row:(i + 1) * row] for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


def false_colour(d, near, far):
    """Depth [m] -> turbo-like RGB; invalid (0) black."""
    t = np.clip((d - near) / (far - near), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    rgb = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    rgb[d <= 0] = 0
    return rgb


def quat_wxyz(R):
    """Rotation matrix -> unit quaternion [w, x, y, z]."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x, y, z = np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])
    return [float(v) for v in (w, x, y, z)]


def pose_T(p7):
    """gz sensor pose [x, y, z, qw, qx, qy, qz] -> 4x4 world transform of its OPTICAL frame (z fwd, x right)."""
    w, x, y, z = p7[3:7]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p7[:3]
    return T @ np.linalg.inv(R_OPT_GZ)


def optical_p7(T_opt):
    """Inverse of pose_T: world optical frame -> gz sensor pose [x, y, z, qw, qx, qy, qz]."""
    T = T_opt @ R_OPT_GZ
    return [float(v) for v in T[:3, 3]] + quat_wxyz(T[:3, :3])


def write_cam(out, cam, rgb, depth, stamp, info, pose, pose_depth):
    """One camera of a capture: rgb uint8 HxWx3, depth float32 m (invalid = 0 after the near/far cut), info
    {"color"|"depth": (width, height, K 3x3)}, pose / pose_depth: gz sensor poses [x, y, z, qw, qx, qy, qz] or None."""
    d_out = os.path.join(out, cam)
    os.makedirs(d_out, exist_ok=True)
    write_png(os.path.join(d_out, "color.png"), rgb)
    d = depth.copy()
    ref = CAMS[cam]["depth"]
    d[~np.isfinite(d) | (d < ref["near"]) | (d > ref["far"])] = 0.0
    np.save(os.path.join(d_out, "depth.npy"), d)
    write_png(os.path.join(d_out, "depth_mm.png"), np.round(d * 1000).astype(np.uint16))
    write_png(os.path.join(d_out, "depth_vis.png"), false_colour(d, ref["near"], ref["far"]))
    ci = {"stamp": stamp}
    for kind in ("color", "depth"):
        im = info.get(kind)
        ci[kind] = {"width": im[0], "height": im[1], "K": im[2],
                    "frame_id": f"{cam}_depth (optical: z forward, x right, y down)"} if im else None
    ci["depth"]["near"], ci["depth"]["far"] = ref["near"], ref["far"]
    ci["T_world_optical"] = {"pose7_xyz_wxyz": pose,
                             "note": "gz sensor frame (x forward, y left, z up); optical = R_OPT_GZ"} if pose else None
    if pose and pose_depth:     # depth and colour are separate optical frames (the rig's depth -> colour extrinsic):
        # perception/pose/rgbd.py maps depth points into the colour frame with it (P_color = T_color_depth @ P_depth)
        ci["T_color_depth"] = (np.linalg.inv(pose_T(pose)) @ pose_T(pose_depth)).tolist()
    with open(os.path.join(d_out, "camera_info.json"), "w") as fh:
        json.dump(ci, fh, indent=1)
