#!/usr/bin/env python3
"""Dump one synchronized RGB / depth / camera_info set per camera from a running sim.

Runs in the gz image next to `gz sim` (any rig world). Unpauses the world if needed,
waits until sim time >= --settle, subscribes to the image topics (gz renders a camera
only while subscribed) and keeps the first sim stamp that every stream has.

  capture_frames.py --out DIR [--world piperx_table_clean] [--cams cam_335lg,cam_305g,cam_305g_b]
                    [--settle 1.5] [--gt]

Layout (what perception reads):
  DIR/<cam>/color.png        RGB uint8
  DIR/<cam>/depth.npy        float32 metres, 0 = invalid (outside near..far, like the Orbbec)
  DIR/<cam>/depth_mm.png     uint16 mm (same data), depth_vis.png false colour
  DIR/<cam>/camera_info.json color/depth intrinsics (K 3x3, size, frame), stamp,
                             camera pose in the world (the sim's FK of the rig = URDF FK)
  DIR/meta.json              world, sim time, arm joint positions (proprioception)
Scorer only (--gt, never read by the perception pipeline):
  DIR/gt/<cam>_labels.png    semantic labels (uint8, gen_piperx_rig.LABELS) from the
                             co-located segmentation camera, when the world has one
  DIR/gt/object_poses.json   world poses of the objects at the capture stamp (task 6 scorer)
No object poses are read or written outside DIR/gt/.
"""
import argparse
import json
import math
import os
import struct
import sys
import threading
import time
import zlib

import numpy as np
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.camera_info_pb2 import CameraInfo
from gz.msgs.image_pb2 import Image
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.msgs.world_control_pb2 import WorldControl
import yaml
from gz.transport import Node

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)

CAMS = yaml.safe_load(open(os.path.join(ROOT, "planning", "robot_description", "cameras.yaml")))["cameras"]
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def call(node, service, req, req_type, rep_type, tries=40):
    """gz service request, retried until it answers data=true (False after `tries`)."""
    for _ in range(tries):
        ok, rep = node.request(service, req, req_type, rep_type, 2000)
        if ok and rep.data:
            return True
        time.sleep(0.5)
    return False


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



def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nsec * 1e-9


class Capture:
    def __init__(self, cams, gt, names=("plate", "bowl", "bin", "cup")):
        self.names = set(names)
        self.node = Node()
        self.lock = threading.Lock()
        self.state, self.info, self.buf, self.poses = None, {}, {}, {}
        self.node.subscribe(StringMsg, "/piperx/state", self.on_state)
        self.streams = [(c, k) for c in cams for k in ("color", "depth")]
        self.gt = [(c, "segmentation") for c in cams] if gt else []
        for cam, kind in self.streams:
            self.node.subscribe(CameraInfo, f"/cam_hal/{cam}/{kind}/camera_info",
                                lambda m, k=(cam, kind): self.on_info(k, m))

    def on_state(self, m):
        with self.lock:
            self.state = json.loads(m.data)

    def on_poses(self, m):
        """Scorer only (--gt): object world poses, kept per sim stamp."""
        out = {p.name: [p.position.x, p.position.y, p.position.z, p.orientation.w, p.orientation.x,
                        p.orientation.y, p.orientation.z] for p in m.pose if p.name in self.names}
        with self.lock:
            self.poses[round(stamp(m), 4)] = out
            if len(self.poses) > 400:
                del self.poses[min(self.poses)]

    def on_info(self, k, m):
        with self.lock:
            self.info[k] = m

    def on_image(self, k, m):
        with self.lock:
            d = self.buf.setdefault(k, {})
            d[round(stamp(m), 4)] = m
            if len(d) > 30:
                del d[min(d)]

    def subscribe_images(self, gt_topics):
        topics = []
        for cam, kind in self.streams:
            topics.append((f"/cam_hal/{cam}/{kind}/image", (cam, kind)))
        for cam, kind in gt_topics:
            topics.append((f"/cam_hal/{cam}/segmentation/labels_map", (cam, kind)))
        for topic, k in topics:
            self.node.subscribe(Image, topic, lambda m, k=k: self.on_image(k, m))
        return [t for t, _ in topics]

    def unsubscribe(self, topics):
        for t in topics:
            self.node.unsubscribe(t)

    def t(self):
        with self.lock:
            return self.state["t"] if self.state else -1.0

    def common_stamp(self, keys):
        with self.lock:
            if any(k not in self.buf for k in keys):
                return None
            common = set.intersection(*(set(self.buf[k]) for k in keys))
            return min(common) if common else None


def pose_T(p7):
    """gz sensor pose [x, y, z, qw, qx, qy, qz] -> 4x4 world transform of its OPTICAL frame (z fwd, x right)."""
    w, x, y, z = p7[3:7]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p7[:3]
    return T @ np.linalg.inv(R_OPT_GZ)


def K_of(m):
    return [list(m.intrinsics.k[0:3]), list(m.intrinsics.k[3:6]), list(m.intrinsics.k[6:9])]


def grab(cap, out, cams, gt_topics, world, timeout=180.0):
    """Subscribe to the image streams, keep the first stamp common to all of them, unsubscribe and
    write the capture dir. -> (rc, message). Also used by simulation/bridge/piperx_bridge.py (task 7)."""
    end = time.time() + timeout
    with cap.lock:
        cap.buf.clear()
    topics = cap.subscribe_images(gt_topics)
    keys = cap.streams + gt_topics
    t0 = time.time()
    ts = None
    while ts is None:
        if time.time() > end:
            with cap.lock:
                have = {f"{k[0]}/{k[1]}": len(cap.buf.get(k, {})) for k in keys}
            cap.unsubscribe(topics)
            return 2, f"no common stamp across streams: {have}"
        time.sleep(0.05)
        ts = cap.common_stamp(keys)
    t_wait = time.time() - t0
    cap.unsubscribe(topics)         # gz renders a camera only while someone listens
    # camera poses come from /piperx/state: wait for one at/after the image stamp (a Capture created
    # just before grab() may not have any yet: task 7 bridge, camera_info without T_world_optical)
    while cap.t() < ts - 1e-3:
        if time.time() > end:
            return 2, f"no /piperx/state at the image stamp {ts:.3f} (latest {cap.t():.3f})"
        time.sleep(0.02)
    with cap.lock:
        msgs = {k: cap.buf[k][ts] for k in keys}
        info = dict(cap.info)
        st = cap.state
    os.makedirs(out, exist_ok=True)
    for cam in cams:
        d_out = os.path.join(out, cam)
        os.makedirs(d_out, exist_ok=True)
        m = msgs[(cam, "color")]
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // 3 if m.step else m.width, 3)[:, :m.width]
        write_png(os.path.join(d_out, "color.png"), rgb)
        m = msgs[(cam, "depth")]
        d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width).copy()
        ref = CAMS[cam]["depth"]
        d[~np.isfinite(d) | (d < ref["near"]) | (d > ref["far"])] = 0.0
        np.save(os.path.join(d_out, "depth.npy"), d)
        write_png(os.path.join(d_out, "depth_mm.png"), np.round(d * 1000).astype(np.uint16))
        write_png(os.path.join(d_out, "depth_vis.png"), false_colour(d, ref["near"], ref["far"]))
        ci = {"stamp": ts}
        for kind in ("color", "depth"):
            im = info.get((cam, kind))
            ci[kind] = {"width": im.width, "height": im.height, "K": K_of(im),
                        "frame_id": f"{cam}_depth (optical: z forward, x right, y down)"} if im else None
        ci["depth"]["near"], ci["depth"]["far"] = ref["near"], ref["far"]
        pose = (st or {}).get("cameras", {}).get(f"{cam}_color")
        ci["T_world_optical"] = {"pose7_xyz_wxyz": pose,
                                 "note": "gz sensor frame (x forward, y left, z up); optical = R_OPT_GZ"} if pose else None
        pd = (st or {}).get("cameras", {}).get(f"{cam}_depth")
        if pose and pd:     # depth and colour are separate optical frames (the rig's depth -> colour extrinsic):
            # perception/pose/rgbd.py maps depth points into the colour frame with it (P_color = T_color_depth @ P_depth)
            ci["T_color_depth"] = (np.linalg.inv(pose_T(pose)) @ pose_T(pd)).tolist()
        with open(os.path.join(d_out, "camera_info.json"), "w") as fh:
            json.dump(ci, fh, indent=1)
    if cap.gt:
        with cap.lock:
            poses = dict(cap.poses)
        if poses:
            k = min(poses, key=lambda s: abs(s - ts))       # objects are at rest: nearest stamp
            ps = dict(poses[k])
            for n, (x, y, z, yaw) in static_gt(world).items():   # static models are not in dynamic_pose/info
                ps.setdefault(n, [x, y, z, math.cos(math.radians(yaw) / 2), 0.0, 0.0, math.sin(math.radians(yaw) / 2)])
            os.makedirs(os.path.join(out, "gt"), exist_ok=True)
            with open(os.path.join(out, "gt", "object_poses.json"), "w") as fh:
                json.dump({"stamp": k, "capture_stamp": ts, "format": "x y z qw qx qy qz (world)",
                           "poses": ps}, fh, indent=1)
    for cam, _ in gt_topics:
        os.makedirs(os.path.join(out, "gt"), exist_ok=True)
        m = msgs[(cam, "segmentation")]
        lab = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., 0]
        write_png(os.path.join(out, "gt", f"{cam}_labels.png"), np.ascontiguousarray(lab))
    meta = {"world": world, "sim_time": ts, "cams": cams, "gt_cams": [c for c, _ in gt_topics],
            "arms": {n: {"q": v["q"], "grip": v["grip"]} for n, v in (st or {}).get("arms", {}).items()},
            "wall_wait_s": round(t_wait, 2)}
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return 0, (f"captured {len(cams)} cameras at sim t={ts:.3f} s (gt: {meta['gt_cams']}) -> {out} "
               f"({t_wait:.1f} s wall)")


def world_gt(world):
    """Scorer only: simulation/worlds/<world>_gt.json written by gen_piperx_rig.py (vials scene), {} if none."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worlds", f"{world}_gt.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def static_gt(world):
    """Static models' spawn poses (x, y, z, yaw_deg) from the world's _gt.json: exact, they never move."""
    g = world_gt(world)
    return {n: g["poses"][n] for n in g.get("static", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default="piperx_table_clean")
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--settle", type=float, default=1.5, help="sim seconds before capturing")
    ap.add_argument("--gt", action="store_true", help="also save scorer-only label maps to OUT/gt/")
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    cams = a.cams.split(",")
    cap = Capture(cams, a.gt, ("plate", "bowl", "bin", "cup", *world_gt(a.world).get("poses", {})))
    if a.gt:
        cap.node.subscribe(Pose_V, f"/world/{a.world}/dynamic_pose/info", cap.on_poses)
    end = time.time() + a.timeout
    play = WorldControl()
    play.pause = False
    if not call(cap.node, f"/world/{a.world}/control", play, WorldControl, Boolean):
        print("Could not unpause the world", flush=True)
        return 2
    while cap.t() < a.settle:
        if time.time() > end:
            print(f"sim time stuck at {cap.t():.2f}", flush=True)
            return 2
        time.sleep(0.05)
    # a segmentation stream exists only if the world has one for that camera
    gt_topics = []
    if a.gt:
        topics = set()
        for _ in range(20):         # discovery can lag a little
            topics = set(cap.node.topic_list())
            if any(t.endswith("/labels_map") for t in topics):
                break
            time.sleep(0.1)
        gt_topics = [(c, k) for c, k in cap.gt if f"/cam_hal/{c}/segmentation/labels_map" in topics]
    rc, text = grab(cap, a.out, cams, gt_topics, a.world, end - time.time())
    print(text, flush=True)
    return rc


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    # skip interpreter teardown: gz-transport callbacks racing the Node destructor segfaulted
    # once in ~25 captures, after everything had been written
    os._exit(rc)
