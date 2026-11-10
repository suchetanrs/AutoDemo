#!/usr/bin/env python3
"""Test fixtures: dump one synchronized RGB / depth / camera_info set per camera from a running sim, in the rig's TOPIC
form (what perception reads over ROS 2; system_tests/fixture_pub.py plays it back on the real topics).

Runs in the gz image next to `gz sim` (any rig world). Unpauses the world if needed,
waits until sim time >= --settle, subscribes to the image topics (gz renders a camera
only while subscribed) and keeps the first sim stamp that every stream has.

  capture_frames.py --out DIR [--world piperx_table_clean] [--cams cam_335lg,cam_305g,cam_305g_b]
                    [--settle 1.5] [--gt]
  capture_frames.py --convert OLD_DIR      one-time: an old capture dir (<cam>/color.png, depth.npy|npz,
                                           camera_info.json, meta.json) -> OLD_DIR/raw/ (old files left for git rm)

Layout (= real_rig/dds_capture.py's raw grab, so real and sim fixtures play the same way):
  DIR/raw/<cam>_color.jpg      the CompressedImage payload (JPEG q95, what simulation/ros/sim_rig.py sends)
  DIR/raw/<cam>_depth.rvl      the compressedDepth payload (RVL, the rig's raw unit: simulation/ros/rvl.DEPTH_UNIT)
  DIR/raw/meta_raw.json        cams.<cam>.{color,depth}.{stamp, frame_id, format, info (camera_info)}, joint_states.<arm>
                               .{stamp, name, position} (<arm>_joint1..6, <arm>_gripper)
  DIR/meta.json                world, sim time, arm joints, gt cams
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
import sys
import threading
import time

import numpy as np
try:      # gz side (the capture); --convert runs anywhere with numpy + PIL
    from gz.msgs.boolean_pb2 import Boolean
    from gz.msgs.camera_info_pb2 import CameraInfo
    from gz.msgs.image_pb2 import Image
    from gz.msgs.pose_v_pb2 import Pose_V
    from gz.msgs.stringmsg_pb2 import StringMsg
    from gz.msgs.world_control_pb2 import WorldControl
    from gz.transport import Node
except ImportError:
    Node = None


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from simulation.ros.rvl import DEPTH_UNIT, depth_raw, rvl_encode  # noqa: E402

CAMS = __import__("yaml").safe_load(open(os.path.join(ROOT, "planning", "robot_description", "cameras.yaml")))["cameras"]
# gz camera frame (x forward, y left, z up) in the optical frame (z forward, x right, y down)
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)

NAMES = ("plate", "bowl", "bin", "cup")   # table objects; the vials world adds its own (world_gt)


def write_png(path, a):
    """Minimal PNG writer: uint8 HxW / HxWx3, uint16 HxW."""
    import struct
    import zlib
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


def write_raw(out, stamp, cams, arms):
    """The rig's topic form of one capture: cams {cam: (rgb uint8 or None, depth float m or None, {kind: (w, h, K 3x3)})},
    arms {arm: {"q": [6], "grip"}} -> out/raw/{<cam>_color.jpg, <cam>_depth.rvl, meta_raw.json}. Depth outside the camera's
    near..far becomes 0 (invalid, like the Orbbec)."""
    import io
    from PIL import Image as PILImage
    d_out = os.path.join(out, "raw")
    os.makedirs(d_out, exist_ok=True)
    meta = {"source": "system_tests/capture_frames.py (sim)", "cams": {}, "joint_states": {}}
    for cam, (rgb, depth, info) in cams.items():
        mc = meta["cams"][cam] = {}
        for kind, arr in (("color", rgb), ("depth", depth)):
            if arr is None or kind not in info:
                continue
            w, h, K = info[kind]
            if kind == "color":
                buf = io.BytesIO()
                PILImage.fromarray(np.ascontiguousarray(arr, np.uint8)).save(buf, "JPEG", quality=95)
                payload, fmt, ext = buf.getvalue(), "bgr8; jpeg compressed bgr8", "jpg"
            else:
                ref = CAMS[cam]["depth"]
                z = np.asarray(arr, np.float64).copy()
                z[~np.isfinite(z) | (z < ref["near"]) | (z > ref["far"])] = 0.0
                payload, fmt, ext = rvl_encode(depth_raw(z, cam)), "16UC1; compressedDepth rvl", "rvl"
            with open(os.path.join(d_out, f"{cam}_{kind}.{ext}"), "wb") as fh:
                fh.write(payload)
            k = [float(v) for row in K for v in row]
            mc[kind] = {"stamp": stamp, "frame_id": f"{cam}_{kind}", "format": fmt,
                        "info": {"stamp": stamp, "frame_id": f"{cam}_{kind}", "width": int(w), "height": int(h),
                                 "distortion_model": "plumb_bob", "d": [0.0] * 5, "k": k,
                                 "p": [k[0], 0.0, k[2], 0.0, 0.0, k[4], k[5], 0.0, 0.0, 0.0, 1.0, 0.0]}}
    for a, v in arms.items():
        meta["joint_states"][a] = {"stamp": stamp, "name": [f"{a}_joint{i}" for i in range(1, 7)] + [f"{a}_gripper"],
                                   "position": [float(x) for x in v["q"]] + [float(v.get("grip", 0.0))]}
    meta["depth_unit_m"] = {c: DEPTH_UNIT[c] for c in cams}
    with open(os.path.join(d_out, "meta_raw.json"), "w") as fh:
        json.dump(meta, fh, indent=1)


def convert(old):
    """One-time: old capture dir -> old/raw/ (topic form). Depth: depth.npy (float32 m) or depth.npz (uint16 0.1 mm)."""
    from PIL import Image as PILImage
    meta = json.load(open(os.path.join(old, "meta.json")))
    cams = {}
    for cam in meta["cams"]:
        d = os.path.join(old, cam)
        ci = json.load(open(os.path.join(d, "camera_info.json")))
        rgb = np.array(PILImage.open(os.path.join(d, "color.png")).convert("RGB"))
        if os.path.exists(os.path.join(d, "depth.npy")):
            z = np.load(os.path.join(d, "depth.npy")).astype(np.float64)
        elif os.path.exists(os.path.join(d, "depth.npz")):
            z = np.load(os.path.join(d, "depth.npz"))["depth_0p1mm"].astype(np.float64) * 1e-4
        else:
            z = None
        info = {k: (ci[k]["width"], ci[k]["height"], ci[k]["K"]) for k in ("color", "depth") if ci.get(k)}
        cams[cam] = (rgb, z, info)
    write_raw(old, float(meta.get("sim_time", 0.0)), cams, meta.get("arms", {}))
    return f"converted {old} -> {old}/raw ({list(cams)})"


def call(node, service, req, req_type, rep_type, tries=40):
    """gz service request, retried until it answers data=true (False after `tries`)."""
    for _ in range(tries):
        ok, rep = node.request(service, req, req_type, rep_type, 2000)
        if ok and rep.data:
            return True
        time.sleep(0.5)
    return False


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nsec * 1e-9


class Capture:
    def __init__(self, cams, gt, names=NAMES):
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


def K_of(m):
    return [list(m.intrinsics.k[0:3]), list(m.intrinsics.k[3:6]), list(m.intrinsics.k[6:9])]


def grab(cap, out, cams, gt_topics, world, timeout=180.0):
    """Subscribe to the image streams, keep the first stamp common to all of them, unsubscribe and
    write the capture dir. -> (rc, message)."""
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
    # camera poses come from /piperx/state: wait for one at/after the image stamp
    while cap.t() < ts - 1e-3:
        if time.time() > end:
            return 2, f"no /piperx/state at the image stamp {ts:.3f} (latest {cap.t():.3f})"
        time.sleep(0.02)
    with cap.lock:
        msgs = {k: cap.buf[k][ts] for k in keys}
        info = dict(cap.info)
        st = cap.state
    os.makedirs(out, exist_ok=True)
    frames = {}
    for cam in cams:
        m = msgs[(cam, "color")]
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // 3 if m.step else m.width, 3)[:, :m.width]
        md = msgs[(cam, "depth")]
        d = np.frombuffer(md.data, np.float32).reshape(md.height, md.width)
        frames[cam] = (rgb, d, {k: (im.width, im.height, K_of(im)) for k in ("color", "depth") if (im := info.get((cam, k)))})
    write_raw(out, ts, frames, {n: {"q": v["q"], "grip": v["grip"]} for n, v in (st or {}).get("arms", {}).items()})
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
    """Scorer only: $SIM_GEN_DIR/worlds/<world>_gt.json written by gen_piperx_rig.py (vials scene), {} if none."""
    p = os.path.join(os.environ.get("SIM_GEN_DIR", "/tmp/autodemo_sim"), "worlds", f"{world}_gt.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def static_gt(world):
    """Static models' spawn poses (x, y, z, yaw_deg) from the world's _gt.json: exact, they never move."""
    g = world_gt(world)
    return {n: g["poses"][n] for n in g.get("static", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--convert", metavar="OLD_DIR", help="one-time: old capture dir -> OLD_DIR/raw/ (no sim)")
    ap.add_argument("--world", default="piperx_table_clean")
    ap.add_argument("--cams", default=",".join(CAMS))
    ap.add_argument("--settle", type=float, default=1.5, help="sim seconds before capturing")
    ap.add_argument("--gt", action="store_true", help="also save scorer-only label maps to OUT/gt/")
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    if a.convert:
        print(convert(a.convert), flush=True)
        return 0
    cams = a.cams.split(",")
    cap = Capture(cams, a.gt, (*NAMES, *world_gt(a.world).get("poses", {})))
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
