"""Perception's camera input over ROS 2: one synchronized RGB-D set of every configured camera, read from the rig's topics
(the sim serves the same ones), with the camera poses from tf. Config: perception/config.yaml. No per-camera code.

Per camera: colour (CompressedImage JPEG), depth (CompressedImage compressedDepth RVL, raw unit per camera), colour + depth
camera_info. QoS: sensor data (BEST_EFFORT, keep last; matches the rig's and the sim's publishers). The set = the latest
stamp at which every stream has a message within sync_tol_s; camera poses = tf world_frame -> each camera_info frame_id at
that stamp (the rig's robot_state_publisher; in the sim the same one on the same URDF). Image subscriptions exist only
during grab() (the sim renders a camera only while someone listens). Retries until a full set with tf arrives or timeout_s.

  cam = RosCamera(node)            # node: an rclpy Node spun by a (multi-threaded) executor elsewhere
  frames = cam.grab()              # Frames: frames[cam] = dict(rgb, depth, Kc, Kd, color_hw, T_world_color, T_color_depth, stamp)
"""
from __future__ import annotations

import io
import json
import os
import threading
import time

import numpy as np
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "perception", "config.yaml")


class Frames:
    """One synchronized multi-camera RGB-D set in memory. frames[cam] = dict(rgb HxWx3 uint8, depth float64 m (0 = invalid)
    or None, Kc, Kd 3x3, color_hw, T_world_color (colour optical frame in the world), T_color_depth, stamp); meta = stamp,
    frame ids, timing. save()/load(): optional .npz debug dump (not an input format of the pipeline)."""

    def __init__(self, cams, meta=None):
        self.cams, self.meta = cams, meta or {}

    def __getitem__(self, cam):
        return self.cams[cam]

    def names(self):
        return list(self.cams)

    def save(self, path):
        arr = {f"{c}/{k}": np.asarray(v) for c, d in self.cams.items() for k, v in d.items() if v is not None}
        np.savez_compressed(path, _meta=np.array(json.dumps(self.meta, default=float)), **arr)
        return path

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        cams = {}
        for key in z.files:
            if key != "_meta":
                c, k = key.split("/", 1)
                cams.setdefault(c, {})[k] = z[key] if z[key].ndim else z[key].item()
        for d in cams.values():
            d.setdefault("depth", None)
            d["color_hw"] = tuple(int(x) for x in d["color_hw"])
        return cls(cams, json.loads(str(z["_meta"])))


def rvl_decode(buf):
    """compressed_depth_image_transport 'rvl': 12-byte ConfigHeader, int32 cols, rows, RVL stream -> uint16 rows x cols."""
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
    i = o = prev = 0
    while o < n:
        z = vals[i]
        i += 1
        o += z
        if o >= n:
            break
        nz = vals[i]
        i += 1
        p = vals[i:i + nz]
        i += nz
        cur = prev + np.cumsum((p >> 1) ^ -(p & 1))
        out[o:o + nz] = cur
        prev = int(cur[-1])
        o += nz
    return out.reshape(rows, cols).astype(np.uint16)


def decode_color(fmt, data):
    """CompressedImage (JPEG / PNG) -> RGB uint8."""
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def decode_depth(fmt, data):
    """compressedDepth -> raw uint16 (rvl, or png after the 12-byte ConfigHeader)."""
    if "rvl" in fmt:
        return rvl_decode(data)
    return np.array(Image.open(io.BytesIO(data[12:]))).astype(np.uint16)


def stamp_of(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def T_of(tf):
    """geometry_msgs/TransformStamped -> 4x4."""
    from scipy.spatial.transform import Rotation
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = t.x, t.y, t.z
    return T


class RosCamera:
    def __init__(self, node, cfg_path=CFG, callback_group=None):
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.duration import Duration
        from tf2_ros import Buffer, TransformListener
        self.node = node
        self.cfg = yaml.safe_load(open(cfg_path))
        self.cams = list(self.cfg["cameras"])
        self.cbg = callback_group or ReentrantCallbackGroup()
        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf, node)
        self.grab_lock = threading.Lock()

    def grab(self, cams=None, depth=True, timeout=None):
        """-> Frames of `cams` (default: the config's). depth=False: colour only (Frames depth None).
        Raises TimeoutError with what was missing."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage
        from tf2_ros import TransformException
        cams = list(cams or self.cams)
        cfg, top = self.cfg, self.cfg["topics"]
        timeout = float(timeout or cfg["timeout_s"])
        kinds = ("color", "depth") if depth else ("color",)
        streams = [(c, k) for c in cams for k in kinds]
        lock, buf, info = threading.Lock(), {}, {}

        def on_img(key, m):
            with lock:
                d = buf.setdefault(key, {})
                d[stamp_of(m)] = m
                while len(d) > 30:
                    del d[min(d)]
        with self.grab_lock:
            subs = []
            for c, k in streams:
                subs.append(self.node.create_subscription(CompressedImage, top[k].format(cam=c),
                                                          lambda m, key=(c, k): on_img(key, m), qos_profile_sensor_data,
                                                          callback_group=self.cbg))
                subs.append(self.node.create_subscription(CameraInfo, top[f"{k}_info"].format(cam=c),
                                                          lambda m, key=(c, k): info.__setitem__(key, m),
                                                          qos_profile_sensor_data, callback_group=self.cbg))
            t0, tf_err, out = time.time(), None, None
            try:
                while out is None:
                    sel = self._select(streams, buf, info, lock, float(cfg["sync_tol_s"]))
                    if sel is not None:
                        try:
                            out = self._frames(cams, depth, *sel, dict(info), time.time() - t0)
                        except TransformException as e:     # tf not there (yet) at that stamp: next set
                            tf_err = f"{type(e).__name__}: {e}"
                    if out is None and time.time() - t0 > timeout:
                        with lock:
                            have = {f"{c}/{k}": len(buf.get((c, k), {})) for c, k in streams}
                        raise TimeoutError(f"ros_capture: no complete set within {timeout:.0f} s: images {have}, "
                                           f"camera_info {len(info)}/{len(streams)}, tf: {tf_err or 'not tried'}")
                    if out is None:
                        time.sleep(0.02)
            finally:
                for s in subs:
                    self.node.destroy_subscription(s)
        return out

    @staticmethod
    def _select(streams, buf, info, lock, tol):
        """Latest stamp of the first stream with every stream within tol -> (stamp, {stream: msg}, max sync error) or None."""
        with lock:
            if any(k not in buf for k in streams) or any(k not in info for k in streams):
                return None
            for t in sorted(buf[streams[0]], reverse=True):
                msgs, err = {}, 0.0
                for k in streams:
                    s = min(buf[k], key=lambda x: abs(x - t))
                    err = max(err, abs(s - t))
                    msgs[k] = buf[k][s]
                if err <= tol:
                    return t, msgs, err
        return None

    def lookup(self, target, source, stamp):
        """tf target <- source at stamp [s] (waits up to tf_timeout_s) -> 4x4."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        return T_of(self.tf.lookup_transform(target, source, Time(nanoseconds=int(round(stamp * 1e9))),
                                             timeout=Duration(seconds=float(self.cfg["tf_timeout_s"]))))

    def _frames(self, cams, depth, ts, msgs, err, info, wait_s):
        world, out, fids = self.cfg["world_frame"], {}, {}
        for c in cams:
            ci = info[(c, "color")]
            fc = ci.header.frame_id
            d = {"rgb": decode_color(msgs[(c, "color")].format, bytes(msgs[(c, "color")].data)),
                 "Kc": np.asarray(ci.k, float).reshape(3, 3), "color_hw": (int(ci.height), int(ci.width)),
                 "T_world_color": self.lookup(world, fc, stamp_of(msgs[(c, "color")])), "stamp": stamp_of(msgs[(c, "color")]),
                 "depth": None, "Kd": None, "T_color_depth": np.eye(4)}
            fids[c] = [fc]
            if depth:
                md, di = msgs[(c, "depth")], info[(c, "depth")]
                cc = self.cfg["cameras"][c]
                z = decode_depth(md.format, bytes(md.data)).astype(np.float64) * float(cc["depth_unit_m"])
                z[(z < cc["near"]) | (z > cc["far"])] = 0.0     # the Orbbec's valid range
                d.update(depth=z, Kd=np.asarray(di.k, float).reshape(3, 3),
                         T_color_depth=self.lookup(fc, di.header.frame_id, stamp_of(md)))
                fids[c].append(di.header.frame_id)
            out[c] = d
        meta = {"stamp": ts, "cams": cams, "frames": fids, "world_frame": world, "sync_err_s": round(err, 4),
                "wait_s": round(wait_s, 2), "source": "ros"}
        return Frames(out, meta)
