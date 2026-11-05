#!/usr/bin/env python3
"""READ-ONLY capture of the rig's scene camera + joint states over DDS, run on the LAPTOP (port of the rig-side
grab.py of suchetan/real_rig_pipeline). Subscriptions only: no publishers, services, parameters or actions.

Runs in a ROS 2 Jazzy container on the laptop (host network, CycloneDDS, the rig's ROS_DOMAIN_ID, a Cyclone config that
names the LAN interface and the rig as a unicast peer: real_rig/cyclone_lan.xml); RealCamera (real_rig/backends.py) starts it.

  python3 dds_capture.py OUT_DIR [--n 3] [--period 1.0] [--cams cam_335lg] [--wait 20]
Per capture OUT_DIR/capN/: <cam>_color.jpg (CompressedImage bytes as sent), <cam>_depth.rvl (compressedDepth, RVL,
raw device unit: 335Lg 1 mm, 305g 0.1 mm; convert.py applies it), meta_raw.json (camera_info of both streams, joint
states of both arms + their mean / peak-to-peak over the capture window, /tf_static, /tf). Exit 3 if a stream is missing.
"""
import argparse
import json
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from tf2_msgs.msg import TFMessage


def st(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Grab(Node):
    def __init__(self, cams, arms):
        super().__init__("suchetan_readonly_cam_grab")
        self.cams, self.arms = cams, arms
        self.img, self.info, self.js, self.tfs, self.tfd = {}, {}, {}, {}, {}
        self.jsl = {a: [] for a in arms}
        self.js_t = {a: [] for a in arms}
        for c in cams:
            for k, t in (("color", "compressed"), ("depth", "compressedDepth")):
                self.create_subscription(CompressedImage, f"/cam_hal/{c}/{k}/{t}",
                                         lambda m, key=(c, k): self.img.__setitem__(key, m), qos_profile_sensor_data)
                self.create_subscription(CameraInfo, f"/cam_hal/{c}/{k}/camera_info",
                                         lambda m, key=(c, k): self.info.__setitem__(key, m), qos_profile_sensor_data)
        for a in arms:
            self.create_subscription(JointState, f"/{a}/joint_states", lambda m, a=a: self.on_js(a, m), qos_profile_sensor_data)
        qs = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                        history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(TFMessage, "/tf_static", lambda m: self.on_tf(m, self.tfs), qs)
        self.create_subscription(TFMessage, "/tf", lambda m: self.on_tf(m, self.tfd), qos_profile_sensor_data)

    def on_js(self, a, m):
        self.js[a] = m
        self.jsl[a].append(dict(zip(m.name, m.position)))
        self.js_t[a].append(time.monotonic())

    @staticmethod
    def on_tf(m, d):
        for t in m.transforms:
            tr, q = t.transform.translation, t.transform.rotation
            d[(t.header.frame_id, t.child_frame_id)] = [tr.x, tr.y, tr.z, q.w, q.x, q.y, q.z]

    def complete(self):
        return len(self.img) >= 2 * len(self.cams) and len(self.info) >= 2 * len(self.cams) and len(self.js) >= len(self.arms)

    def missing(self):
        want = [f"/cam_hal/{c}/{k}/{t}" for c in self.cams for k, t in (("color", "compressed"), ("depth", "compressedDepth"))
                if (c, k) not in self.img]
        want += [f"/cam_hal/{c}/{k}/camera_info" for c in self.cams for k in ("color", "depth") if (c, k) not in self.info]
        return want + [f"/{a}/joint_states" for a in self.arms if a not in self.js]


def ci_json(m):
    return dict(stamp=st(m.header), frame_id=m.header.frame_id, width=m.width, height=m.height,
                distortion_model=m.distortion_model, d=list(m.d), k=list(m.k), p=list(m.p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--cams", default="cam_335lg")
    ap.add_argument("--arms", default="left,right")
    ap.add_argument("--wait", type=float, default=20.0)
    a = ap.parse_args()
    rclpy.init()
    g = Grab(a.cams.split(","), a.arms.split(","))
    t_end = time.time() + a.wait
    while time.time() < t_end and not g.complete():
        rclpy.spin_once(g, timeout_sec=0.1)
    print(f"domain {os.environ.get('ROS_DOMAIN_ID')}: have {sorted(g.img)} info {sorted(g.info)} js {sorted(g.js)} "
          f"tf_static {len(g.tfs)}", flush=True)
    if not g.complete():
        print(f"MISSING after {a.wait} s: {g.missing()}", flush=True)
        g.destroy_node()
        rclpy.shutdown()
        return 3
    for i in range(a.n):
        g.img.clear()
        for k in g.jsl:
            g.jsl[k].clear()
            g.js_t[k].clear()
        t0 = time.time()
        while time.time() - t0 < 5 and len(g.img) < 2 * len(g.cams):
            rclpy.spin_once(g, timeout_sec=0.05)
        t1 = time.time()
        while time.time() - t1 < 0.3:                     # a few more joint samples for the mean
            rclpy.spin_once(g, timeout_sec=0.02)
        snap = dict(g.img)
        if len(snap) < 2 * len(g.cams):
            print(f"cap{i + 1}: only {sorted(snap)} within 5 s", flush=True)
            return 3
        d = os.path.join(a.out, f"cap{i + 1}")
        os.makedirs(d, exist_ok=True)
        meta = dict(wall=time.time(), domain=os.environ.get("ROS_DOMAIN_ID"), cams={}, joint_states={},
                    tf_static=[dict(parent=p, child=c, xyz_wxyz=v) for (p, c), v in g.tfs.items()])
        for (c, k), m in snap.items():
            ext = "jpg" if k == "color" else "rvl"
            with open(os.path.join(d, f"{c}_{k}.{ext}"), "wb") as f:
                f.write(bytes(m.data))
            meta["cams"].setdefault(c, {})[k] = dict(stamp=st(m.header), frame_id=m.header.frame_id, format=m.format,
                                                     info=ci_json(g.info[(c, k)]))
        for k, m in g.js.items():
            meta["joint_states"][k] = dict(stamp=st(m.header), name=list(m.name), position=list(m.position))
        meta["tf"] = [dict(parent=p, child=c, xyz_wxyz=v) for (p, c), v in g.tfd.items()]
        meta["joint_states_mean"] = {k: dict(n=len(v), mean={j: sum(x[j] for x in v) / len(v) for j in v[0]},
                                             ptp={j: max(x[j] for x in v) - min(x[j] for x in v) for j in v[0]})
                                     for k, v in g.jsl.items() if v}
        meta["joint_states_rate_hz"] = {k: (len(t) - 1) / max(t[-1] - t[0], 1e-6) for k, t in g.js_t.items() if len(t) > 1}
        with open(os.path.join(d, "meta_raw.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"cap{i + 1}: {len(snap)} streams, joint samples {[len(v) for v in g.jsl.values()]}, "
              f"rate {meta['joint_states_rate_hz']}", flush=True)
        t1 = time.time()
        while time.time() - t1 < a.period:
            rclpy.spin_once(g, timeout_sec=0.05)
    g.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
