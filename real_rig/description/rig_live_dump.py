#!/usr/bin/env python3
"""Read-only snapshot of the live rig's description, run INSIDE a throwaway ros2-ws:jazzy container on the rig
(gen_rig_description.py --live pipes this file into `python3 -`). Subscriptions only: no publishers, services,
actions or parameters are touched.

Collects /tf_static (transient local), every */robot_description topic (std_msgs/String, transient local),
/cam_hal/<cam>/{color,depth}/camera_info and /{left,right}/joint_states (+ with `--color CAM` one colour JPEG of
/cam_hal/CAM/color/compressed, for calibration/scene_cam_calib.py), then prints one JSON object between the lines
@@RIG_DUMP_BEGIN@@ / @@RIG_DUMP_END@@ on stdout.
"""
import base64
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

CAMS = ("cam_335lg", "cam_305g", "cam_305g_b")
WAIT_S = 15.0
LATCHED = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)


class Dump(Node):
    def __init__(self, color_cams=()):
        super().__init__("suchetan_sim_match_dump")
        self.tf, self.desc, self.info, self.joints, self.jpeg = {}, {}, {}, {}, {}
        self.color_cams = tuple(color_cams)
        for cam in self.color_cams:
            self.create_subscription(CompressedImage, f"/cam_hal/{cam}/color/compressed",
                                     lambda m, c=cam: self.jpeg.setdefault(c, bytes(m.data)), qos_profile_sensor_data)
        self.create_subscription(TFMessage, "/tf_static", self.on_tf, LATCHED)
        for cam in CAMS:
            for kind in ("color", "depth"):
                self.create_subscription(CameraInfo, f"/cam_hal/{cam}/{kind}/camera_info",
                                         lambda m, k=(cam, kind): self.info.setdefault(k, m), qos_profile_sensor_data)
        for arm in ("left", "right"):
            self.create_subscription(JointState, f"/{arm}/joint_states",
                                     lambda m, a=arm: self.joints.__setitem__(a, m), qos_profile_sensor_data)
        self.subscribed = set()

    def on_tf(self, m):
        for t in m.transforms:
            p, r = t.transform.translation, t.transform.rotation
            self.tf[(t.header.frame_id, t.child_frame_id)] = [p.x, p.y, p.z, r.w, r.x, r.y, r.z]

    def find_descriptions(self):
        for name, types in self.get_topic_names_and_types():
            if name.endswith("robot_description") and "std_msgs/msg/String" in types and name not in self.subscribed:
                self.subscribed.add(name)
                self.create_subscription(String, name, lambda m, n=name: self.desc.setdefault(n, m.data), LATCHED)


def ci(m):
    return {"frame_id": m.header.frame_id, "width": m.width, "height": m.height,
            "distortion_model": m.distortion_model, "d": list(m.d), "k": list(m.k), "p": list(m.p)}


def main():
    rclpy.init()
    argv = sys.argv[1:]
    n = Dump([argv[i + 1] for i, a in enumerate(argv) if a == "--color"])
    t0 = time.time()
    while time.time() - t0 < WAIT_S:
        rclpy.spin_once(n, timeout_sec=0.1)
        if time.time() - t0 > 2.0:
            n.find_descriptions()
        if (n.desc and len(n.info) == 2 * len(CAMS) and len(n.tf) >= 20 and len(n.jpeg) == len(n.color_cams)
                and time.time() - t0 > 5.0):
            break
    out = {"wall": time.time(),
           "tf_static": [{"parent": p, "child": c, "xyz_wxyz": v} for (p, c), v in sorted(n.tf.items())],
           "robot_description": n.desc,
           "camera_info": {f"{c}/{k}": ci(m) for (c, k), m in sorted(n.info.items())},
           "joint_states": {a: {"name": list(m.name), "position": list(m.position)} for a, m in n.joints.items()},
           "color_jpeg": {c: base64.b64encode(b).decode() for c, b in n.jpeg.items()}}
    sys.stdout.write("@@RIG_DUMP_BEGIN@@\n" + json.dumps(out) + "\n@@RIG_DUMP_END@@\n")
    sys.stdout.flush()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
