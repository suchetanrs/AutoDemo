#!/usr/bin/env python3
"""Play one test fixture on the rig's ROS 2 topics, so perception is tested through its real input path (ROS grab).

A fixture's DIR/raw/ is the rig's topic form (real: real_rig/dds_capture.py grabs; sim: system_tests/capture_frames.py):
<cam>_color.jpg / <cam>_depth.rvl (CompressedImage payloads as sent) + meta_raw.json (formats, camera_info, joint states).
Published unchanged, re-stamped with ONE stamp per round (now), at --rate Hz until killed:
  /cam_hal/<cam>/color/compressed, /cam_hal/<cam>/depth/compressedDepth   sensor_msgs/CompressedImage (sensor-data QoS)
  /cam_hal/<cam>/{color,depth}/camera_info                               sensor_msgs/CameraInfo
  /<arm>/joint_states                                                    sensor_msgs/JointState

  python3 -m system_tests.fixture_pub DIR [--rate 5]     (pose image or any Jazzy image with rclpy; ROS env from run.sh)
"""
import argparse
import array
import json
import os

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--rate", type=float, default=5.0)
    a = ap.parse_args()
    raw = os.path.join(a.fixture, "raw")
    meta = json.load(open(os.path.join(raw, "meta_raw.json")))
    rclpy.init()
    node = rclpy.create_node(f"fixture_pub_{os.getpid()}")
    out = []           # (publisher, message)
    for cam, kinds in meta["cams"].items():
        for kind, m in kinds.items():
            ext, topic = ("jpg", "compressed") if kind == "color" else ("rvl", "compressedDepth")
            img = CompressedImage(format=m["format"],
                                  data=array.array("B", open(os.path.join(raw, f"{cam}_{kind}.{ext}"), "rb").read()))
            img.header.frame_id = m["frame_id"]
            out.append((node.create_publisher(CompressedImage, f"/cam_hal/{cam}/{kind}/{topic}", qos_profile_sensor_data), img))
            i = m["info"]
            ci = CameraInfo(width=i["width"], height=i["height"], distortion_model=i.get("distortion_model", "plumb_bob"),
                            d=[float(v) for v in i.get("d", [])], k=[float(v) for v in i["k"]])
            if i.get("p"):
                ci.p = [float(v) for v in i["p"]]
            if i.get("r"):
                ci.r = [float(v) for v in i["r"]]
            ci.header.frame_id = i.get("frame_id", m["frame_id"])
            out.append((node.create_publisher(CameraInfo, f"/cam_hal/{cam}/{kind}/camera_info", 10), ci))
    for arm, js in meta["joint_states"].items():
        out.append((node.create_publisher(JointState, f"/{arm}/joint_states", 10),
                    JointState(name=list(js["name"]), position=[float(v) for v in js["position"]])))

    def tick():
        now = node.get_clock().now().to_msg()
        for pub, msg in out:
            msg.header.stamp = now
            pub.publish(msg)
    node.create_timer(1.0 / a.rate, tick)
    print(f"fixture_pub: {a.fixture}: {len(out)} streams at {a.rate} Hz", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
