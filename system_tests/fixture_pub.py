#!/usr/bin/env python3
"""Play one test fixture on the rig's ROS 2 topics, so perception is tested through its real input path (ROS grab).

A fixture's DIR/raw/ is the rig's topic form (real: real_rig/dds_capture.py grabs; sim: system_tests/capture_frames.py):
<cam>_color.jpg / <cam>_depth.rvl (CompressedImage payloads as sent) + meta_raw.json (formats, camera_info, joint states).
Published unchanged, re-stamped with ONE stamp per round (now), at --rate Hz until killed:
  /cam_hal/<cam>/color/compressed, /cam_hal/<cam>/depth/compressedDepth   sensor_msgs/CompressedImage (sensor-data QoS)
  /cam_hal/<cam>/{color,depth}/camera_info                               sensor_msgs/CameraInfo
  /<arm>/joint_states                                                    sensor_msgs/JointState
  /tf_static (once, transient local), /tf (every round)                  tf2_msgs/TFMessage
The tf is what robot_state_publisher publishes from the rig URDF (planning/robot_description/urdf/bimanual_rig.urdf, the
sim's too) at the fixture's joint states: one transform per joint, fixed joints static. Real fixtures also hold the rig's
recorded tf, which is NOT played: the rig's tf_publisher still has the uncalibrated scene camera pose (36 mm / 9.8 deg off
the measured one in our URDF, real_rig/description/measured.yaml). Sim fixtures record the joint origins on the camera chains
their images were rendered with (meta_raw.json camera_joints: URDF name -> parent, child, xyz, rpy; camera joints + the arm
joints and mounts a wrist camera rides on); those origins replace the URDF's, so a later camera-pose or arm calibration
change in the URDF does not make old sim images inconsistent with their tf.

  python3 -m system_tests.fixture_pub DIR [--rate 5]     (pose image or any Jazzy image with rclpy; ROS env from run.sh)
"""
import argparse
import array
import json
import os

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from tf2_msgs.msg import TFMessage

from planning import piperx_kin as pk


def rig_tf(positions, camera_joints=None):
    """robot_state_publisher's transforms at joint `positions` -> (static, moving) [TransformStamped] (stamp unset).
    camera_joints {name: {parent, child, xyz, rpy}}: fixed-joint origins that replace the URDF's (a sim fixture's)."""
    rig = pk.Rig()
    q = rig.joint_values(positions)
    static, moving = [], []
    for j in rig.joints.values():
        cj = (camera_joints or {}).get(j["name"])
        if cj is not None and (cj["parent"], cj["child"]) != (j["parent"], j["child"]):
            raise SystemExit(f"fixture camera joint {j['name']}: {cj['parent']} -> {cj['child']} is not the URDF's")
        origin = j["origin"] if cj is None else pk.tf(cj["xyz"], cj["rpy"])
        T = origin @ rig.joint_motion(j, q.get(j["name"], 0.0))
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = j["parent"], j["child"]
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in T[:3, 3])
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = (float(v) for v in Rotation.from_matrix(T[:3, :3]).as_quat())
        (static if j["type"] == "fixed" else moving).append(t)
    return static, moving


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
    positions = {}
    for arm, js in meta["joint_states"].items():
        out.append((node.create_publisher(JointState, f"/{arm}/joint_states", 10),
                    JointState(name=list(js["name"]), position=[float(v) for v in js["position"]])))
        positions.update(zip(js["name"], js["position"]))
    static, moving = rig_tf(positions, meta.get("camera_joints"))
    now = node.get_clock().now().to_msg()
    for t in static:
        t.header.stamp = now
    pub_static = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pub_static.publish(TFMessage(transforms=static))
    pub_tf = node.create_publisher(TFMessage, "/tf", 100)

    def tick():
        now = node.get_clock().now().to_msg()
        for t in moving:
            t.header.stamp = now
        pub_tf.publish(TFMessage(transforms=moving))        # tf first: it is there when the images arrive
        for pub, msg in out:
            msg.header.stamp = now
            pub.publish(msg)
    node.create_timer(1.0 / a.rate, tick)
    print(f"fixture_pub: {a.fixture}: {len(out)} streams + tf ({len(static)} static, {len(moving)} moving) at {a.rate} Hz",
          flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
