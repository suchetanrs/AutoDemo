#!/usr/bin/env python3
"""The real rig's ROS 2 interface, served by the sim (runs in the sim container next to `gz sim` and ros_gz_bridge;
simulation/launch_sim.sh starts it). Names, types and frames are the rig's (real_rig/README.md, executor.py,
link_check.py, dds_capture.py, description/real_camera_info.yaml), so a client cannot tell the sim from the rig:

  /<arm>/arm_controller/follow_joint_trajectory  control_msgs/action/FollowJointTrajectory, joints <arm>_joint1..6
  /<arm>/arm_controller/gripper_cmd              control_msgs/action/GripperCommand: position = jaw opening [m]
                                                 (0..0.1), max_effort = squeeze per finger [N] (0 = the gripper's 10 N)
  /<arm>/joint_states                            sensor_msgs/JointState <arm>_joint1..6 + <arm>_gripper (jaw opening m)
  /cam_hal/<cam>/color/compressed                sensor_msgs/CompressedImage, JPEG ("bgr8; jpeg compressed bgr8")
  /cam_hal/<cam>/depth/compressedDepth           sensor_msgs/CompressedImage "16UC1; compressedDepth rvl", the rig's raw
                                                 unit (cam_335lg 1 mm, cam_305g* 0.1 mm), frame <cam>_depth
  /cam_hal/<cam>/{color,depth}/camera_info       sensor_msgs/CameraInfo, frames <cam>_color / <cam>_depth (the bridge)
  <arm> = left | right, <cam> = cam_335lg | cam_305g | cam_305g_b. Stamps are sim time.
Sim-only extras: /clock; raw /cam_hal/<cam>/{color,depth}/image_raw (rgb8, 32FC1 m; the bridge, rendered only while
subscribed); the parameters left_gripper_speed / right_gripper_speed [m/s] (jaw speed of the next GripperCommand goals,
0 = at once: GripperCommand has no speed field; the rig's gripper has its own fixed speed).

Behind it (simulation/ros/bridge.yaml): goals become ONE gz.msgs.JointTrajectory each on /piperx/joint_trajectory,
played in-loop by simulation/rig/piperx_rig_system.py; a trajectory goal succeeds when the controller reports its id
on /piperx/<arm>/trajectory_done; a cancel (or a newer goal) holds the arm where it is. Compressed images are encoded
only while someone subscribes to them (the raw stream is subscribed, i.e. rendered, only then).

  python3 simulation/ros/sim_rig.py
"""
import io
import itertools
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Int32
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARMS = ("left", "right")
CAMS = ("cam_335lg", "cam_305g", "cam_305g_b")
DEPTH_UNIT = {"cam_335lg": 1e-3, "cam_305g": 1e-4, "cam_305g_b": 1e-4}   # the rig's raw 16UC1 unit [m]
GRIP_TOL, GRIP_STALL_S, GRIP_TIMEOUT_S = 0.002, 0.5, 15.0                 # [m], [s sim]


def rvl_encode(d):
    """uint16 HxW -> compressed_depth_image_transport 'rvl' payload: 12-byte ConfigHeader (unused for rvl), int32 cols,
    rows, then the RVL stream (run lengths of zeros / non-zeros, zig-zag deltas, 3-bit nibbles, 8 per uint32)."""
    rows, cols = d.shape
    a = d.ravel().astype(np.int64)
    nz = a != 0
    starts = np.concatenate([[0], np.flatnonzero(np.diff(nz.astype(np.int8))) + 1]) if a.size else np.zeros(0, int)
    lens = np.diff(np.concatenate([starts, [a.size]]))
    runs = list(zip(nz[starts], lens))
    if runs and runs[0][0]:
        runs.insert(0, (False, 0))
    if runs and not runs[-1][0]:
        runs.append((True, 0))
    zl = np.array([n for v, n in runs[0::2]], np.int64)
    nzl = np.array([n for v, n in runs[1::2]], np.int64)
    v = a[nz]
    delta = np.diff(np.concatenate([[0], v]))
    zz = (delta << 1) ^ (delta >> 63)
    off = 2 * np.arange(len(zl)) + np.concatenate([[0], np.cumsum(nzl)[:-1]]).astype(np.int64)
    seq = np.empty(2 * len(zl) + len(v), np.int64)
    keep = np.ones(len(seq), bool)
    seq[off], seq[off + 1] = zl, nzl
    keep[off] = keep[off + 1] = False
    seq[keep] = zz
    c = 1 + sum(((seq >> (3 * j)) > 0).astype(np.int64) for j in range(1, 12))     # nibbles per value
    first = np.concatenate([[0], np.cumsum(c)[:-1]])
    idx = np.repeat(np.arange(len(seq)), c)
    i = np.arange(int(c.sum())) - first[idx]
    nib = ((seq[idx] >> (3 * i)) & 7) | ((i < c[idx] - 1).astype(np.int64) << 3)
    nib = np.concatenate([nib, np.zeros(-len(nib) % 8, np.int64)]).reshape(-1, 8)
    words = (nib << np.array([28, 24, 20, 16, 12, 8, 4, 0])).sum(1).astype("<u4")
    return bytes(12) + np.array([cols, rows], "<i4").tobytes() + words.tobytes()


class SimRig(Node):
    def __init__(self):
        super().__init__("sim_rig")
        self.cbg = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.js = {}                  # arm -> (stamp msg, q[6], qd[6], grip)
        self.done = {a: -1 for a in ARMS}
        self.ids = itertools.count(1)
        self.active = {}              # (arm, kind) -> goal id currently owning that arm / gripper
        self.pub_traj = self.create_publisher(JointTrajectory, "/piperx/joint_trajectory", 10)
        self.pub_js = {a: self.create_publisher(JointState, f"/{a}/joint_states", 10) for a in ARMS}
        self.create_subscription(JointState, "/sim/joint_states", self.on_sim_js, 10, callback_group=self.cbg)
        for a in ARMS:
            self.declare_parameter(f"{a}_gripper_speed", 0.0)
            self.create_subscription(Int32, f"/piperx/{a}/trajectory_done", lambda m, a=a: self.done.__setitem__(a, m.data),
                                     10, callback_group=self.cbg)
            ActionServer(self, FollowJointTrajectory, f"/{a}/arm_controller/follow_joint_trajectory",
                         execute_callback=lambda g, a=a: self.run_traj(a, g), goal_callback=lambda r, a=a: self.check_traj(a, r),
                         cancel_callback=lambda g: CancelResponse.ACCEPT, callback_group=self.cbg)
            ActionServer(self, GripperCommand, f"/{a}/arm_controller/gripper_cmd",
                         execute_callback=lambda g, a=a: self.run_grip(a, g), goal_callback=lambda r: GoalResponse.ACCEPT,
                         cancel_callback=lambda g: CancelResponse.ACCEPT, callback_group=self.cbg)
        # compressed camera streams: raw subscription (= rendering) only while the compressed topic has subscribers
        self.cams = {}
        for c in CAMS:
            self.cams[(c, "color")] = [self.create_publisher(CompressedImage, f"/cam_hal/{c}/color/compressed", qos_profile_sensor_data), None]
            self.cams[(c, "depth")] = [self.create_publisher(CompressedImage, f"/cam_hal/{c}/depth/compressedDepth", qos_profile_sensor_data), None]
        self.create_timer(1.0, self.lazy_cameras, callback_group=self.cbg)
        self.get_logger().info("rig interface up: /left|right/arm_controller/{follow_joint_trajectory,gripper_cmd}, "
                               "/left|right/joint_states, /cam_hal/<cam>/{color/compressed,depth/compressedDepth}")

    # ------------------------------------------------------------------ joint states
    def on_sim_js(self, m):
        pos = dict(zip(m.name, m.position))
        vel = dict(zip(m.name, m.velocity)) if len(m.velocity) == len(m.name) else {}
        for a in ARMS:
            names = [f"{a}_joint{i}" for i in range(1, 7)]
            if not all(n in pos for n in names):
                continue
            q, qd = [pos[n] for n in names], [vel.get(n, 0.0) for n in names]
            f1, f2 = pos.get(f"{a}_gripper_joint1", 0.0), pos.get(f"{a}_gripper_joint2", 0.0)
            grip = f1 - f2
            with self.lock:
                self.js[a] = (m.header.stamp, np.array(q), grip)
            out = JointState()
            out.header.stamp = m.header.stamp
            out.name = names + [f"{a}_gripper"]
            out.position = q + [grip]
            out.velocity = qd + [vel.get(f"{a}_gripper_joint1", 0.0) - vel.get(f"{a}_gripper_joint2", 0.0)]
            self.pub_js[a].publish(out)

    def now(self, a):
        """(sim time [s], q, grip) of the arm's latest joint state."""
        with self.lock:
            st, q, g = self.js[a]
        return st.sec + st.nanosec * 1e-9, q, g

    def send(self, names, points, tid=0):
        m = JointTrajectory()
        m.header.frame_id = str(tid)
        m.joint_names = names
        m.points = points
        self.pub_traj.publish(m)

    def hold(self, a):
        _, q, _ = self.now(a)
        self.send([f"{a}_joint{i}" for i in range(1, 7)], [JointTrajectoryPoint(positions=[float(x) for x in q])], next(self.ids))

    # ------------------------------------------------------------------ FollowJointTrajectory
    def check_traj(self, a, req):
        names = list(req.trajectory.joint_names)
        want = [f"{a}_joint{i}" for i in range(1, 7)]
        if sorted(names) != sorted(want) or not req.trajectory.points or a not in self.js:
            self.get_logger().warn(f"{a}: trajectory goal rejected (joints {names}, {len(req.trajectory.points)} points)")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def run_traj(self, a, gh):
        tr = gh.request.trajectory
        want = [f"{a}_joint{i}" for i in range(1, 7)]
        order = [list(tr.joint_names).index(n) for n in want]
        pts = [JointTrajectoryPoint(positions=[float(p.positions[k]) for k in order], time_from_start=p.time_from_start)
               for p in tr.points]
        tid = next(self.ids)
        self.active[(a, "arm")] = tid
        self.send(want, pts, tid)        # header stamp 0 = start now (the rig's convention too)
        res = FollowJointTrajectory.Result()
        while self.done[a] != tid:
            if gh.is_cancel_requested:
                self.hold(a)
                gh.canceled()
                res.error_string = "canceled: holding"
                return res
            if self.active.get((a, "arm")) != tid:      # a newer goal replaced this one
                gh.abort()
                res.error_code, res.error_string = FollowJointTrajectory.Result.INVALID_GOAL, "preempted by a newer goal"
                return res
            time.sleep(0.002)
        gh.succeed()
        res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return res

    # ------------------------------------------------------------------ GripperCommand
    def run_grip(self, a, gh):
        w = float(np.clip(gh.request.command.position, 0.0, 0.1))
        f = max(0.0, float(gh.request.command.max_effort))
        v = max(0.0, float(self.get_parameter(f"{a}_gripper_speed").value))
        tid = next(self.ids)
        self.active[(a, "grip")] = tid
        self.send([f"{a}_gripper"], [JointTrajectoryPoint(positions=[w], velocities=[v], effort=[f])])
        res = GripperCommand.Result()
        t0, _, g = self.now(a)
        last_move, g_ref = t0, g
        while True:
            t, _, g = self.now(a)
            res.position = g
            if abs(g - g_ref) > 2e-4:
                last_move, g_ref = t, g
            if abs(g - w) < GRIP_TOL:
                res.reached_goal = True
                break
            ramp = abs(w - g) / v if v > 0 else 0.0           # a slow close is still on its way, not stalled
            if t - last_move > GRIP_STALL_S and t - t0 > ramp + GRIP_STALL_S:
                res.stalled = True                             # on an object (gripper_action_controller allow_stalling)
                break
            if gh.is_cancel_requested:
                self.send([f"{a}_gripper"], [JointTrajectoryPoint(positions=[g])])
                gh.canceled()
                return res
            if self.active.get((a, "grip")) != tid or t - t0 > GRIP_TIMEOUT_S:
                gh.abort()
                return res
            time.sleep(0.005)
        gh.succeed()
        return res

    # ------------------------------------------------------------------ cameras
    def lazy_cameras(self):
        for (c, k), slot in self.cams.items():
            want = slot[0].get_subscription_count() > 0
            if want and slot[1] is None:
                slot[1] = self.create_subscription(Image, f"/cam_hal/{c}/{k}/image_raw", lambda m, c=c, k=k: self.on_raw(c, k, m),
                                                   2, callback_group=self.cbg)    # reliable: big best-effort images get lost
            elif not want and slot[1] is not None:
                self.destroy_subscription(slot[1])
                slot[1] = None

    def on_raw(self, c, k, m):
        out = CompressedImage()
        out.header = m.header
        if k == "color":
            from PIL import Image as PILImage
            rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // 3, 3)[:, :m.width]
            buf = io.BytesIO()
            PILImage.fromarray(rgb).save(buf, "JPEG", quality=95)
            out.format, out.data = "bgr8; jpeg compressed bgr8", buf.getvalue()
        else:
            d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
            raw = np.where(np.isfinite(d) & (d > 0), np.round(d / DEPTH_UNIT[c]), 0).clip(0, 65535).astype(np.uint16)
            out.format, out.data = "16UC1; compressedDepth rvl", rvl_encode(raw)
        self.cams[(c, k)][0].publish(out)


def main():
    rclpy.init()
    node = SimRig()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
