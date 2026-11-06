#!/usr/bin/env python3
"""Fake arm (--arm right, default; left: the same with /left/ names) for the executor tests: /right/joint_states at 200 Hz, a FollowJointTrajectory server on
/right/arm_controller/follow_joint_trajectory and a GripperCommand server on /right/arm_controller/gripper_cmd, with
injectable faults. ISOLATED: the tests run it on a private ROS_DOMAIN_ID with LOCALHOST discovery, never on the rig's.

  python3 fake_rig.py --start '[q1..q6]' --mode ok|reject|abort|stale|start_mismatch|track|empty_grasp --log GOALS.json
Modes: reject = every trajectory goal rejected; abort = the first trajectory aborted at 40 % of its duration;
stale = joint_states stop 30 % into the first trajectory; start_mismatch = joints start 0.10 rad off on J2;
track = the arm freezes 30 % into the first trajectory (the goal keeps running); empty_grasp = the close finds no wall.
Cancel = hold (decelerate_on_cancel false). GOALS.json logs every goal / cancel received.
"""
import argparse
import sys
import json
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

ARM = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else "right"
JOINTS = [f"{ARM}_joint{i}" for i in range(1, 7)]


class Fake(Node):
    def __init__(self, a):
        super().__init__(f"fake_{ARM}_arm")
        self.a = a
        self.q = np.array(json.loads(a.start), float)
        if a.mode == "start_mismatch":
            self.q[1] += 0.10
        self.grip = 0.0
        self.holding = False
        self.publish_js = True
        self.frozen = False
        self.lock = threading.Lock()
        self.events = []
        cbg = ReentrantCallbackGroup()
        self.pub = self.create_publisher(JointState, f"/{ARM}/joint_states", 10)
        self.create_timer(0.005, self.tick, callback_group=cbg)
        ActionServer(self, FollowJointTrajectory, f"/{ARM}/arm_controller/follow_joint_trajectory", self.exec_traj,
                     goal_callback=self.goal_traj, cancel_callback=self.cancel, callback_group=cbg)
        ActionServer(self, GripperCommand, f"/{ARM}/arm_controller/gripper_cmd", self.exec_grip,
                     goal_callback=lambda g: self.log("gripper_goal", position=g.command.position) or GoalResponse.ACCEPT,
                     cancel_callback=self.cancel, callback_group=cbg)
        self.n_traj = 0

    def log(self, kind, **k):
        self.events.append(dict(t=time.time(), kind=kind, **k))
        with open(self.a.log, "w") as f:
            json.dump(self.events, f, indent=1)

    def tick(self):
        if not self.publish_js:
            return
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            m.name = [f"{ARM}_gripper"] + JOINTS
            m.position = [float(self.grip)] + [float(v) for v in self.q]
        self.pub.publish(m)

    def goal_traj(self, goal):
        self.log("traj_goal", points=len(goal.trajectory.points), joints=list(goal.trajectory.joint_names))
        if self.a.mode == "reject" or list(goal.trajectory.joint_names) != JOINTS:
            self.log("traj_rejected")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel(self, _):
        self.log("cancel")
        return CancelResponse.ACCEPT

    def exec_traj(self, gh):
        self.n_traj += 1
        first = self.n_traj == 1
        tr = gh.request.trajectory
        ts = np.array([0.0] + [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in tr.points])
        with self.lock:
            Q = np.vstack([self.q] + [list(p.positions) for p in tr.points])
        T = ts[-1]
        t0 = time.monotonic()
        res = FollowJointTrajectory.Result()
        while True:
            t = time.monotonic() - t0
            if gh.is_cancel_requested:
                gh.canceled()
                self.log("traj_canceled", at=t)
                return res
            if first and self.a.mode == "abort" and t > 0.4 * T:
                res.error_code, res.error_string = -4, "fake: path tolerance violated"
                gh.abort()
                self.log("traj_aborted", at=t)
                return res
            if first and self.a.mode == "stale" and t > 0.3 * T:
                self.publish_js = False
            if first and self.a.mode == "track" and t > 0.3 * T:
                self.frozen = True
            if not self.frozen:
                q = np.array([np.interp(min(t, T), ts, Q[:, j]) for j in range(6)])
                with self.lock:
                    self.q = q
            if t >= T and not self.frozen:
                break
            time.sleep(0.002)
        gh.succeed()
        self.log("traj_succeeded", T=T)
        return res

    def exec_grip(self, gh):
        target = gh.request.command.position
        if target <= 0.0005:
            if self.holding is None:
                target = 0.0014
            elif self.a.mode == "empty_grasp":
                target = 0.0014
            elif not self.holding and self.grip > 0.05:
                target, self.holding = 0.0027, True        # closes on the bowl wall
            else:
                target = 0.0014
        elif self.holding:
            self.holding = None                            # opened over the tub: the bowl is gone
        g0, t0 = self.grip, time.monotonic()
        while time.monotonic() - t0 < 0.5:
            if gh.is_cancel_requested:
                gh.canceled()
                return GripperCommand.Result()
            with self.lock:
                self.grip = g0 + (target - g0) * (time.monotonic() - t0) / 0.5
            time.sleep(0.005)
        with self.lock:
            self.grip = target
        r = GripperCommand.Result()
        r.position, r.stalled, r.reached_goal = target, abs(target - gh.request.command.position) > 0.001, True
        gh.succeed()
        self.log("gripper_done", position=target)
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--mode", default="ok")
    ap.add_argument("--log", required=True)
    ap.add_argument("--arm", default="right")
    a = ap.parse_args()
    rclpy.init()
    n = Fake(a)
    n.log("up", mode=a.mode)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
