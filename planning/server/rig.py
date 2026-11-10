"""The rig's ROS 2 interface as the planning node uses it (same names on the sim and the real rig, simulation/README.md):
  /<arm>/joint_states                             sensor_msgs/JointState  <arm>_joint1..6 + <arm>_gripper (jaw opening m)
  /<arm>/arm_controller/follow_joint_trajectory   control_msgs/action/FollowJointTrajectory
  /<arm>/arm_controller/gripper_cmd               control_msgs/action/GripperCommand (position = opening m, max_effort N)
Robot time = the joint-state stamps. Reads joint states, never publishes them. Optional jaw speed: a double parameter
`<arm>_gripper_speed` on the node named by gripper_speed_node (the sim's sim_rig offers it; GripperCommand has no
speed field); skipped when that node is absent.
"""
import threading
import time

import numpy as np

ARMS = ("left", "right")


class Rig:
    def __init__(self, node, cbg, gripper_speed_node="sim_rig"):
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        from rclpy.action import ActionClient
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        self.node, self.cbg = node, cbg
        self.cv = threading.Condition()
        self.arms, self.state_, self.n = {}, None, 0
        self.recorders = []
        self.speed_node = gripper_speed_node
        self.grip_speed = {}
        # depth 1: while MoveIt holds the GIL only the newest state is delivered afterwards, never a backlog
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for a in ARMS:
            node.create_subscription(JointState, f"/{a}/joint_states", lambda m, a=a: self._on_js(a, m), latest,
                                     callback_group=cbg)
        self.traj = {a: ActionClient(node, FollowJointTrajectory, f"/{a}/arm_controller/follow_joint_trajectory",
                                     callback_group=cbg) for a in ARMS}
        self.grip = {a: ActionClient(node, GripperCommand, f"/{a}/arm_controller/gripper_cmd", callback_group=cbg)
                     for a in ARMS}

    # ---------------------------------------------------------------- joint states
    def _on_js(self, a, m):
        pos = dict(zip(m.name, m.position))
        names = [f"{a}_joint{i}" for i in range(1, 7)]
        if not all(n in pos for n in names):
            return
        self.arms[a] = {"q": [float(pos[n]) for n in names], "grip": float(pos.get(f"{a}_gripper", 0.0))}
        if len(self.arms) < len(ARMS):
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with self.cv:
            st = {"t": t, **{k: dict(v) for k, v in self.arms.items()}}
            for rec in self.recorders:
                rec.append({"t": t, **{k: v["q"] for k, v in self.arms.items()}})
            self.state_, self.n = st, self.n + 1
            self.cv.notify_all()

    def wait(self, pred=lambda st: True, timeout=10.0):
        """Block until a NEW joint state satisfies pred -> {t, left: {q, grip}, right: {q, grip}}."""
        end = time.time() + timeout
        with self.cv:
            seen = self.n
            while True:
                if self.n > seen:
                    seen = self.n
                    if pred(self.state_):
                        return self.state_
                left = end - time.time()
                if left <= 0:
                    raise TimeoutError("no /left|right/joint_states" if self.n == 0 else "timeout waiting for the robot")
                self.cv.wait(left)

    def state(self, timeout=10.0):
        return self.wait(timeout=timeout)

    def sleep(self, dt):
        """dt seconds of robot time."""
        t0 = self.wait()["t"]
        self.wait(lambda st: st["t"] >= t0 + dt, max(10.0, 20 * dt))

    @staticmethod
    def result(fut, timeout, what):
        end = time.time() + timeout
        while not fut.done():
            if time.time() > end:
                raise TimeoutError(f"{what}: no response within {timeout:.0f} s")
            time.sleep(0.002)
        return fut.result()

    # ---------------------------------------------------------------- arms
    def _send(self, arms, timeout, cancelled=lambda: False):
        """{arm: (t, q, qd)} -> one FollowJointTrajectory goal per arm, sent together; waits for every result."""
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        futs = {}
        for a, (t, q, qd) in arms.items():
            g = FollowJointTrajectory.Goal()
            g.trajectory.joint_names = [f"{a}_joint{i}" for i in range(1, 7)]       # header stamp 0 = start now
            for k, tk in enumerate(t):
                p = JointTrajectoryPoint(positions=[float(x) for x in q[k]], time_from_start=Duration(
                    sec=int(tk), nanosec=int(round((tk - int(tk)) * 1e9)) % 1000000000))
                if qd is not None:
                    p.velocities = [float(x) for x in qd[k]]
                g.trajectory.points.append(p)
            if not self.traj[a].wait_for_server(timeout_sec=10.0):
                raise RuntimeError(f"/{a}/arm_controller/follow_joint_trajectory not available")
            futs[a] = self.traj[a].send_goal_async(g)
        handles = {a: self.result(f, 10.0, f"{a} FollowJointTrajectory goal") for a, f in futs.items()}
        for a, h in handles.items():
            if not h.accepted:
                raise RuntimeError(f"{a}: FollowJointTrajectory goal rejected")
        rfuts = {a: h.get_result_async() for a, h in handles.items()}
        end = time.time() + timeout
        while not all(f.done() for f in rfuts.values()):
            if cancelled():
                for h in handles.values():
                    h.cancel_goal_async()
                raise RuntimeError("canceled")
            if time.time() > end:
                raise TimeoutError("FollowJointTrajectory: no result in time")
            time.sleep(0.005)
        for a, f in rfuts.items():
            r = f.result()
            if r.status != 4:     # GoalStatus.STATUS_SUCCEEDED
                raise RuntimeError(f"{a}: FollowJointTrajectory status {r.status} '{r.result.error_string}'")

    def execute(self, names, t, q, qd=None, settle_tol=0.005, settle_timeout=3.0, cancelled=lambda: False):
        """Play a planned trajectory (unchanged: positions, velocities, times) on the arms it contains, wait for the end
        and settling (until within settle_tol or settle_timeout s of robot time). -> dict (final_q {arm: q6},
        final_joint_err, exec_wall_s, history [{t, left: q6, right: q6}])."""
        ts, qs = np.asarray(t, float), np.asarray(q, float)
        qds = None if qd is None else np.asarray(qd, float)
        arms = {}
        for a in ARMS:
            idx = [names.index(f"{a}_joint{i}") for i in range(1, 7) if f"{a}_joint{i}" in names]
            if len(idx) == 6:
                arms[a] = (ts, qs[:, idx], None if qds is None else qds[:, idx])
        hist = []
        with self.cv:
            self.recorders.append(hist)
        t_wall = time.time()
        dur = float(ts[-1]) if len(ts) else 0.0
        q_end = {a: v[1][-1] for a, v in arms.items()}

        def err(s):
            return max(float(np.max(np.abs(np.array(s[a]["q"]) - q_end[a]))) for a in q_end)
        try:
            self._send(arms, 60 + 20 * dur, cancelled)
            t_done = self.wait()["t"]
            st = self.wait(lambda s: err(s) < settle_tol or s["t"] > t_done + settle_timeout, 60 + 20 * settle_timeout)
        finally:
            with self.cv:
                self.recorders.remove(hist)
        return {"final_q": {a: st[a]["q"] for a in q_end}, "final_joint_err": err(st),
                "exec_wall_s": round(time.time() - t_wall, 2), "history": hist}

    # ---------------------------------------------------------------- grippers
    def _set_speed(self, arm, v):
        if not self.speed_node or self.grip_speed.get(arm, 0.0) == v:
            return
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        cli = self.node.create_client(SetParameters, f"/{self.speed_node}/set_parameters", callback_group=self.cbg)
        try:
            if not cli.wait_for_service(timeout_sec=0.5):
                self.speed_node = ""          # the rig offers no jaw speed (real rig): fixed speed from now on
                return
            req = SetParameters.Request(parameters=[Parameter(name=f"{arm}_gripper_speed", value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))])
            if self.result(cli.call_async(req), 5.0, "set gripper speed").results[0].successful:
                self.grip_speed[arm] = v
        finally:
            self.node.destroy_client(cli)

    def gripper(self, arm, width, effort=0.0, speed=0.0, settle=0.3, timeout=30.0):
        """GripperCommand to opening `width` [m] (effort: N per finger, 0 = rig default; speed m/s where offered), wait for
        its result, settle `settle` s of robot time, read the measured opening. -> dict."""
        from control_msgs.action import GripperCommand
        self._set_speed(arm, max(0.0, float(speed)))
        if not self.grip[arm].wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"/{arm}/arm_controller/gripper_cmd not available")
        g = GripperCommand.Goal()
        g.command.position, g.command.max_effort = float(width), max(0.0, float(effort))
        h = self.result(self.grip[arm].send_goal_async(g), 10.0, f"{arm} GripperCommand goal")
        if not h.accepted:
            raise RuntimeError(f"{arm}: GripperCommand goal rejected")
        r = self.result(h.get_result_async(), timeout, f"{arm} GripperCommand result")
        self.sleep(settle)
        return {"ok": r.status == 4, "width": float(self.state()[arm]["grip"]), "reached_goal": bool(r.result.reached_goal),
                "stalled": bool(r.result.stalled), "status": int(r.status)}
