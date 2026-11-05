"""Real-rig backends of execution/interfaces.py (picked by tools/entry.py --backend real).

RealCamera: one scene-camera snapshot per capture() (rr.CAPTURE: ssh = dds_capture.py in a throwaway subscribe-only
container ON the rig, copied back; dds = dds_capture.py in a laptop ROS container), converted to the perception capture
format by convert.py (URDF FK at the recorded joints, scene-cam pitch/roll override rr.CAM_PITCH / CAM_ROLL). Host side:
needs ssh / docker and PIL.

RealRobot: the RIGHT arm through executor.Executor, one step per call: FollowJointTrajectory goals with its checks (joint
feedback fresh, start within 0.05 rad, peak speed <= 0.30 rad/s, URDF limits, tracking <= 0.15 rad, result + settle);
GripperCommand goals (blocking until the result). ANY failure: cancel the active goal (the JTC holds), raise, and refuse
every later command. The left arm is read, never commanded. Dry run unless execute=True (or R1_EXECUTE=1): nothing is
sent, the checks still run. Runs where rclpy + control_msgs + CycloneDDS on the rig's LAN exist (rr.ros_docker()).
Joint states are never republished (add_listener is a no-op), so nothing is published next to the rig.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import executor as rx  # noqa: E402
import rr  # noqa: E402

from execution.interfaces import CameraSource, RobotExecutor  # noqa: E402

RIGHT = [f"right_joint{i}" for i in range(1, 7)]
LEFT = [f"left_joint{i}" for i in range(1, 7)]


class RealCamera(CameraSource):
    def __init__(self, capture=None, domain=None, pitch_deg=rr.CAM_PITCH, roll_deg=rr.CAM_ROLL):
        self.mode = capture or rr.CAPTURE
        self.domain = rr.DOMAIN if domain is None else domain
        self.pitch, self.roll = pitch_deg, roll_deg

    def grab(self, raw):
        """Raw snapshot into raw/capN/ (dds_capture.py format)."""
        if self.mode == "ssh":
            import rig_capture
            return rig_capture.capture(raw, 1, self.domain, "cap")
        os.makedirs(raw, exist_ok=True)
        rc, out = rr.log_run(rr.ros_docker(f"suchetan_rr_cap_{os.getpid()}", raw,
                                           f"python3 /rr/dds_capture.py /work --n 1 --cams {rr.CAM}", self.domain),
                             log=os.path.join(raw, "capture.log"), timeout=180, check=False)
        if rc != 0:
            raise rr.Refuse("capture_failed", f"dds_capture rc {rc} on domain {self.domain}: " + " | ".join(out.strip().splitlines()[-3:]))
        return raw

    def capture(self, out_dir):
        import convert
        raw = self.grab(os.path.join(out_dir, "raw"))
        caps = sorted(c for c in os.listdir(raw) if c.startswith("cap") and os.path.isdir(os.path.join(raw, c)))
        if not caps:
            raise rr.Refuse("capture_failed", f"no capN folder in {raw}")
        convert.convert(os.path.join(raw, caps[-1]), out_dir, pitch_deg=self.pitch, roll_deg=self.roll)
        return out_dir


class RealRobot(RobotExecutor):
    def __init__(self, execute=None, domain=None, **limits):
        """limits: executor CLI settings, may only tighten them (vmax, start_tol, track_tol, stale, settle, grip_tol, ...)."""
        self.execute_goals = os.environ.get("R1_EXECUTE") == "1" if execute is None else execute
        self.domain = rr.DOMAIN if domain is None else domain
        argv = ["-"] + (["--execute"] if self.execute_goals else [])
        for k, v in limits.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        self.args = rx.parser().parse_args(argv)
        self.ex = None
        self.failed = None
        self.n = 0

    # ------------------------------------------------------------------ connection
    def _ex(self):
        if self.failed:
            raise RuntimeError(f"robot stopped after a failure ({self.failed}): restart to continue")
        if self.ex is None:
            from sensor_msgs.msg import JointState
            from rclpy.qos import qos_profile_sensor_data
            ex = rx.Executor(self.args, {"steps": [], "joint_names": RIGHT})
            ex.check_names()
            ex.start_ros(self.domain)
            self.left = rx.JointFeed(LEFT, "left_gripper")
            ex.node.create_subscription(JointState, "/left/joint_states",
                                        lambda m: self.left.update(list(m.name), list(m.position)),
                                        qos_profile_sensor_data, callback_group=ex.cbg)
            t0 = time.monotonic()
            while ex.feed.n < 20 and time.monotonic() - t0 < self.args.discovery_s:
                time.sleep(0.05)
            problems = ex.check_graph() if self.execute_goals else []
            if problems:
                raise RuntimeError("; ".join(p[1] for p in problems))
            if self.execute_goals:
                from control_msgs.action import FollowJointTrajectory, GripperCommand
                from rclpy.action import ActionClient
                ex.traj_client = ActionClient(ex.node, FollowJointTrajectory, self.args.traj_action, callback_group=ex.cbg)
                ex.grip_client = ActionClient(ex.node, GripperCommand, self.args.gripper_action, callback_group=ex.cbg)
                for c, name in ((ex.traj_client, self.args.traj_action), (ex.grip_client, self.args.gripper_action)):
                    if not c.wait_for_server(timeout_sec=3.0):
                        raise RuntimeError(f"{name} server not available")
            self.ex = ex
        return self.ex

    def _step(self, fn):
        try:
            return fn()
        except rx.Fail as e:
            self.failed = e.reason
            raise RuntimeError(f"{e.reason}: {e.detail}; {self.ex.cancel_and_hold()}") from e

    # ------------------------------------------------------------------ state
    def state(self, timeout=10.0):
        ex = self._ex()
        t0 = time.monotonic()
        while True:
            try:
                q, g = ex.q_fresh()
                break
            except rx.Fail:
                if time.monotonic() - t0 > timeout:
                    raise TimeoutError(f"no fresh {self.args.joint_states}")
                time.sleep(0.01)
        ql, gl, _ = self.left.get()
        arms = {"right": dict(q=q.tolist(), grip=float(g or 0.0), fingers=[float(g or 0.0) / 2] * 2)}
        if ql is not None:
            arms["left"] = dict(q=ql.tolist(), grip=float(gl or 0.0), fingers=[float(gl or 0.0) / 2] * 2)
        return {"t": time.monotonic(), "arms": arms}

    def wait(self, pred=lambda st: True, timeout=10.0):
        end = time.monotonic() + timeout
        while True:
            st = self.state(timeout=max(0.0, end - time.monotonic()))
            if pred(st):
                return st
            if time.monotonic() > end:
                raise TimeoutError("timeout")
            time.sleep(0.005)

    def sleep(self, dt):
        ex = self._ex()
        self._step(lambda: ex.wait(dt))

    def add_listener(self, cb):
        pass

    # ------------------------------------------------------------------ motion
    def execute(self, names, t, q, qd=None, settle_tol=0.01, settle_timeout=3.0, record=False):
        names = list(names)
        if any(n.startswith("left_") for n in names) or sorted(set(names) & set(RIGHT)) != sorted(RIGHT):
            raise ValueError(f"real rig: only the right arm is commanded (got joints {names})")
        if qd is None:
            raise ValueError("real rig: MoveIt's trajectory velocities are required (qd)")
        ex = self._ex()
        idx = [names.index(j) for j in RIGHT]
        ts, Q, qd = np.asarray(t, float), np.asarray(q, float)[:, idx], np.asarray(qd, float)[:, idx]
        keep = ts > 1e-9                      # the start state is not a goal point
        pts = [[float(tt), qq.tolist(), v.tolist()] for tt, qq, v in zip(ts[keep], Q[keep], qd[keep])]
        pts[-1][2] = [0.0] * 6
        self.n += 1
        step = dict(kind="traj", label=f"traj{self.n}", q_start=Q[0].tolist(), points=pts, goal_tol=max(settle_tol, 0.03))
        t_wall = time.time()
        self._step(lambda: ex.traj(step, self.n))
        q_now, _ = ex.q_fresh()
        return {"final_q": {"right": q_now.tolist()}, "final_joint_err": float(np.max(np.abs(q_now - Q[-1]))),
                "exec_wall_s": round(time.time() - t_wall, 2), "traj_duration_s": round(float(ts[-1]), 3),
                "q_end": {"right": Q[-1].tolist()}, "history": []}

    def gripper(self, arm, width, speed=None):
        """speed: not settable through GripperCommand (the rig's gripper controller moves at its own speed)."""
        if arm != "right":
            raise ValueError("real rig: only the right gripper is commanded")
        ex = self._ex()
        q_now, _ = ex.q_fresh()
        self.n += 1
        self._step(lambda: ex.gripper(dict(kind="gripper", label=f"gripper{self.n}", width=float(width)), self.n, q_now))

    def close(self):
        if self.ex is not None:
            self.ex.shutdown()


def make():
    return RealCamera(), RealRobot()

