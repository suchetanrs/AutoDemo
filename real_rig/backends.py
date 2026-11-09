"""Real-rig backends of execution/interfaces.py (picked by tools/entry.py --backend real).

RealCamera: one scene-camera snapshot per capture() (rr.CAPTURE: ssh = dds_capture.py in a throwaway subscribe-only
container ON the rig, copied back; dds = dds_capture.py in a laptop ROS container), converted to the perception capture
format by convert.py (URDF FK at the recorded joints, scene-cam pitch/roll override rr.CAM_PITCH / CAM_ROLL, minus the
camera-to-arm residual rr.CAM_OFFSET). Needs ssh (+ R1_SSH_OPTS in a container) / docker and PIL.

RealRobot: BOTH arms through one executor.Executor per arm (/left/... and /right/arm_controller/{follow_joint_trajectory,
gripper_cmd}, /left|right/joint_states), one step per call: FollowJointTrajectory goals with its checks (joint feedback
fresh, start within 0.05 rad, peak speed <= 0.30 rad/s, URDF limits, tracking <= 0.15 rad, result + settle); a both_arms
trajectory = the two arms' goals sent together; GripperCommand goals (blocking until the result). ANY failure: cancel
every active goal (the JTCs hold), raise, and refuse every later command (hold_on_failure: the task must not home or
open a gripper). Dry run unless execute=True (or R1_EXECUTE=1): nothing is sent, the checks still run. Runs where rclpy
+ control_msgs + CycloneDDS on the rig's LAN exist (rr.ros_docker(), or the MoveIt image with the cyclone libs mounted).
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
GOAL_TOL = 0.045            # |q - goal| after a trajectory (R1: up to 0.035 under load); < the next start check (0.05)
LEFT = [f"left_joint{i}" for i in range(1, 7)]


class RealCamera(CameraSource):
    def __init__(self, capture=None, domain=None, pitch_deg=rr.CAM_PITCH, roll_deg=rr.CAM_ROLL, offset=rr.CAM_OFFSET):
        self.mode = capture or rr.CAPTURE
        self.domain = rr.DOMAIN if domain is None else domain
        self.pitch, self.roll, self.offset = pitch_deg, roll_deg, offset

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
        convert.convert(os.path.join(raw, caps[-1]), out_dir, pitch_deg=self.pitch, roll_deg=self.roll, offset=self.offset)
        return out_dir


class RealRobot(RobotExecutor):
    hold_on_failure = True      # tasks must not recover (home / open the gripper) after a failed step: stop and hold

    def __init__(self, execute=None, domain=None, **limits):
        """limits: executor CLI settings, may only tighten them (vmax, start_tol, track_tol, stale, settle, grip_tol, ...)."""
        self.execute_goals = os.environ.get("R1_EXECUTE") == "1" if execute is None else execute
        self.domain = rr.DOMAIN if domain is None else domain
        argv = ["-"] + (["--execute"] if self.execute_goals else [])
        for k, v in limits.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        a = rx.parser().parse_args(argv)
        self.args = {"right": a}
        b = rx.parser().parse_args(argv)
        for k in ("joint_states", "traj_action", "gripper_action"):
            setattr(b, k, getattr(a, k).replace("/right/", "/left/", 1))
        self.args["left"] = b
        self.exs = None
        self.failed = None
        self.n = 0

    # ------------------------------------------------------------------ connection
    def _ex(self, arm=None):
        if self.failed:
            raise RuntimeError(f"robot stopped after a failure ({self.failed}): restart to continue")
        if self.exs is None:
            exs = {}
            for arm_, joints in (("right", RIGHT), ("left", LEFT)):
                ex = rx.Executor(self.args[arm_], {"steps": [], "joint_names": joints})
                ex.check_names()
                ex.start_ros(self.domain, share=exs.get("right"))
                exs[arm_] = ex
            t0 = time.monotonic()
            while min(e.feed.n for e in exs.values()) < 20 and time.monotonic() - t0 < self.args["right"].discovery_s:
                time.sleep(0.05)
            if self.execute_goals:
                from control_msgs.action import FollowJointTrajectory, GripperCommand
                from rclpy.action import ActionClient
                for ex in exs.values():
                    problems = ex.check_graph()
                    if problems:
                        raise RuntimeError("; ".join(p[1] for p in problems))
                    ex.traj_client = ActionClient(ex.node, FollowJointTrajectory, ex.a.traj_action, callback_group=ex.cbg)
                    ex.grip_client = ActionClient(ex.node, GripperCommand, ex.a.gripper_action, callback_group=ex.cbg)
                    for c, name in ((ex.traj_client, ex.a.traj_action), (ex.grip_client, ex.a.gripper_action)):
                        if not c.wait_for_server(timeout_sec=3.0):
                            raise RuntimeError(f"{name} server not available")
            self.exs = exs
        return self.exs if arm is None else self.exs[arm]

    def _step(self, fn):
        try:
            return fn()
        except rx.Fail as e:
            self.failed = e.reason
            raise RuntimeError(f"{e.reason}: {e.detail}; " + "; ".join(
                f"{a}: {ex.cancel_and_hold()}" for a, ex in self.exs.items())) from e

    # ------------------------------------------------------------------ state
    def state(self, timeout=10.0):
        arms = {}
        for arm, ex in self._ex().items():
            t0 = time.monotonic()
            while True:
                try:
                    q, g = ex.q_fresh()
                    break
                except rx.Fail:
                    if time.monotonic() - t0 > timeout:
                        raise TimeoutError(f"no fresh {ex.a.joint_states}")
                    time.sleep(0.01)
            arms[arm] = dict(q=q.tolist(), grip=float(g or 0.0), fingers=[float(g or 0.0) / 2] * 2)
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
        exs = list(self._ex().values())

        def run():
            t_end = time.monotonic() + dt
            while time.monotonic() < t_end:
                for ex in exs:
                    ex.watch()
                time.sleep(0.005)
        self._step(run)

    def add_listener(self, cb):
        pass

    # ------------------------------------------------------------------ motion
    def execute(self, names, t, q, qd=None, settle_tol=0.01, settle_timeout=3.0, record=False):
        """One arm, or both arms as two FollowJointTrajectory goals sent together (each starts on arrival: header stamp
        0; a failure of either cancels both)."""
        names = list(names)
        arms = [a for a, J in (("left", LEFT), ("right", RIGHT)) if set(J) <= set(names)]
        if not arms or set(names) - set(LEFT if "left" in arms else []) - set(RIGHT if "right" in arms else []):
            raise ValueError(f"real rig: a trajectory must hold all 6 joints of an arm (got joints {names})")
        if qd is None:
            raise ValueError("real rig: MoveIt's trajectory velocities are required (qd)")
        exs = self._ex()
        ts = np.asarray(t, float)
        keep = ts > 1e-9                      # the start state is not a goal point
        self.n += 1
        steps = {}
        for arm in arms:
            J = RIGHT if arm == "right" else LEFT
            idx = [names.index(j) for j in J]
            Q, V = np.asarray(q, float)[:, idx], np.asarray(qd, float)[:, idx]
            pts = [[float(tt), qq.tolist(), v.tolist()] for tt, qq, v in zip(ts[keep], Q[keep], V[keep])]
            pts[-1][2] = [0.0] * 6
            steps[arm] = dict(kind="traj", label=f"traj{self.n}_{arm}", q_start=Q[0].tolist(), points=pts,
                              goal_tol=max(settle_tol, GOAL_TOL), q_end=Q[-1])
        t_wall = time.time()
        if len(arms) == 1:
            self._step(lambda: exs[arms[0]].traj(steps[arms[0]], self.n))
        else:
            self._step(lambda: self._both(steps))
        final, err = {}, 0.0
        for arm in arms:
            q_now, _ = exs[arm].q_fresh()
            final[arm] = q_now.tolist()
            err = max(err, float(np.max(np.abs(q_now - steps[arm]["q_end"]))))
        return {"final_q": final, "final_joint_err": err, "exec_wall_s": round(time.time() - t_wall, 2),
                "traj_duration_s": round(float(ts[-1]), 3), "q_end": {a: steps[a]["q_end"].tolist() for a in arms},
                "history": []}

    def _both(self, steps):
        """Both arms' goals from two threads; the first failure stops the other (its monitor raises) and is re-raised
        (the caller cancels every active goal)."""
        import threading
        exs, errs = self.exs, {}

        def run(arm):
            try:
                exs[arm].traj(steps[arm], self.n)
            except Exception as e:  # noqa: BLE001
                errs[arm] = e
                for other in exs.values():
                    other.stop.set()
        th = [threading.Thread(target=run, args=(a,), daemon=True) for a in steps]
        for x in th:
            x.start()
        for x in th:
            x.join()
        for ex in exs.values():
            ex.stop.clear()
        if errs:
            e = next((e for e in errs.values() if isinstance(e, rx.Fail) and e.reason != "operator_stop"),
                     next(iter(errs.values())))
            raise e if isinstance(e, rx.Fail) else rx.Fail("unexpected_error", repr(e))

    def gripper(self, arm, width, speed=None, effort=None):
        """Blocks until the GripperCommand result. speed: not settable through GripperCommand (the rig's gripper
        controller moves at its own speed); effort: not sent (arms_ll ignores GripperCommand max_effort)."""
        ex = self._ex(arm)
        q_now, _ = ex.q_fresh()
        self.n += 1
        self._step(lambda: ex.gripper(dict(kind="gripper", label=f"gripper{self.n}_{arm}", width=float(width)), self.n, q_now))

    def close(self):
        if self.exs is not None:
            for ex in self.exs.values():
                ex.shutdown()


def make():
    return RealCamera(), RealRobot()

