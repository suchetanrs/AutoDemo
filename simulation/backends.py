"""Sim backends of execution/interfaces.py: a thin ROS 2 client of the rig interface the sim serves
(simulation/ros/sim_rig.py: the real rig's action / topic names and types, see simulation/README.md).
Runs in the MoveIt image (rclpy; control_msgs, ros_gz_interfaces and CycloneDDS mounted by tools/run.sh). One RigClient
per process (own rclpy context: MoveIt's rclpy may share the process), shared by camera and robot, created on first use.

What stays sim-specific (until one backend serves both, a later batch): robot time = SIM time (joint_states stamps), the
world unpause (ros_gz ControlWorld), the jaw speed (sim_rig parameter: GripperCommand has no speed field), the scorer's
status topic, and settle checks against sim time.

    camera, robot = make(unpause=True)
"""
import os
import threading
import time

import numpy as np

from execution.interfaces import CameraSource, RobotExecutor

ARMS = ("left", "right")
STATUS_TOPIC = "/table_clean/status"


def _stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class RigClient:
    """ROS 2 node of the sim backend: latest arm state from /left|right/joint_states (sim-time stamps), the arms'
    FollowJointTrajectory / GripperCommand action clients, the world control service, the status topic."""

    def __init__(self):
        import rclpy
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(f"autodemo_sim_backend_{os.getpid()}", context=self.ctx)
        self.cbg = ReentrantCallbackGroup()
        self.cv = threading.Condition()
        self.arms, self.state, self.n = {}, None, 0
        self.listeners = []
        # depth 1: after the GIL was held (MoveIt planning) only the newest state is delivered, never a backlog
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for a in ARMS:
            self.node.create_subscription(JointState, f"/{a}/joint_states", lambda m, a=a: self._on_js(a, m),
                                          latest, callback_group=self.cbg)
        self.traj = {a: ActionClient(self.node, FollowJointTrajectory, f"/{a}/arm_controller/follow_joint_trajectory",
                                     callback_group=self.cbg) for a in ARMS}
        self.grip = {a: ActionClient(self.node, GripperCommand, f"/{a}/arm_controller/gripper_cmd", callback_group=self.cbg)
                     for a in ARMS}
        self.pub_status = self.node.create_publisher(String, STATUS_TOPIC, 10)
        self.grip_speed = {}
        self.goals_sent = 0
        self.ex = MultiThreadedExecutor(num_threads=4, context=self.ctx)
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def _on_js(self, a, m):
        if len(m.position) < 7:
            return
        self.arms[a] = {"q": list(m.position[:6]), "grip": float(m.position[6])}
        if len(self.arms) < len(ARMS):
            return
        st = {"t": _stamp(m.header), "arms": {k: dict(v) for k, v in self.arms.items()}}
        for cb in list(self.listeners):
            try:
                cb(st)
            except Exception as e:  # a bad listener must not stop the state stream
                print(f"[sim backend] listener error: {e}", flush=True)
        with self.cv:
            self.state, self.n = st, self.n + 1
            self.cv.notify_all()

    def wait(self, pred=lambda st: True, timeout=10.0):
        """Block until a NEW state satisfies pred; returns it (TimeoutError otherwise)."""
        end = time.time() + timeout
        with self.cv:
            seen = self.n
            while True:
                if self.n > seen:
                    seen = self.n
                    if pred(self.state):
                        return self.state
                left = end - time.time()
                if left <= 0:
                    raise TimeoutError("no /left|right/joint_states from the sim" if self.state is None else "timeout")
                self.cv.wait(left)

    def wait_sim(self, dt, timeout=None):
        t0 = self.wait()["t"]
        return self.wait(lambda st: st["t"] >= t0 + dt, timeout or max(10.0, 20 * dt))

    def result(self, fut, timeout, what):
        end = time.time() + timeout
        while not fut.done():
            if time.time() > end:
                raise TimeoutError(f"{what}: no response within {timeout:.0f} s")
            time.sleep(0.002)
        return fut.result()

    def call(self, srv_type, name, req, timeout=5.0):
        cli = self.node.create_client(srv_type, name, callback_group=self.cbg)
        try:
            if not cli.wait_for_service(timeout_sec=timeout):
                raise TimeoutError(f"service {name} not available")
            return self.result(cli.call_async(req), timeout, name)
        finally:
            self.node.destroy_client(cli)

    def world(self):
        """The sim world's name, from its bridged control service /world/<name>/control."""
        for n, _ in self.node.get_service_names_and_types():
            if n.startswith("/world/") and n.endswith("/control"):
                return n.split("/")[2]
        return None

    def unpause(self):
        from ros_gz_interfaces.srv import ControlWorld
        w = None
        end = time.time() + 30
        while w is None and time.time() < end:
            w = self.world()
            time.sleep(0.2)
        if w is None:
            raise TimeoutError("no /world/<name>/control service (is ros_gz_bridge up?)")
        req = ControlWorld.Request()
        req.world_control.pause = False
        return bool(self.call(ControlWorld, f"/world/{w}/control", req).success)

    def set_grip_speed(self, arm, v):
        if self.grip_speed.get(arm) == v:
            return
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        req = SetParameters.Request(parameters=[Parameter(name=f"{arm}_gripper_speed", value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))])
        if not self.call(SetParameters, "/sim_rig/set_parameters", req).results[0].successful:
            raise RuntimeError(f"sim_rig refused {arm}_gripper_speed={v}")
        self.grip_speed[arm] = v

    def status(self, text):
        from std_msgs.msg import String
        self.pub_status.publish(String(data=text))


class _Link:
    def __init__(self):
        self.client = None
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            if self.client is None:
                self.client = RigClient()
            return self.client


class SimCamera(CameraSource):
    """Every rig camera, raw RGB + depth (32FC1 m) + camera_info over ROS 2 (the bridge renders a camera only while
    someone subscribes), the first sim stamp common to all streams; camera poses = URDF FK at the arms' joint states
    (like real_rig/convert.py). Writes the perception capture format (simulation/capture_format.py, never gt/)."""

    def __init__(self, link, timeout=180):
        self.link, self.timeout = link, timeout
        self.rig = None

    def capture(self, out_dir):
        from sensor_msgs.msg import CameraInfo, Image
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from planning import piperx_kin as pk
        from simulation.capture_format import CAMS, optical_p7, write_cam
        c = self.link()
        self.rig = self.rig or pk.Rig()
        lock, buf, info = threading.Lock(), {}, {}
        keys = [(cam, k) for cam in CAMS for k in ("color", "depth")]

        def on_img(key, m):
            with lock:
                d = buf.setdefault(key, {})
                d[round(_stamp(m.header), 4)] = m
                if len(d) > 30:
                    del d[min(d)]
        # RELIABLE: a best-effort 1-3 MB image is lost whenever one of its UDP fragments is (whole captures failed)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        subs = [c.node.create_subscription(Image, f"/cam_hal/{cam}/{k}/image_raw", lambda m, key=(cam, k): on_img(key, m),
                                           qos, callback_group=c.cbg) for cam, k in keys]
        subs += [c.node.create_subscription(CameraInfo, f"/cam_hal/{cam}/{k}/camera_info",
                                            lambda m, key=(cam, k): info.__setitem__(key, m), qos,
                                            callback_group=c.cbg) for cam, k in keys]
        t0 = time.time()
        try:
            while True:
                with lock:
                    common = (set.intersection(*(set(buf[k]) for k in keys)) if all(k in buf for k in keys) else set())
                if common and len(info) == len(keys):
                    ts = min(common)
                    break
                if time.time() - t0 > self.timeout:
                    raise TimeoutError(f"capture: no common stamp across {keys}: have "
                                       f"{ {f'{a}/{b}': len(buf.get((a, b), {})) for a, b in keys} }, info {len(info)}")
                time.sleep(0.02)
        finally:
            for s in subs:
                c.node.destroy_subscription(s)       # gz renders a camera only while someone listens
        t_wait = time.time() - t0
        st = c.wait(lambda s: s["t"] >= ts - 1e-3, timeout=60)
        q = {}
        for a, v in st["arms"].items():
            q.update(self.rig.arm_q(a, v["q"], v["grip"]))
        T = self.rig.fk(q)
        os.makedirs(out_dir, exist_ok=True)
        for cam in CAMS:
            m, md = buf[(cam, "color")][ts], buf[(cam, "depth")][ts]
            rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // 3, 3)[:, :m.width]
            d = np.frombuffer(md.data, np.float32).reshape(md.height, md.width)
            ci = {k: (info[(cam, k)].width, info[(cam, k)].height, np.asarray(info[(cam, k)].k).reshape(3, 3).tolist())
                  for k in ("color", "depth")}
            write_cam(out_dir, cam, rgb, d, ts, ci, optical_p7(T[f"{cam}_color"]), optical_p7(T[f"{cam}_depth"]))
        import json
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump({"world": c.world(), "sim_time": ts, "cams": list(CAMS), "gt_cams": [],
                       "arms": {a: {"q": v["q"], "grip": v["grip"]} for a, v in st["arms"].items()},
                       "wall_wait_s": round(t_wait, 2)}, fh, indent=1)
        return out_dir


class SimRobot(RobotExecutor):
    """The sim arms through the rig's actions: a MoveIt trajectory = one FollowJointTrajectory goal per arm (sent
    unchanged, both arms' goals together), played in-loop by the controller against sim time; gripper = GripperCommand
    (max_effort = per-finger squeeze, the jaw speed via sim_rig's parameter), state at the joint_states rate.
    unpause: the world starts paused; True = unpause it here (interactive / tests), False = another process does
    (sim_test.py starts the MP4 first) and the first state() waits up to state_timeout for it."""

    def __init__(self, link, unpause=True, state_timeout=600.0):
        self.link, self.unpause, self.state_timeout = link, unpause, state_timeout
        self._started = False

    @property
    def client(self):
        c = self.link()
        if not self._started:
            if not self.unpause:
                c.wait(timeout=self.state_timeout)
            else:
                # re-send the unpause until sim time advances (a request lost while the sim is still loading)
                end = time.time() + self.state_timeout
                while True:
                    try:
                        c.unpause()
                        t0 = c.wait(timeout=2.0)["t"]
                        c.wait(lambda st: st["t"] > t0, timeout=2.0)
                        break
                    except TimeoutError:
                        if time.time() > end:
                            raise
            self._started = True
        return c

    def state(self, timeout=10.0):
        return self.client.wait(timeout=timeout)

    def wait(self, pred=lambda st: True, timeout=10.0):
        return self.client.wait(pred, timeout)

    def sleep(self, dt):
        self.client.wait_sim(dt)

    def add_listener(self, cb):
        self.client.listeners.append(cb)

    def remove_listener(self, cb):
        self.client.listeners.remove(cb)

    def status(self, text):
        print(text, flush=True)
        try:
            self.client.status(text[:8000])
        except Exception:  # noqa: BLE001 - status lines are best effort
            pass

    @property
    def goals_sent(self):
        return self.link().goals_sent

    def gripper(self, arm, width, speed=None, effort=None):
        from control_msgs.action import GripperCommand
        c = self.client
        c.set_grip_speed(arm, float(speed or 0.0))
        g = GripperCommand.Goal()
        g.command.position, g.command.max_effort = float(width), float(effort or 0.0)
        c.goals_sent += 1
        c.grip[arm].send_goal_async(g)          # returns at once; watch state()["arms"][arm]["grip"]

    def send_joints_raw(self, arm, q):
        """Sim only (T3 physics-contact test): a one-point trajectory = the joint target at once, no planning / checks."""
        self._send({arm: ([0.0], np.asarray([q], float), None)}, wait=False)

    def _send(self, arms, wait=True, timeout=60.0):
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        c = self.client
        futs = {}
        for a, (t, q, qd) in arms.items():
            g = FollowJointTrajectory.Goal()
            g.trajectory.joint_names = [f"{a}_joint{i}" for i in range(1, 7)]       # header stamp 0 = start now
            for k, tk in enumerate(t):
                p = JointTrajectoryPoint(positions=[float(x) for x in q[k]],
                                         time_from_start=Duration(sec=int(tk), nanosec=int(round((tk - int(tk)) * 1e9)) % 1000000000))
                if qd is not None:
                    p.velocities = [float(x) for x in qd[k]]
                g.trajectory.points.append(p)
            if not c.traj[a].wait_for_server(timeout_sec=10.0):
                raise RuntimeError(f"/{a}/arm_controller/follow_joint_trajectory not available")
            c.goals_sent += 1
            futs[a] = c.traj[a].send_goal_async(g)
        handles = {a: c.result(f, 10.0, f"{a} FollowJointTrajectory goal") for a, f in futs.items()}
        for a, h in handles.items():
            if not h.accepted:
                raise RuntimeError(f"{a}: FollowJointTrajectory goal rejected")
        if not wait:
            return None
        res = {a: c.result(h.get_result_async(), timeout, f"{a} FollowJointTrajectory result") for a, h in handles.items()}
        for a, r in res.items():
            if r.status != 4:
                raise RuntimeError(f"{a}: FollowJointTrajectory status {r.status} '{r.result.error_string}'")
        return res

    def execute(self, names, t, q, qd=None, settle_tol=0.005, settle_timeout=3.0, record=False):
        ts, qs = np.asarray(t, float), np.asarray(q, float)
        qds = None if qd is None else np.asarray(qd, float)
        arms = {}
        for a in ARMS:
            idx = [names.index(f"{a}_joint{i}") for i in range(1, 7) if f"{a}_joint{i}" in names]
            if len(idx) == 6:
                arms[a] = (ts, qs[:, idx], None if qds is None else qds[:, idx])
        c = self.client
        hist = []
        cb = lambda st: hist.append({"t": st["t"], **{a: st["arms"][a]["q"] for a in ARMS}})  # noqa: E731
        c.listeners.append(cb)
        t_wall = time.time()
        dur = float(ts[-1]) if len(ts) else 0.0
        try:
            t_send = c.wait()["t"]
            self._send(arms, timeout=60 + 20 * dur)
            q_end = {a: v[1][-1] for a, v in arms.items()}
            err = lambda s: max(float(np.max(np.abs(np.array(s["arms"][a]["q"]) - q_end[a]))) for a in q_end)  # noqa: E731
            t_done = c.wait()["t"]   # settle: until within settle_tol or settle_timeout sim seconds
            st = c.wait(lambda s: err(s) < settle_tol or s["t"] > t_done + settle_timeout, timeout=60 + 20 * settle_timeout)
        finally:
            c.listeners.remove(cb)
        # tracking error vs the plan during the move (> 0: the arms are torque-driven, not set kinematically)
        track = [float(np.max(np.abs(np.array(h[a]) - np.array([np.interp(h["t"] - t_send, ts, v[1][:, k]) for k in range(6)]))))
                 for h in hist if h["t"] <= t_send + dur for a, v in arms.items()]
        return {"final_q": {a: st["arms"][a]["q"] for a in q_end}, "final_joint_err": err(st),
                "exec_wall_s": round(time.time() - t_wall, 2), "traj_duration_s": round(dur, 3),
                "history": hist if record else [], "q_end": {a: v.tolist() for a, v in q_end.items()},
                "max_track_err": max(track, default=0.0)}


def make(unpause=True, state_timeout=600.0):
    link = _Link()
    return SimCamera(link), SimRobot(link, unpause, state_timeout)
