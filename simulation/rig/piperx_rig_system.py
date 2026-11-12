"""gz-sim Python system: joint-position servo for the two PiperX arms of the
bimanual rig (worlds from gen_piperx_rig.py), run in-loop every 1 ms physics step.

Command interface (gz transport; ROS 2 reaches it through ros_gz_bridge, simulation/ros/bridge.yaml;
simulation/ros/sim_rig.py turns the rig's FollowJointTrajectory / GripperCommand actions into it):
  /piperx/joint_trajectory   gz.msgs.JointTrajectory, played in-loop against sim time (1 kHz, linear
      interpolation; t relative to the first physics step after it arrives). joint_names select what it drives:
      - <arm>_joint1..6 (all six of an arm): replaces that arm's trajectory; one point = a joint target at once
        (the servo setpoint moves toward a target at <= PIPERX_MAX_JOINT_VEL rad/s, default 2.5).
        header frame_id = the trajectory id; /piperx/<arm>/trajectory_done (gz.msgs.Int32, 50 Hz) = the id of the
        arm's last finished trajectory.
      - <arm>_gripper: the LAST point: positions [opening m, 0 (closed) .. 0.1] (the rig's <arm>_gripper joint:
        total jaw opening; each finger moves half), velocities [jaw speed m/s] (0 or none = at once; a slow close
        keeps a small curved wall (the cup) from being hit hard), effort [N] (caps each finger's squeeze until the
        next command; 0 or none = FINGER_FMAX).
      Targets are clipped to the URDF limits. (Streaming joint targets at 50 Hz from another process lagged by up
      to seconds: the Python system holds the GIL nearly every physics step, so gz-transport callbacks queue up.
      One message per move avoids it.)
  <arm> = left | right.
State:
  /piperx/joint_states   gz.msgs.Model (JointStatePublisher, 50 Hz) -> ROS /sim/joint_states -> sim_rig.py
  /piperx/state   gz.msgs.StringMsg, JSON at 50 Hz (sim time), gz-side only (scorers, rig_test, capture_frames
      --gt; never bridged): joint positions, setpoints, gripper openings, tcp and arm base world poses, and the
      world pose of every camera sensor ([x, y, z, qw, qx, qy, qz]); straight from the ECM.

Control (see README "Notes on the MuJoCo plugin"): arm torque = Kp (q_sp - q)
+ damping feed-forward + gravity compensation (rig URDF inertials); the D term is
the SDF joint damping. No velocity commands. Fingers: force PD per finger capped at
10 N (the URDF's effort), plus a common-mode PD that keeps the pair centred.
Start: each arm at the pose the real arm reads at rest after driving to arms_ll's home
(pk.START, real_rig/description/measured.yaml), gripper closed.
"""
import json
import os
import sys
import threading

import numpy as np
from gz.msgs.int32_pb2 import Int32
from gz.msgs.joint_trajectory_pb2 import JointTrajectory
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.sim import Joint, Link, Model, Sensor, World
from gz.transport import Node

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from planning import piperx_kin as pk  # noqa: E402

MODEL = "piperx_rig"
KP = np.array([80.0, 120.0, 80.0, 20.0, 15.0, 5.0])         # N m / rad
DAMPING = np.array([6.0, 8.0, 4.0, 0.4, 0.3, 0.1])           # = SDF damping (feed-forward)
TAU_MAX = np.array([30.0, 30.0, 30.0, 10.0, 10.0, 10.0])
FINGER_KP, FINGER_KD, FINGER_FMAX = 1000.0, 5.0, 10.0
CENTER_KP, CENTER_KD = 2000.0, 10.0
MAX_VEL = float(os.environ.get("PIPERX_MAX_JOINT_VEL", 2.5))
GRAVITY_EVERY = 5          # [steps] gravity torques change slowly; Python FK is ~0.4 ms
STATE_EVERY = 20           # [steps] /piperx/state at 50 Hz sim time
HOME_GRIP = 0.0


def pose7(p):
    return [p.pos().x(), p.pos().y(), p.pos().z(),
            p.rot().w(), p.rot().x(), p.rot().y(), p.rot().z()]


class Arm:
    def __init__(self, name, model, rig, ecm):
        self.name = name
        self.joints = [Joint(model.joint_by_name(ecm, f"{name}_{j}")) for j in pk.ARM_JOINTS]
        self.fingers = [Joint(model.joint_by_name(ecm, f"{name}_{j}")) for j in pk.FINGERS]
        self.lo = np.array([rig.joints[f"{name}_{j}"]["lower"] for j in pk.ARM_JOINTS])
        self.hi = np.array([rig.joints[f"{name}_{j}"]["upper"] for j in pk.ARM_JOINTS])
        self.grav = pk.ArmGravity(rig, name)
        self.target = np.clip(np.array(pk.START[name]), self.lo, self.hi)
        self.sp = self.target.copy()
        self.grip_target = HOME_GRIP
        self.grip_goal, self.grip_speed = HOME_GRIP, 0.0      # <arm>_gripper command: grip_target slews to grip_goal
        self.grip_fmax = FINGER_FMAX
        self.grip_meas = HOME_GRIP                            # measured opening (last step)
        self.tau_g = np.zeros(8)
        for j, q0 in zip(self.joints + self.fingers, list(self.sp) + [HOME_GRIP / 2, -HOME_GRIP / 2]):
            j.enable_position_check(ecm)
            j.enable_velocity_check(ecm)
            j.reset_position(ecm, [float(q0)])
        self.link6 = Link(model.link_by_name(ecm, f"{name}_link6"))
        self.base = Link(model.link_by_name(ecm, f"{name}_base_link"))
        T = rig.fk_static
        Tb = np.linalg.inv(T(f"{name}_link6")) @ T(f"{name}_tcp")
        self.tcp_offset = Tb[:3, 3]


class PiperXRig:
    def configure(self, entity, sdf, ecm, event_mgr):
        world = World(entity)
        model = Model(world.model_by_name(ecm, MODEL))
        self.rig = pk.Rig()
        self.arms = {a: Arm(a, model, self.rig, ecm) for a in pk.ARMS}
        # every camera sensor in the world (wrist ones on link6, scene camera model)
        self.sensors = []
        for a in self.arms.values():
            self.sensors += [(Sensor(s), a.link6) for s in a.link6.sensors(ecm)]
        cam = world.model_by_name(ecm, "cam_335lg")
        if cam:
            link = Link(Model(cam).canonical_link(ecm))
            self.sensors += [(Sensor(s), link) for s in link.sensors(ecm)]
        self.lock = threading.Lock()
        self.node = Node()
        self.node.subscribe(JointTrajectory, "/piperx/joint_trajectory", self.on_traj)
        self.pub = self.node.advertise("/piperx/state", StringMsg)
        self.pub_done = {a: self.node.advertise(f"/piperx/{a}/trajectory_done", Int32) for a in pk.ARMS}
        self.pub_grip = {a: self.node.advertise(f"/piperx/{a}/gripper_applied", Int32) for a in pk.ARMS}
        self.traj = {}                                   # arm -> {"t", "q", "t0", "id"}
        self.done_id = {a: -1 for a in pk.ARMS}
        self.grip_id = {a: -1 for a in pk.ARMS}          # id of the last gripper command applied
        self.step = 0
        print(f"[piperx_rig] configured: arms {list(self.arms)}, {len(self.sensors)} camera sensors, "
              f"max joint vel {MAX_VEL} rad/s", flush=True)

    def on_traj(self, msg):
        names = list(msg.joint_names)
        pts = list(msg.points)
        tid = next((int(d.value[0]) for d in msg.header.data if d.key == "frame_id" and d.value and d.value[0].lstrip("-").isdigit()), 0)
        try:
            if not pts:
                raise ValueError("no points")
            t = np.array([p.time_from_start.sec + p.time_from_start.nsec * 1e-9 for p in pts])
            if np.any(np.diff(t) < 0):
                raise ValueError("time_from_start decreases")
            arms, grips = {}, {}
            for arm, a in self.arms.items():
                idx = [names.index(f"{arm}_{j}") for j in pk.ARM_JOINTS if f"{arm}_{j}" in names]
                if idx and len(idx) != 6:
                    raise ValueError(f"{arm}: needs all 6 joints, got {len(idx)}")
                if idx:
                    q = np.array([[p.positions[i] for i in idx] for p in pts])
                    arms[arm] = (t, np.clip(q, a.lo, a.hi))
                if f"{arm}_gripper" in names:
                    k, p = names.index(f"{arm}_gripper"), pts[-1]
                    val = lambda xs: float(xs[k]) if len(xs) > k else 0.0  # noqa: E731
                    grips[arm] = (val(p.positions), val(p.velocities), val(p.effort))
            if not arms and not grips:
                raise ValueError(f"no rig joints in {names}")
        except (ValueError, IndexError) as e:
            print(f"[piperx_rig] joint_trajectory rejected: {e}", flush=True)
            return
        with self.lock:
            for arm, (tt, q) in arms.items():
                self.traj[arm] = {"t": tt, "q": q, "t0": None, "id": tid}
            for arm, (w, v, f) in grips.items():
                a = self.arms[arm]
                a.grip_goal, a.grip_speed = float(np.clip(w, 0.0, 0.1)), max(0.0, v)
                a.grip_fmax = float(np.clip(f, 0.0, FINGER_FMAX)) if f > 0 else FINGER_FMAX
                # a slow move starts from the measured opening (after a close stalled on an object the old target is
                # far inside it: slewing from there held the jaws still for seconds)
                a.grip_target = a.grip_goal if a.grip_speed == 0.0 else a.grip_meas
                self.grip_id[arm] = tid

    def pre_update(self, info, ecm):
        if info.paused:
            return
        dt = info.dt.total_seconds()
        with self.lock:
            now = info.sim_time.total_seconds()
            for arm in list(self.traj):
                tr = self.traj[arm]
                if tr["t0"] is None:
                    tr["t0"] = now
                tau, t, q = now - tr["t0"], tr["t"], tr["q"]
                k = int(np.clip(np.searchsorted(t, tau) - 1, 0, max(len(t) - 2, 0)))
                if tau >= t[-1] or len(t) == 1:
                    self.arms[arm].target = q[-1].copy()
                    self.done_id[arm] = tr["id"]
                    del self.traj[arm]
                else:
                    w = (tau - t[k]) / (t[k + 1] - t[k]) if t[k + 1] > t[k] else 1.0
                    self.arms[arm].target = q[k] + max(0.0, w) * (q[k + 1] - q[k])
        for a in self.arms.values():
            with self.lock:
                if a.grip_speed > 0.0:
                    a.grip_target += float(np.clip(a.grip_goal - a.grip_target, -a.grip_speed * dt, a.grip_speed * dt))
                target, grip, fmax = a.target.copy(), a.grip_target, a.grip_fmax
            step = np.clip(target - a.sp, -MAX_VEL * dt, MAX_VEL * dt)
            a.sp = a.sp + step
            qd_sp = step / dt if dt > 0 else 0 * step
            q = np.array([(j.position(ecm) or [0.0])[0] for j in a.joints])
            fq = [(j.position(ecm) or [0.0])[0] for j in a.fingers]
            fv = [(j.velocity(ecm) or [0.0])[0] for j in a.fingers]
            a.grip_meas = fq[0] - fq[1]
            if self.step % GRAVITY_EVERY == 0:
                a.tau_g = a.grav.torques(list(q) + fq)
            tau = np.clip(KP * (a.sp - q) + DAMPING * qd_sp + a.tau_g[:6], -TAU_MAX, TAU_MAX)
            for j, u in zip(a.joints, tau):
                j.set_force(ecm, [float(u)])
            # fingers: joint1 in [0, 0.05], joint2 in [-0.05, 0]; opening = q1 - q2
            off, off_v = (fq[0] + fq[1]) / 2, (fv[0] + fv[1]) / 2
            f_c = -CENTER_KP * off - CENTER_KD * off_v
            for k, (qf, vf, tgt) in enumerate(zip(fq, fv, (grip / 2, -grip / 2))):
                sq = float(np.clip(FINGER_KP * (tgt - qf) - FINGER_KD * vf, -fmax, fmax))
                a.fingers[k].set_force(ecm, [sq + f_c + float(a.tau_g[6 + k])])
        self.step += 1

    def post_update(self, info, ecm):
        if self.step % STATE_EVERY or info.paused:
            return
        for arm, pub in self.pub_done.items():
            pub.publish(Int32(data=self.done_id[arm]))
            self.pub_grip[arm].publish(Int32(data=self.grip_id[arm]))
        st = {"t": info.sim_time.total_seconds(), "arms": {}, "cameras": {}}
        for n, a in self.arms.items():
            p = a.link6.world_pose(ecm)
            tcp = p.pos() + p.rot().rotate_vector(_vec3(a.tcp_offset))
            fq = [(j.position(ecm) or [0.0])[0] for j in a.fingers]
            st["arms"][n] = {
                "q": [(j.position(ecm) or [0.0])[0] for j in a.joints],
                "qd": [(j.velocity(ecm) or [0.0])[0] for j in a.joints],
                "sp": a.sp.tolist(), "target": a.target.tolist(),
                "grip": fq[0] - fq[1], "fingers": fq, "grip_target": a.grip_target,
                "tcp": [tcp.x(), tcp.y(), tcp.z()],
                "link6": pose7(p), "base": pose7(a.base.world_pose(ecm)),
            }
        for s, link in self.sensors:
            w = link.world_pose(ecm) * s.pose(ecm)
            st["cameras"][s.name(ecm)] = pose7(w)
        msg = StringMsg()
        msg.data = json.dumps(st)
        self.pub.publish(msg)


def _vec3(v):
    from gz.math import Vector3d
    return Vector3d(*[float(x) for x in v])


def get_system():
    return PiperXRig()
