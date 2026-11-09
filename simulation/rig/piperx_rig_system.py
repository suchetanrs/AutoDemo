"""gz-sim Python system: joint-position servo for the two PiperX arms of the
bimanual rig (simulation/worlds/piperx_rig.sdf), run in-loop every 1 ms physics step.

Command interface (gz transport; any process on the same GZ_PARTITION):
  /piperx/<arm>/joint_cmd    gz.msgs.Double_V   6 joint targets [rad] (joint1..joint6)
  /piperx/<arm>/gripper_cmd  gz.msgs.Double     gripper opening [m], 0 (closed) .. 0.1
      (the rig's <arm>_gripper joint: total jaw opening; each finger moves half)
  /piperx/<arm>/gripper_move gz.msgs.Double_V   [opening m, speed m/s(, force N)]: the jaw target moves there at that
      speed (0 = at once, like gripper_cmd); a slow close keeps a small curved wall (the cup) from being hit hard;
      force caps each finger's squeeze until the next command (default FINGER_FMAX)
  <arm> = left | right. Targets are clipped to the URDF limits. The servo setpoint
  moves toward the target at <= PIPERX_MAX_JOINT_VEL rad/s (default 2.5), so a far
  target is a smooth move and a densely streamed trajectory is followed as is.
  /piperx/joint_traj         gz.msgs.StringMsg   JSON time-parameterised trajectory for
      one or both arms, played in-loop against sim time (1 kHz, linear interpolation):
      {"id": 7, "arms": {"left": {"t": [0, ..], "q": [[6], ..]}, "right": {..}}}
      (t relative to the start = the first physics step after it arrives). It replaces
      the target of the arms it names; a joint_cmd for an arm cancels it. Progress is in
      /piperx/state "traj": {"id", "done"}. (Streaming joint_cmd at 50 Hz from another
      process lagged by up to seconds: the Python system holds the GIL nearly every
      physics step, so gz-transport callbacks queue up. One message per move avoids it.)
State:
  /world/piperx_rig/model/piperx_rig/joint_state   gz.msgs.Model (JointStatePublisher)
  /piperx/state   gz.msgs.StringMsg, JSON at 50 Hz (sim time): joint positions,
      setpoints, gripper openings, tcp and arm base world poses, and the world pose
      of every camera sensor ([x, y, z, qw, qx, qy, qz]); straight from the ECM.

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
from gz.msgs.double_pb2 import Double
from gz.msgs.double_v_pb2 import Double_V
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
        self.grip_goal, self.grip_speed = HOME_GRIP, 0.0      # gripper_move: grip_target slews to grip_goal
        self.grip_fmax = FINGER_FMAX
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
        for a in pk.ARMS:
            self.node.subscribe(Double_V, f"/piperx/{a}/joint_cmd",
                                lambda m, a=a: self.on_joint_cmd(a, m))
            self.node.subscribe(Double, f"/piperx/{a}/gripper_cmd",
                                lambda m, a=a: self.on_grip_cmd(a, m))
            self.node.subscribe(Double_V, f"/piperx/{a}/gripper_move",
                                lambda m, a=a: self.on_grip_move(a, m))
        self.node.subscribe(StringMsg, "/piperx/joint_traj", self.on_traj)
        self.pub = self.node.advertise("/piperx/state", StringMsg)
        self.traj, self.traj_id, self.traj_done = None, -1, True
        self.step = 0
        print(f"[piperx_rig] configured: arms {list(self.arms)}, {len(self.sensors)} camera sensors, "
              f"max joint vel {MAX_VEL} rad/s", flush=True)

    def on_joint_cmd(self, arm, msg):
        if len(msg.data) != 6:
            print(f"[piperx_rig] {arm}: joint_cmd needs 6 values, got {len(msg.data)}", flush=True)
            return
        a = self.arms[arm]
        with self.lock:
            a.target = np.clip(np.array(msg.data), a.lo, a.hi)
            if self.traj is not None and arm in self.traj["arms"]:
                self.traj, self.traj_done = None, True

    def on_traj(self, msg):
        try:
            d = json.loads(msg.data)
            arms = {}
            for arm, v in d["arms"].items():
                t, q = np.asarray(v["t"], float), np.asarray(v["q"], float)
                if arm not in self.arms or q.shape != (len(t), 6) or len(t) < 1 or np.any(np.diff(t) < 0):
                    raise ValueError(f"bad trajectory for {arm!r}")
                a = self.arms[arm]
                arms[arm] = (t, np.clip(q, a.lo, a.hi))
        except (ValueError, KeyError, TypeError) as e:
            print(f"[piperx_rig] joint_traj rejected: {e}", flush=True)
            return
        with self.lock:
            self.traj = {"arms": arms, "t0": None}
            self.traj_id, self.traj_done = int(d.get("id", 0)), False

    def on_grip_cmd(self, arm, msg):
        with self.lock:
            a = self.arms[arm]
            a.grip_target = a.grip_goal = float(np.clip(msg.data, 0.0, 0.1))
            a.grip_speed, a.grip_fmax = 0.0, FINGER_FMAX

    def on_grip_move(self, arm, msg):
        w, v, f = (list(msg.data) + [0.0])[:3]
        with self.lock:
            a = self.arms[arm]
            a.grip_goal, a.grip_speed = float(np.clip(w, 0.0, 0.1)), max(0.0, float(v))
            a.grip_fmax = float(np.clip(f, 0.0, FINGER_FMAX)) if f > 0 else FINGER_FMAX
            if a.grip_speed == 0.0:
                a.grip_target = a.grip_goal

    def pre_update(self, info, ecm):
        if info.paused:
            return
        dt = info.dt.total_seconds()
        with self.lock:
            tr = self.traj
            if tr is not None:
                now = info.sim_time.total_seconds()
                if tr["t0"] is None:
                    tr["t0"] = now
                tau = now - tr["t0"]
                for arm, (t, q) in tr["arms"].items():
                    k = int(np.clip(np.searchsorted(t, tau) - 1, 0, max(len(t) - 2, 0)))
                    if tau >= t[-1] or len(t) == 1:
                        self.arms[arm].target = q[-1].copy()
                    else:
                        w = (tau - t[k]) / (t[k + 1] - t[k]) if t[k + 1] > t[k] else 1.0
                        self.arms[arm].target = q[k] + max(0.0, w) * (q[k + 1] - q[k])
                if all(tau >= t[-1] for t, _ in tr["arms"].values()):
                    self.traj, self.traj_done = None, True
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
        st = {"t": info.sim_time.total_seconds(), "arms": {}, "cameras": {},
              "traj": {"id": self.traj_id, "done": self.traj_done}}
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
