"""MoveIt 2 core of the planning node (moveit_py; runs in the MoveIt image): planning scene (robot state, objects,
attached objects, allowed contacts), collision-aware IK, OMPL / Pilz plans. Task-agnostic: it knows the robot and
MoveIt, not objects or tasks. No ROS interface and no execution here (planning/server/node.py, rig.py).

Everything is MoveIt: pose goals are goal constraints (2 mm / 0.01 rad; MoveIt's goal sampler solves collision-aware
IK with the kinematics plugin, config/kinematics.yaml), OMPL RRTConnect plans free moves, Pilz LIN straight TCP lines,
planning-scene collision checking includes the other arm, scene objects and attached objects (touch_links / ACM for
allowed contact); time parameterisation (TOTG; Pilz times its own) uses the profile's scaling per motion kind
(config/profiles.yaml). Plans start from the planning scene's current state, which the node sets from the measured
joint states before every operation (sync); MoveIt's own joint-state monitor is not used.
"""
import contextlib
import time

import numpy as np

from planning.poses import back, flip, matrix, pose7
from planning.server.config import ARM_JOINTS, ARMS, HOME, PROFILES, moveit_config, named_states, profile_name

# rig links welded to the world (robot links in the URDF, scenery in practice): objects resting on the lightbox floor
# would otherwise "collide" with them and invalidate every state
STATIC_LINKS = ("lightbox", "bench", "left_stand", "right_stand", "cam_335lg_link")
PLAN_TIME = 5.0
POS_TOL, ROT_TOL = 0.002, 0.01      # pose goal constraint: sphere radius [m], orientation [rad]
IK_TIMEOUT = 0.15                   # per IK call of choose(); pick_ik's random restarts miss branches: several seeds


def hand_links(arm):
    return [f"{arm}_{link}" for link in ("gripper_link1", "gripper_link2", "gripper_base", "tcp")]


def traj_points(traj):
    """MoveIt trajectory -> (joint names, t (N,), q (N, J), qd (N, J))."""
    msg = traj.get_robot_trajectory_msg().joint_trajectory
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points])
    q = np.array([list(p.positions) for p in msg.points])
    qd = np.array([list(p.velocities) if len(p.velocities) else [0.0] * len(msg.joint_names) for p in msg.points])
    return list(msg.joint_names), t, q, qd


def arm_end(names, q, arm):
    return np.array([q[-1, names.index(f"{arm}_{j}")] for j in ARM_JOINTS])


def pose_msg(pose):
    from geometry_msgs.msg import Pose
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, pose[:3])
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = map(float, pose[3:7])
    return p


class Target:
    """One arm's goal: named state, 6 joints or a TCP pose (+ its 180-deg twin with allow_flip)."""

    def __init__(self, arm, named="", joints=(), pose=None, allow_flip=False, jaw_width=0.0):
        if arm not in ARMS:
            raise ValueError(f"arm must be left | right, got {arm!r}")
        if joints is not None and len(joints) not in (0, 6):
            raise ValueError(f"{arm}: joints need 6 values, got {len(joints)}")
        self.arm, self.named = arm, named
        self.joints = [] if joints is None else [float(v) for v in joints]
        self.pose = None if pose is None else pose7(pose)
        self.allow_flip, self.jaw_width = bool(allow_flip), float(jaw_width)

    @property
    def is_pose(self):
        return not self.named and not self.joints


class Motion:
    def __init__(self, profile=None, node_name="planning_moveit"):
        from moveit.planning import MoveItPy
        self.profile = profile_name(profile)
        self.scaling = PROFILES[self.profile]["scaling"]
        self.moveit = MoveItPy(node_name=node_name, config_dict=moveit_config(profile=self.profile))
        self.model = self.moveit.get_robot_model()
        self.psm = self.moveit.get_planning_scene_monitor()
        # moveit_cpp (2.12) ignores planning_scene_monitor_options.joint_state_topic and subscribes to /joint_states,
        # which the rig and the sim publish: its updates would overwrite set_state() (assumed / pre-pose joints)
        # between the calls of one choose() check. The scene state is ours (sync / set_state) only.
        self.psm.stop_state_monitor()
        self.named = named_states()
        self.poses = {}          # world object id -> 4x4 pose
        self.attached = {}       # object id -> (arm, 4x4 object pose in the TCP frame)

    # ---------------------------------------------------------------- robot state
    @staticmethod
    def _fill(rs, st=None, q=None, jaws=None):
        """st: measured state {arm: {"q": q6, "grip": opening}}; q: {arm: q6} overrides; jaws: {arm: opening}."""
        for a in ARMS:
            qa = (q or {}).get(a)
            if qa is None and st is not None:
                qa = st[a]["q"]
            if qa is not None:
                rs.set_joint_group_positions(f"{a}_arm", np.asarray(qa, float))
            w = (jaws or {}).get(a)
            if w is None and st is not None:
                w = st[a]["grip"]
            if w is not None:
                rs.set_joint_group_positions(f"{a}_gripper", np.array([float(np.clip(w, 0.0, 0.1))]))
        rs.update()

    def sync(self, st):
        """Planning scene current state (start of every plan, state of IK / collision checks; attached objects stay on
        it) = the measured robot state st."""
        with self.psm.read_write() as sc:
            self._fill(sc.current_state, st)

    def set_state(self, q=None, jaws=None):
        """Override arm joints {arm: q6} / jaw openings {arm: m} in the scene's current state."""
        with self.psm.read_write() as sc:
            self._fill(sc.current_state, None, q, jaws)

    def scene_q(self, arm):
        with self.psm.read_only() as sc:
            return np.array(sc.current_state.get_joint_group_positions(f"{arm}_arm"))

    def tcp(self, arm, q=None):
        """4x4 TCP pose of arm at joints q (default: the scene's current state)."""
        with self.psm.read_write() as sc:
            cs = sc.current_state
            q0 = np.array(cs.get_joint_group_positions(f"{arm}_arm"))
            if q is not None:
                cs.set_joint_group_positions(f"{arm}_arm", np.asarray(q, float))
                cs.update()
            p = cs.get_pose(f"{arm}_tcp")
            if q is not None:
                cs.set_joint_group_positions(f"{arm}_arm", q0)
                cs.update()
        return matrix((p.position.x, p.position.y, p.position.z,
                       p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z))

    def named_q(self, arm, name):
        st = self.named.get(f"{arm}_arm", {}).get(name)
        if st is None:
            raise ValueError(f"no SRDF state {name!r} for {arm}_arm (have {sorted(self.named.get(f'{arm}_arm', {}))})")
        return [st[f"{arm}_{j}"] for j in ARM_JOINTS]

    # ---------------------------------------------------------------- IK
    def ik(self, arm, pose, seeds=(None,), timeout=IK_TIMEOUT):
        """MoveIt IK (kinematics plugin) on the scene's current state from each seed in turn (None = the current joints)
        + a planning-scene collision check (padded; attached objects and ACM included) -> q6 or None. The scene's current
        state is left as it was."""
        with self.psm.read_write() as sc:
            cs = sc.current_state
            q0 = np.array(cs.get_joint_group_positions(f"{arm}_arm"))
            try:
                for seed in seeds:
                    cs.set_joint_group_positions(f"{arm}_arm", q0 if seed is None else np.asarray(seed, float))
                    cs.update()
                    if cs.set_from_ik(f"{arm}_arm", pose_msg(pose7(pose)), f"{arm}_tcp", float(timeout)):
                        cs.update()
                        if not sc.is_state_colliding("", False):
                            return np.array(cs.get_joint_group_positions(f"{arm}_arm"))
                return None
            finally:
                cs.set_joint_group_positions(f"{arm}_arm", q0)
                cs.update()

    # ---------------------------------------------------------------- scene objects
    def _apply(self, co):
        with self.psm.read_write() as sc:
            sc.apply_collision_object(co)
            acm = sc.allowed_collision_matrix
            for link in STATIC_LINKS:
                acm.set_entry(co.id, link, True)
            sc.current_state.update()

    def _co(self, oid, pose):
        from moveit_msgs.msg import CollisionObject
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", oid, CollisionObject.ADD
        co.pose = pose_msg(pose7(pose))
        return co

    def add_box(self, oid, pose, size):
        from shape_msgs.msg import SolidPrimitive
        self.remove(oid)
        co = self._co(oid, pose)
        co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size]))
        co.primitive_poses.append(pose_msg((0, 0, 0, 1, 0, 0, 0)))
        self._apply(co)
        self.poses[oid] = matrix(pose)

    def add_meshes(self, oid, pose, meshes):
        """A world object made of triangle meshes [(V (N, 3), F (M, 3))] in its own frame, placed at pose."""
        from geometry_msgs.msg import Point
        from shape_msgs.msg import Mesh, MeshTriangle
        self.remove(oid)
        co = self._co(oid, pose)
        for V, F in meshes:
            m = Mesh()
            m.vertices = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in V]
            m.triangles = [MeshTriangle(vertex_indices=[int(i) for i in f]) for f in F]
            co.meshes.append(m)
            co.mesh_poses.append(pose_msg((0, 0, 0, 1, 0, 0, 0)))
        self._apply(co)
        self.poses[oid] = matrix(pose)

    def remove(self, oid):
        """Drop an object from the scene (detached first if held)."""
        from moveit_msgs.msg import CollisionObject
        if oid in self.attached:
            self.detach(oid)
        if oid not in self.poses:
            return False
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", oid, CollisionObject.REMOVE
        with self.psm.read_write() as sc:
            sc.apply_collision_object(co)
        del self.poses[oid]
        return True

    def clear(self):
        for oid in list(self.attached) + list(self.poses):
            self.remove(oid)

    def object_pose(self, oid):
        """4x4 world pose of a scene object (a held one moves with its TCP), or None."""
        if oid in self.attached:
            arm, T_rel = self.attached[oid]
            return self.tcp(arm) @ T_rel
        return self.poses.get(oid)

    def allow(self, oid, links, allowed=True):
        with self.psm.read_write() as sc:
            acm = sc.allowed_collision_matrix
            for link in links:
                acm.set_entry(oid, link, bool(allowed))

    def attach(self, oid, arm, touch_links=()):
        """Fix the world object oid to <arm>_tcp where it is now (scene current state = robot state: sync first); the
        hand and touch_links may touch it."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        if oid in self.attached:
            raise ValueError(f"{oid} is already held by the {self.attached[oid][0]} arm")
        if oid not in self.poses:
            raise ValueError(f"no object {oid!r} in the scene")
        aco = AttachedCollisionObject()
        aco.link_name = f"{arm}_tcp"
        aco.touch_links = hand_links(arm) + [str(t) for t in touch_links]
        aco.object.id, aco.object.operation = oid, CollisionObject.ADD
        aco.object.header.frame_id = "world"
        with self.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)
        self.attached[oid] = (arm, np.linalg.inv(self.tcp(arm)) @ self.poses.pop(oid))

    def detach(self, oid):
        """The held object back into the world where it is now."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        arm, T_rel = self.attached[oid]
        T = self.tcp(arm) @ T_rel
        aco = AttachedCollisionObject()
        aco.link_name = f"{arm}_tcp"
        aco.object.id, aco.object.operation = oid, CollisionObject.REMOVE
        with self.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)
        del self.attached[oid]
        self.poses[oid] = T
        return arm

    def held_by(self, arm):
        return [o for o, (a, _) in self.attached.items() if a == arm]

    @contextlib.contextmanager
    def touching(self, arms, objects):
        """Allowed contacts for one operation: the hands of `arms` and the objects they hold may touch `objects`."""
        objects = [o for o in objects if o]
        links = [lk for a in arms for lk in hand_links(a) + self.held_by(a)]
        for o in objects:
            self.allow(o, [lk for lk in links if lk != o])
        try:
            yield
        finally:
            for o in objects:
                self.allow(o, [lk for lk in links if lk != o], False)

    # ---------------------------------------------------------------- collision checks
    def path_collisions(self, history, max_states=80):
        """Executed joint states [{arm: q6}] colliding in the current scene (unpadded geometry, attached objects and
        allowed contacts as they are now). -> (checked, colliding)."""
        from moveit.core.collision_detection import CollisionRequest, CollisionResult
        hist = history[:: max(1, len(history) // max_states)] if history else []
        bad = 0
        with self.psm.read_write() as sc:
            cs = sc.current_state
            q0 = {a: np.array(cs.get_joint_group_positions(f"{a}_arm")) for a in ARMS}
            try:
                for h in hist:
                    self._fill(cs, None, {a: h[a] for a in ARMS if a in h})
                    req, res = CollisionRequest(), CollisionResult()
                    sc.check_collision_unpadded(req, res, cs)
                    bad += bool(res.collision)
            finally:
                self._fill(cs, None, q0)
        return len(hist), bad

    # ---------------------------------------------------------------- planning
    def _params(self, pipeline, kind, planning_time):
        from moveit.planning import PlanRequestParameters
        if kind not in self.scaling:
            raise ValueError(f"speed must be one of {sorted(self.scaling)}, got {kind!r}")
        p = PlanRequestParameters(self.moveit, pipeline)
        p.max_velocity_scaling_factor, p.max_acceleration_scaling_factor = map(float, self.scaling[kind])
        p.planning_time = float(planning_time)
        return p

    def _pose_constraints(self, arm, pose):
        from moveit_msgs.msg import Constraints, OrientationConstraint, PositionConstraint
        from shape_msgs.msg import SolidPrimitive
        c = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id, pc.link_name, pc.weight = "world", f"{arm}_tcp", 1.0
        pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[POS_TOL]))
        pc.constraint_region.primitive_poses.append(pose_msg(tuple(pose[:3]) + (1, 0, 0, 0)))
        oc = OrientationConstraint()
        oc.header.frame_id, oc.link_name, oc.weight = "world", f"{arm}_tcp", 1.0
        oc.orientation = pose_msg(pose).orientation
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = ROT_TOL
        c.position_constraints.append(pc)
        c.orientation_constraints.append(oc)
        return c

    def _joint_constraints(self, arm, q):
        from moveit_msgs.msg import Constraints, JointConstraint
        c = Constraints()
        for j, v in zip(ARM_JOINTS, q):
            c.joint_constraints.append(JointConstraint(joint_name=f"{arm}_{j}", position=float(v), tolerance_above=1e-3,
                                                       tolerance_below=1e-3, weight=1.0))
        return c

    def target_q(self, t):
        return self.named_q(t.arm, t.named) if t.named else t.joints

    def plan(self, targets, linear=False, speed="", planning_time=PLAN_TIME):
        """Plan from the scene's current state: one target (its arm's group) or one per arm (both_arms, one synchronized
        trajectory). linear: Pilz LIN to a single pose target. -> (trajectory | None, info dict)."""
        t0 = time.time()
        arms = [t.arm for t in targets]
        if not targets or len(set(arms)) != len(arms):
            raise ValueError("targets: one per arm (1 or 2)")
        kind = speed or ("approach" if linear else "transit")
        group = f"{arms[0]}_arm" if len(targets) == 1 else "both_arms"
        pc = self.moveit.get_planning_component(group)
        pc.set_start_state_to_current_state()
        if linear:
            if len(targets) != 1 or not targets[0].is_pose:
                raise ValueError("linear: exactly one pose target")
            from geometry_msgs.msg import PoseStamped
            ps = PoseStamped()
            ps.header.frame_id, ps.pose = "world", pose_msg(targets[0].pose)
            pc.set_goal_state(pose_stamped_msg=ps, pose_link=f"{arms[0]}_tcp")
            pipeline = "pilz_lin"
        elif not any(t.is_pose for t in targets):
            from moveit.core.robot_state import RobotState
            with self.psm.read_only() as sc:
                gs = RobotState(self.model)
                gs.set_to_default_values()
                for a in ARMS:
                    gs.set_joint_group_positions(f"{a}_arm", np.array(sc.current_state.get_joint_group_positions(f"{a}_arm")))
                    gs.set_joint_group_positions(f"{a}_gripper", np.array(sc.current_state.get_joint_group_positions(f"{a}_gripper")))
            for t in targets:
                gs.set_joint_group_positions(f"{t.arm}_arm", np.asarray(self.target_q(t), float))
            gs.update()
            pc.set_goal_state(robot_state=gs)
            pipeline = "ompl_rrtc"
        else:
            from moveit_msgs.msg import Constraints
            alts = [[]]
            for t in targets:
                if t.is_pose:
                    opts = [self._pose_constraints(t.arm, t.pose)] + ([self._pose_constraints(t.arm, flip(t.pose))]
                                                                     if t.allow_flip else [])
                else:
                    opts = [self._joint_constraints(t.arm, self.target_q(t))]
                alts = [a + [o] for a in alts for o in opts]
            goals = []
            for combo in alts:
                c = Constraints()
                for part in combo:
                    c.position_constraints += part.position_constraints
                    c.orientation_constraints += part.orientation_constraints
                    c.joint_constraints += part.joint_constraints
                goals.append(c)
            pc.set_goal_state(motion_plan_constraints=goals)
            pipeline = "ompl_rrtc"
        res = pc.plan(single_plan_parameters=self._params(pipeline, kind, planning_time))
        traj = res.trajectory if res else None
        info = {"ok": traj is not None, "plan_s": round(time.time() - t0, 3), "planner": pipeline,
                "error": None if traj is not None else
                ("Pilz LIN failed (unreachable line or collision)" if linear else "MoveIt found no plan")}
        if traj is not None:
            info["duration_s"] = round(traj.duration, 3)
        return traj, info

    # ---------------------------------------------------------------- grasp choice
    def choose(self, arm, oid, poses, widths=(), pre_distance=0.06, pre_width=0.0, check_approach=False, timeout=30.0,
               assume=None):
        """First candidate TCP pose (in order) with collision-free IK at the pose (jaws at widths[i], the hand may touch
        oid) and at the pre-pose pre_distance back along the approach (jaws at pre_width, default widths[i] + 1 cm;
        pre_distance < 0: no pre-pose, IK at the pose only); with check_approach also an OMPL plan to the pre-pose and a
        Pilz LIN pre-pose -> pose. Scene current state = the robot (sync first), with assume {arm: q6} (the other
        arm, say, where it will be); restored after.
        -> dict (ok, index, grasp, pre_grasp, q_grasp, q_pre, width, tried, why)."""
        t_end = time.time() + timeout
        q_now = {a: self.scene_q(a) for a in ARMS}
        q_start = dict(q_now, **(assume or {}))
        if assume:
            self.set_state(q=assume)
        with self.psm.read_only() as sc:
            w_now = float(sc.current_state.get_joint_group_positions(f"{arm}_gripper")[0])
        why, tried = [], 0
        try:
            for i, pose in enumerate(poses):
                if time.time() > t_end:
                    why.append("timeout")
                    break
                tried += 1
                w = float(widths[i]) if len(widths) else w_now
                wp = pre_width if pre_width > 0 else min(w + 0.01, 0.1)
                pre = back(pose7(pose), max(pre_distance, 0.0))
                with self.touching([arm], [oid]):
                    self.set_state(jaws={arm: w})
                    q_g = self.ik(arm, pose, seeds=(None, HOME))
                    if q_g is None:
                        why.append(f"#{i}: no IK")
                        continue
                    self.set_state(jaws={arm: wp})
                    q_p = q_g if pre_distance < 0 else self.ik(arm, pre, seeds=(q_g, q_g))
                if q_p is None:
                    why.append(f"#{i}: no pre-pose IK")
                    continue
                if check_approach and pre_distance >= 0:
                    self.set_state(q=q_start, jaws={arm: wp})
                    to_pre, _ = self.plan([Target(arm, joints=q_p)], planning_time=2.0)
                    if to_pre is None:
                        why.append(f"#{i}: no plan to the pre-pose")
                        continue
                    self.set_state(q={arm: q_p})
                    with self.touching([arm], [oid]):
                        app, _ = self.plan([Target(arm, pose=pose)], linear=True)
                    self.set_state(q=q_start)
                    if app is None:
                        why.append(f"#{i}: no straight approach")
                        continue
                    names, _, q, _ = traj_points(app)
                    q_g = arm_end(names, q, arm)
                return dict(ok=True, index=i, grasp=pose7(pose), pre_grasp=pre, q_grasp=q_g, q_pre=q_p, width=w,
                            tried=tried, why=why)
            return dict(ok=False, index=-1, tried=tried, why=why)
        finally:
            self.set_state(q=q_now, jaws={arm: w_now})
