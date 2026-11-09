"""Python API: collision-aware planning (MoveIt 2) for the bimanual PiperX; motion goes through a RobotExecutor
(execution/interfaces.py: sim or real backend, chosen by the caller), which also supplies the joint state.
Task-agnostic: it knows the robot and MoveIt, not objects or tasks.

Runs in the MoveIt image (piperx-moveit-jazzy).

    from planning.piperx_moveit.api import PiperXMoveIt, top_down
    rig = PiperXMoveIt(robot)                             # MoveItPy; robot = a RobotExecutor; profile $PIPERX_PROFILE
    r = rig.plan_and_execute("left", top_down(0.35, 0.15, 0.20, yaw=0.0))
    r = rig.plan_and_execute("right", joints=[0, 1.0, -0.8, 0, 0.5, 0])
    r = rig.plan_and_execute_both(left=top_down(0.4, 0.2, 0.2), right="home")
    rig.gripper("left", 0.08)                             # jaw opening [m], a direct command, waits
    rig.add_box("bin", (0.6, -0.45, 0.15), (0.45, 0.35, 0.30))   # extra obstacles

Frames: every pose is the TCP (<arm>_tcp: 0.12 m past gripper_base, between the fingertips) in the rig/world frame
(lightbox floor, midway between the arm bases; x into the lightbox, y to the left arm, z up). TCP axes: z = approach
(out of the jaws), x = finger closing direction. Pose = (x, y, z, qw, qx, qy, qz).

Everything is MoveIt: pose goals are goal constraints (MoveIt's goal sampler solves collision-aware IK with the
kinematics plugin, config/kinematics.yaml), OMPL RRTConnect plans transit moves, Pilz LIN straight TCP lines,
planning-scene collision checking includes the other arm, scene objects and attached objects (touch_links / ACM for
allowed contact), and MoveIt's time parameterisation (TOTG; Pilz times its own) uses the profile's scaling per motion
kind (config/profiles.yaml: sim | real, joint-limit margin, velocity cap). Plans start from the planning scene's
current state, which this class sets explicitly (set_state; attached objects stay on it). Trajectories are played
unchanged by the RobotExecutor. Every result dict has "ok", "error", plan/exec times and the final joint error.
"""
import math
import time

import numpy as np

from .config import ARM_JOINTS, ARMS, HOME, PROFILES, moveit_config, profile_name

# rig links welded to the world (robot links in the URDF, scenery in practice)
STATIC_LINKS = ("lightbox", "bench", "left_stand", "right_stand", "cam_335lg_link")
PLAN_TIME = 5.0


def quat_from_matrix(R):
    """(qw, qx, qy, qz) of a 3x3 rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def matrix_from_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose7(T):
    """4x4 -> (x, y, z, qw, qx, qy, qz)."""
    return tuple(float(v) for v in T[:3, 3]) + quat_from_matrix(T[:3, :3])


def top_down(x, y, z, yaw=0.0):
    """TCP pose pointing straight down; fingers close along world (cos yaw, sin yaw, 0)."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])   # columns: x, y, z of the TCP
    return (x, y, z) + quat_from_matrix(R)


def tilted(x, y, z, pitch_deg, heading_deg=0.0, roll_deg=0.0):
    """TCP pose whose approach axis points along heading (from world x, about z), pitched
    pitch_deg below horizontal (90 = straight down), rolled about the approach axis."""
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    zt = np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h), -math.sin(p)])
    up = np.array([0.0, 0.0, 1.0]) if abs(zt[2]) < 0.99 else np.array([math.cos(h), math.sin(h), 0.0])
    xt = np.cross(up, zt)
    xt /= np.linalg.norm(xt)
    yt = np.cross(zt, xt)
    r = math.radians(roll_deg)
    xr, yr = math.cos(r) * xt + math.sin(r) * yt, -math.sin(r) * xt + math.cos(r) * yt
    return (x, y, z) + quat_from_matrix(np.column_stack([xr, yr, zt]))


def flip(pose):
    """The same TCP pose turned 180 deg about its approach (z) axis (the parallel gripper is symmetric)."""
    R = matrix_from_quat(pose[3:7]) @ np.diag([-1.0, -1.0, 1.0])
    return tuple(pose[:3]) + quat_from_matrix(R)


def traj_points(traj):
    """MoveIt trajectory -> (joint names, t (N,), q (N, J), qd (N, J))."""
    msg = traj.get_robot_trajectory_msg().joint_trajectory
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points])
    q = np.array([list(p.positions) for p in msg.points])
    qd = np.array([list(p.velocities) if len(p.velocities) else [0.0] * len(msg.joint_names) for p in msg.points])
    return list(msg.joint_names), t, q, qd


class PiperXMoveIt:
    def __init__(self, robot, node_name="piperx_moveit", profile=None):
        import rclpy
        from moveit.planning import MoveItPy
        if not rclpy.ok():
            rclpy.init()
        self.profile = profile_name(profile)
        self.scaling = PROFILES[self.profile]["scaling"]
        self.moveit = MoveItPy(node_name=node_name, config_dict=moveit_config(profile=self.profile))
        self.model = self.moveit.get_robot_model()
        self.psm = self.moveit.get_planning_scene_monitor()
        self.robot = robot
        self.set_state(self.robot.state(timeout=60))

    # ---------------------------------------------------------------- state
    def state(self):
        return self.robot.state()

    def q(self, arm, st=None):
        return np.array((st or self.state())["arms"][arm]["q"])

    @staticmethod
    def _fill(rs, st, override):
        for a in ARMS:
            q = (override or {}).get(a)
            if q is None and st is not None:
                q = st["arms"][a]["q"]
            if q is not None:
                rs.set_joint_group_positions(f"{a}_arm", np.asarray(q, float))
            if st is not None:
                rs.set_joint_group_positions(f"{a}_gripper", np.array([float(np.clip(st["arms"][a]["grip"], 0.0, 0.1))]))
        rs.update()

    def set_state(self, st=None, override=None):
        """Planning scene current state (the start of every plan, the state IK / collision checks use; attached
        objects stay on it) = robot state st (default: read now), arms in override {arm: q6} replaced."""
        if st is None and override is None:
            st = self.state()
        with self.psm.read_write() as sc:
            self._fill(sc.current_state, st, override)

    def set_jaws(self, arm, width):
        """Jaw opening [m] of <arm> in the planning scene's current state (the fingers' collision geometry for the
        plans that follow; set_state(robot state) overwrites it with the robot's)."""
        with self.psm.read_write() as sc:
            sc.current_state.set_joint_group_positions(f"{arm}_gripper", np.array([float(np.clip(width, 0.0, 0.1))]))
            sc.current_state.update()

    def scene_q(self, arm):
        with self.psm.read_only() as sc:
            return np.array(sc.current_state.get_joint_group_positions(f"{arm}_arm"))

    def robot_state(self, st=None, override=None):
        """A fresh MoveIt RobotState (no attached objects) from a robot state; override: {arm: q6}."""
        from moveit.core.robot_state import RobotState
        rs = RobotState(self.model)
        rs.set_to_default_values()
        self._fill(rs, st or self.state(), override)
        return rs

    def colliding(self, rs, padded=True):
        """Full-robot collision check of a RobotState (self, arm-arm, environment, scene objects). padded: with the
        planning padding (default_robot_padding, config/joint_limits.yaml), as the planner sees it."""
        from moveit.core.collision_detection import CollisionRequest, CollisionResult
        req, res = CollisionRequest(), CollisionResult()
        rs.update()
        with self.psm.read_only() as sc:
            (sc.check_collision if padded else sc.check_collision_unpadded)(req, res, rs)
        return bool(res.collision)

    def valid(self, override=None):
        """Is the scene's current state (with override {arm: q6} applied first, attached objects included)
        collision-free? The override stays in the scene."""
        with self.psm.read_write() as sc:
            if override:
                self._fill(sc.current_state, None, override)
            return not sc.is_state_colliding("", False)

    def fk(self, arm, q):
        rs = self.robot_state(override={arm: q})
        p = rs.get_pose(f"{arm}_tcp")
        return (p.position.x, p.position.y, p.position.z,
                p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)

    # ---------------------------------------------------------------- IK
    @staticmethod
    def _pose_msg(pose):
        from geometry_msgs.msg import Pose
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pose[:3])
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = map(float, pose[3:7])
        return p

    def ik(self, arm, pose, seed=None, timeout=None):
        """MoveIt IK (the kinematics plugin, one call, seeded with seed or the scene's current joints) on the scene's
        current state, then a planning-scene collision check (attached objects and ACM included). -> q6 or None.
        The scene's current state is left as it was."""
        with self.psm.read_write() as sc:
            cs = sc.current_state
            q0 = np.array(cs.get_joint_group_positions(f"{arm}_arm"))
            if seed is not None:
                cs.set_joint_group_positions(f"{arm}_arm", np.asarray(seed, float))
                cs.update()
            ok = cs.set_from_ik(f"{arm}_arm", self._pose_msg(pose), f"{arm}_tcp", 0.0 if timeout is None else timeout)
            cs.update()
            q = np.array(cs.get_joint_group_positions(f"{arm}_arm"))
            ok = ok and not sc.is_state_colliding("", False)
            cs.set_joint_group_positions(f"{arm}_arm", q0)
            cs.update()
        return q if ok else None

    # ---------------------------------------------------------------- scene
    def _add(self, co, allow_static=True):
        with self.psm.read_write() as sc:
            sc.apply_collision_object(co)
            # an object resting on the lightbox floor would otherwise "collide" with the static rig links (robot
            # links here) and invalidate every state
            if allow_static:
                acm = sc.allowed_collision_matrix
                for link in STATIC_LINKS:
                    acm.set_entry(co.id, link, True)
            sc.current_state.update()

    def add_box(self, name, xyz, size, quat=(1, 0, 0, 0)):
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", name, CollisionObject.ADD
        co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size))))
        co.primitive_poses.append(self._pose_msg(tuple(xyz) + tuple(quat)))
        self._add(co)

    def add_meshes(self, name, pose, meshes):
        """A world object made of triangle meshes [(V (N, 3), F (M, 3))] in its own frame, placed at pose."""
        from geometry_msgs.msg import Point
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import Mesh, MeshTriangle
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", name, CollisionObject.ADD
        co.pose = self._pose_msg(pose)
        for V, F in meshes:
            m = Mesh()
            m.vertices = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in V]
            m.triangles = [MeshTriangle(vertex_indices=[int(i) for i in f]) for f in F]
            co.meshes.append(m)
            co.mesh_poses.append(self._pose_msg((0, 0, 0, 1, 0, 0, 0)))
        self._add(co)

    def remove_object(self, name):
        from moveit_msgs.msg import CollisionObject
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", name, CollisionObject.REMOVE
        with self.psm.read_write() as sc:
            sc.apply_collision_object(co)

    def allow(self, name, links, allowed=True):
        """ACM entries object <-> links (e.g. fingers touching what they grasp)."""
        with self.psm.read_write() as sc:
            acm = sc.allowed_collision_matrix
            for link in links:
                acm.set_entry(name, link, allowed)

    @staticmethod
    def hand_links(arm):
        return [f"{arm}_{l}" for l in ("gripper_link1", "gripper_link2", "gripper_base", "tcp")]

    def attach(self, name, arm, touch_links=None, meshes=None):
        """Attach the world object `name` to <arm>_tcp where it is now (touch_links default: the hand). meshes:
        [(V, F, pose in the TCP frame)] instead: the world object is removed and this geometry attached under its name
        (e.g. the object in every pose it may swing to in the jaws)."""
        from geometry_msgs.msg import Point
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        from shape_msgs.msg import Mesh, MeshTriangle
        aco = AttachedCollisionObject()
        aco.link_name = f"{arm}_tcp"
        aco.touch_links = touch_links or self.hand_links(arm)
        aco.object.id, aco.object.operation = name, CollisionObject.ADD
        aco.object.header.frame_id = "world"
        if meshes is not None:
            self.remove_object(name)
            aco.object.header.frame_id = f"{arm}_tcp"
            aco.object.pose = self._pose_msg((0, 0, 0, 1, 0, 0, 0))
            for V, F, pose in meshes:
                m = Mesh()
                m.vertices = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in V]
                m.triangles = [MeshTriangle(vertex_indices=[int(i) for i in f]) for f in F]
                aco.object.meshes.append(m)
                aco.object.mesh_poses.append(self._pose_msg(pose))
        with self.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)

    def detach(self, name, arm, remove=True):
        """Detach `name` (it goes back into the world where it is now; remove: drop it from the scene)."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        aco = AttachedCollisionObject()
        aco.link_name = f"{arm}_tcp"
        aco.object.id, aco.object.operation = name, CollisionObject.REMOVE
        with self.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)
        if remove:
            self.remove_object(name)

    # ---------------------------------------------------------------- planning
    def _params(self, pipeline, kind, planning_time):
        from moveit.planning import PlanRequestParameters
        p = PlanRequestParameters(self.moveit, pipeline)
        p.max_velocity_scaling_factor, p.max_acceleration_scaling_factor = map(float, self.scaling[kind])
        p.planning_time = float(planning_time)
        return p

    def _pose_goal(self, arm, poses, pos_tol=0.002, rot_tol=0.01):
        """Goal constraints (any one of them) for <arm>_tcp at one of poses."""
        from geometry_msgs.msg import PoseStamped
        from moveit_msgs.msg import Constraints, OrientationConstraint, PositionConstraint
        from shape_msgs.msg import SolidPrimitive
        out = []
        for pose in poses:
            c = Constraints()
            pc = PositionConstraint()
            pc.header.frame_id, pc.link_name, pc.weight = "world", f"{arm}_tcp", 1.0
            pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[pos_tol]))
            pc.constraint_region.primitive_poses.append(self._pose_msg(tuple(pose[:3]) + (1, 0, 0, 0)))
            oc = OrientationConstraint()
            oc.header.frame_id, oc.link_name, oc.weight = "world", f"{arm}_tcp", 1.0
            oc.orientation = self._pose_msg(pose).orientation
            oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = rot_tol
            c.position_constraints.append(pc)
            c.orientation_constraints.append(oc)
            out.append(c)
        return out

    def plan(self, arm, goal=None, joints=None, planner="ompl", kind="transit", start=None, symmetric=True,
             planning_time=PLAN_TIME):
        """Plan one arm from the scene's current state (start: None = the robot's state now, "scene" = the scene's
        current state as it is, a robot state dict, or {arm: q6} applied over the scene state) to a pose / joints / 'home'. planner "ompl" (OMPL RRTConnect, pose
        goals as goal constraints, both 180-deg twins when symmetric) or "lin" (Pilz LIN to a pose). kind: profile
        scaling (transit | carry | approach | lift | retreat). Returns (trajectory | None, info)."""
        t0 = time.time()
        if start is None:
            self.set_state()
        elif isinstance(start, str):
            assert start == "scene", start
        elif "arms" in start:
            self.set_state(start)
        else:
            self.set_state(None, start)
        goal = joints if joints is not None else goal
        pc = self.moveit.get_planning_component(f"{arm}_arm")
        pc.set_start_state_to_current_state()
        if isinstance(goal, str):
            if goal != "home":
                raise ValueError(f"unknown named state {goal!r}")
            goal = HOME
        goal = list(goal)
        if planner == "lin":
            from geometry_msgs.msg import PoseStamped
            ps = PoseStamped()
            ps.header.frame_id, ps.pose = "world", self._pose_msg(goal)
            pc.set_goal_state(pose_stamped_msg=ps, pose_link=f"{arm}_tcp")
            pipeline = "pilz_lin"
        elif len(goal) == 6:
            with self.psm.read_only() as sc:
                gs = self.robot_state(override={a: sc.current_state.get_joint_group_positions(f"{a}_arm") for a in ARMS})
            gs.set_joint_group_positions(f"{arm}_arm", np.asarray(goal, float))
            gs.update()
            pc.set_goal_state(robot_state=gs)
            pipeline = "ompl_rrtc"
        elif len(goal) == 7:
            pc.set_goal_state(motion_plan_constraints=self._pose_goal(arm, [goal, flip(goal)] if symmetric else [goal]))
            pipeline = "ompl_rrtc"
        else:
            raise ValueError("goal: pose (x y z qw qx qy qz), 6 joints or 'home'")
        res = pc.plan(single_plan_parameters=self._params(pipeline, kind, planning_time))
        traj = res.trajectory if res else None
        info = {"ok": traj is not None, "error": None if traj is not None else
                ("Pilz LIN failed (unreachable line or collision)" if planner == "lin" else "MoveIt found no plan"),
                "plan_s": round(time.time() - t0, 3), "planner": "pilz_lin" if planner == "lin" else "ompl"}
        if traj is not None:
            info["duration_s"] = round(traj.duration, 3)
            names, _, q, _ = traj_points(traj)
            info["goal_q"] = [float(q[-1, names.index(f"{arm}_{j}")]) for j in ARM_JOINTS]
        return traj, info

    def plan_both(self, left, right, kind="transit", planning_time=PLAN_TIME, start=None):
        """Plan both arms together (both_arms group) from the robot's state (start "scene": from the scene's current
        state as it is, attached objects included); goals: joints / 'home' / poses (poses as goal constraints on both
        TCPs, without the 180-deg twins)."""
        t0 = time.time()
        if start is None:
            self.set_state()
        else:
            assert start == "scene", start
        pc = self.moveit.get_planning_component("both_arms")
        pc.set_start_state_to_current_state()
        goals = {"left": left, "right": right}
        if all(isinstance(g, str) or len(g) == 6 for g in goals.values()):
            with self.psm.read_only() as sc:
                gs = self.robot_state(override={a: sc.current_state.get_joint_group_positions(f"{a}_arm") for a in ARMS})
            for a, g in goals.items():
                gs.set_joint_group_positions(f"{a}_arm", np.asarray(HOME if isinstance(g, str) else g, float))
            gs.update()
            pc.set_goal_state(robot_state=gs)
        else:
            from moveit_msgs.msg import Constraints
            c = Constraints()
            for a, g in goals.items():
                if isinstance(g, str) or len(g) == 6:
                    raise ValueError("plan_both: mix of pose and joint goals")
                gc = self._pose_goal(a, [g])[0]
                c.position_constraints += gc.position_constraints
                c.orientation_constraints += gc.orientation_constraints
            pc.set_goal_state(motion_plan_constraints=[c])
        res = pc.plan(single_plan_parameters=self._params("ompl_rrtc", kind, planning_time))
        traj = res.trajectory if res else None
        info = {"ok": traj is not None, "error": None if traj is not None else "MoveIt found no plan",
                "plan_s": round(time.time() - t0, 3), "planner": "ompl"}
        if traj is not None:
            info["duration_s"] = round(traj.duration, 3)
        return traj, info

    @staticmethod
    def end_q(traj, arm):
        names, _, q, _ = traj_points(traj)
        return np.array([q[-1, names.index(f"{arm}_{j}")] for j in ARM_JOINTS])

    # ---------------------------------------------------------------- execution
    def execute(self, traj, settle_tol=0.005, settle_timeout=3.0, record=True):
        """Play a MoveIt trajectory on the robot (unchanged: positions, velocities, times), wait for the end +
        settling. Returns the RobotExecutor result: {final_q, final_joint_err, exec_wall_s, history, ...}."""
        names, t, q, qd = traj_points(traj)
        return self.robot.execute(names, t, q, qd=qd, settle_tol=settle_tol, settle_timeout=settle_timeout,
                                  record=record)

    def plan_and_execute(self, arm, goal=None, joints=None, planner="ompl", kind="transit"):
        traj, info = self.plan(arm, goal, joints, planner, kind)
        if traj is not None:
            info.update(self.execute(traj))
        return info

    def plan_and_execute_both(self, left, right):
        traj, info = self.plan_both(left, right)
        if traj is not None:
            info.update(self.execute(traj))
        return info

    def gripper(self, arm, width, speed=None, wait=True, tol=0.003, timeout=2.0, effort=None):
        """Jaw opening [m] 0..0.1 (a direct command; speed [m/s], effort [N per finger] where the backend supports
        them). With wait, returns the opening reached (it stops early on an object: then the result is the object's
        width) after at most timeout s of robot time."""
        self.robot.gripper(arm, width, speed, effort)
        if not wait:
            return None
        t0 = self.state()["t"]
        st = self.robot.wait(lambda s: abs(s["arms"][arm]["grip"] - width) < tol or s["t"] > t0 + timeout,
                             timeout=60)
        return st["arms"][arm]["grip"]

    def path_collisions(self, history, stride=1):
        """Executed robot states (execute()['history']) in collision (real, unpadded geometry)."""
        bad = []
        st = self.state()
        for h in history[::stride]:
            rs = self.robot_state(st, override={a: h[a] for a in ARMS})
            if self.colliding(rs, padded=False):
                bad.append(h["t"])
        return bad
