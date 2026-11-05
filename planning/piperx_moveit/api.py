"""Python API: collision-aware planning (MoveIt 2) for the bimanual PiperX; motion goes through a RobotExecutor
(execution/interfaces.py: sim or real backend, chosen by the caller), which also supplies the joint state.

Runs in the MoveIt image (piperx-moveit-jazzy).

    from planning.piperx_moveit.api import PiperXMoveIt, top_down
    rig = PiperXMoveIt(robot=robot)                       # MoveItPy; robot = a RobotExecutor
    r = rig.plan_and_execute("left", top_down(0.35, 0.15, 0.20, yaw=0.0))
    r = rig.plan_and_execute("right", joints=[0, 1.0, -0.8, 0, 0.5, 0])
    r = rig.plan_and_execute_both(left=top_down(0.4, 0.2, 0.2), right="home")
    rig.gripper("left", 0.08)                             # jaw opening [m], waits
    rig.add_box("bin", (0.6, -0.45, 0.15), (0.45, 0.35, 0.30))   # extra obstacles

Frames: every pose is the TCP (<arm>_tcp: 0.12 m past gripper_base, between the
fingertips) in the rig/world frame (lightbox floor, midway between the arm bases;
x into the lightbox, y to the left arm, z up). TCP axes: z = approach (out of the
jaws), x = finger closing direction. Pose = (x, y, z, qw, qx, qy, qz).
top_down(x, y, z, yaw): approach straight down, fingers closing along world
(cos yaw, sin yaw, 0).

Goals: a pose (7-tuple), joints=[6] or a named state ("home"). Pose goals are
solved by collision-aware IK first (several seeds, the solution closest to the
current joints wins; the pose turned 180 deg about the approach axis counts as the
same grasp, see ik()), then OMPL RRTConnect plans in joint space, with the other arm
at its current sim state as an obstacle; planner="lin" uses Pilz LIN (straight TCP
line, e.g. approach/retreat). Each result dict has "ok", "error", plan/exec times and
the final joint error. Trajectories are time-parameterised by MoveIt (TOTG, joint
limits in config/joint_limits.yaml) and played unchanged by the RobotExecutor.
"""
import math
import time

import numpy as np

from .config import ARM_JOINTS, ARMS, HOME, moveit_config

# rig links welded to the world (robot links in the URDF, scenery in practice)
STATIC_LINKS = ("lightbox", "bench", "left_stand", "right_stand", "cam_335lg_link")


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
    """The same TCP pose turned 180 deg about its approach (z) axis."""
    R = matrix_from_quat(pose[3:7]) @ np.diag([-1.0, -1.0, 1.0])
    return tuple(pose[:3]) + quat_from_matrix(R)


class PiperXMoveIt:
    def __init__(self, robot, node_name="piperx_moveit", publish_joint_states=True):
        import rclpy
        from moveit.planning import MoveItPy
        if not rclpy.ok():
            rclpy.init()
        self.moveit = MoveItPy(node_name=node_name, config_dict=moveit_config())
        self.model = self.moveit.get_robot_model()
        self.psm = self.moveit.get_planning_scene_monitor()
        self.robot = robot
        self.robot.state(timeout=60)
        self.js_pub = None
        if publish_joint_states:
            from sensor_msgs.msg import JointState
            self._js_node = rclpy.create_node(node_name + "_joint_states")
            self.js_pub = self._js_node.create_publisher(JointState, "/joint_states", 10)
            self._JointState = JointState
            self.robot.add_listener(self._publish_js)

    # ---------------------------------------------------------------- state
    def _publish_js(self, st):
        m = self._JointState()
        m.header.stamp = self._js_node.get_clock().now().to_msg()
        names, pos = [], []
        for a in ARMS:
            s = st["arms"][a]
            names += [f"{a}_{j}" for j in ARM_JOINTS] + [f"{a}_gripper", f"{a}_gripper_joint1", f"{a}_gripper_joint2"]
            pos += [float(v) for v in s["q"]] + [float(s["grip"])] + [float(v) for v in s["fingers"]]
        m.name, m.position = names, pos
        self.js_pub.publish(m)

    def state(self):
        return self.robot.state()

    def q(self, arm, st=None):
        return np.array((st or self.state())["arms"][arm]["q"])

    def robot_state(self, st=None, override=None):
        """MoveIt RobotState from a sim state (both arms + grippers); override: {arm: q6}."""
        from moveit.core.robot_state import RobotState
        st = st or self.state()
        rs = RobotState(self.model)
        rs.set_to_default_values()
        for a in ARMS:
            q = (override or {}).get(a, st["arms"][a]["q"])
            rs.set_joint_group_positions(f"{a}_arm", np.asarray(q, float))
            g = float(np.clip(st["arms"][a]["grip"], 0.0, 0.1))
            rs.set_joint_group_positions(f"{a}_gripper", np.array([g]))
        rs.update()
        return rs

    def colliding(self, rs, padded=True):
        """Full-robot collision check (self, arm-arm, environment, added objects). padded:
        with the planning padding (default_robot_padding in config/joint_limits.yaml), as the
        planner sees it; unpadded = the real geometry."""
        from moveit.core.collision_detection import CollisionRequest, CollisionResult
        req, res = CollisionRequest(), CollisionResult()
        rs.update()
        with self.psm.read_only() as scene:
            (scene.check_collision if padded else scene.check_collision_unpadded)(req, res, rs)
        return bool(res.collision)

    def fk(self, arm, q):
        rs = self.robot_state(override={arm: q})
        p = rs.get_pose(f"{arm}_tcp")
        return (p.position.x, p.position.y, p.position.z,
                p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)

    # ---------------------------------------------------------------- scene
    def add_box(self, name, xyz, size, quat=(1, 0, 0, 0)):
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", name, CollisionObject.ADD
        box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, xyz)
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = map(float, quat)
        co.primitives.append(box)
        co.primitive_poses.append(p)
        with self.psm.read_write() as scene:
            scene.apply_collision_object(co)
            # an object resting on the lightbox floor would otherwise "collide" with the
            # static rig links (they are robot links here) and invalidate every state
            acm = scene.allowed_collision_matrix
            for link in STATIC_LINKS:
                acm.set_entry(name, link, True)
            scene.current_state.update()

    def remove_object(self, name):
        from moveit_msgs.msg import CollisionObject
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "world", name, CollisionObject.REMOVE
        with self.psm.read_write() as scene:
            scene.apply_collision_object(co)

    # ---------------------------------------------------------------- IK
    @staticmethod
    def _pose_msg(pose):
        from geometry_msgs.msg import Pose
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pose[:3])
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = map(float, pose[3:7])
        return p

    def ik(self, arm, pose, seeds=24, timeout=0.05, st=None, pos_tol=0.002, rot_tol_deg=1.0, symmetric=True):
        """Collision-free IK for the arm's TCP (other arm at its sim state); the solution
        nearest to the current joints, or None. symmetric: the parallel gripper is the same
        when turned 180 deg about the approach axis, so that pose is accepted too (J6 has
        only +-163 deg, so it often decides whether a grasp yaw is reachable)."""
        st = st or self.state()
        if symmetric:
            sols = [self.ik(arm, p, seeds, timeout, st, pos_tol, rot_tol_deg, False) for p in (pose, flip(pose))]
            sols = [q for q in sols if q is not None]
            if not sols:
                return None
            q0 = self.q(arm, st)
            return min(sols, key=lambda q: float(np.max(np.abs(q - q0))))
        q0 = self.q(arm, st)
        group = f"{arm}_arm"
        rng = np.random.default_rng(0)
        best, best_d = None, 1e9
        R_goal = matrix_from_quat(pose[3:7])
        for k in range(seeds):
            rs = self.robot_state(st)
            if k > 0:   # seed 0 = current joints, then perturbed seeds (KDL clamps to the limits)
                rs.set_joint_group_positions(group, q0 + rng.normal(0, 0.6 if k < seeds // 2 else 1.5, 6))
                rs.update()
            if not rs.set_from_ik(group, self._pose_msg(pose), f"{arm}_tcp", timeout):
                continue
            rs.update()
            q = np.array(rs.get_joint_group_positions(group))
            p = rs.get_pose(f"{arm}_tcp")
            perr = np.linalg.norm(np.array([p.position.x, p.position.y, p.position.z]) - np.array(pose[:3]))
            R = matrix_from_quat((p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z))
            rerr = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_goal.T @ R) - 1) / 2))))
            if perr > pos_tol or rerr > rot_tol_deg or self.colliding(rs):
                continue
            d = float(np.max(np.abs(q - q0)))
            if d < best_d:
                best, best_d = q, d
        return best

    # ---------------------------------------------------------------- planning
    def _goal_joints(self, arm, goal, st):
        if isinstance(goal, str):
            if goal != "home":
                raise ValueError(f"unknown named state {goal!r}")
            return np.array(HOME), None
        goal = list(goal)
        if len(goal) == 6:
            return np.array(goal, float), None
        if len(goal) == 7:
            q = self.ik(arm, goal, st=st)
            return q, (None if q is not None else "no collision-free IK solution")
        raise ValueError("goal: pose (x y z qw qx qy qz), 6 joints or 'home'")

    def _plan_joints(self, group, goal_q, st, pipeline="ompl_rrtc", tries=3):
        from moveit.planning import PlanRequestParameters
        pc = self.moveit.get_planning_component(group)
        start = self.robot_state(st)
        pc.set_start_state(robot_state=start)
        goal = self.robot_state(st, override=goal_q)
        if self.colliding(goal):
            return None, "goal state in collision", 0.0
        pc.set_goal_state(robot_state=goal)
        params = PlanRequestParameters(self.moveit, pipeline)
        t0 = time.time()
        for _ in range(tries):
            res = pc.plan(single_plan_parameters=params)
            if res:
                return res.trajectory, None, time.time() - t0
        return None, "planner failed", time.time() - t0

    def _plan_lin(self, arm, pose, st):
        from moveit.planning import PlanRequestParameters
        from geometry_msgs.msg import PoseStamped
        pc = self.moveit.get_planning_component(f"{arm}_arm")
        pc.set_start_state(robot_state=self.robot_state(st))
        ps = PoseStamped()
        ps.header.frame_id = "world"
        ps.pose = self._pose_msg(pose)
        pc.set_goal_state(pose_stamped_msg=ps, pose_link=f"{arm}_tcp")
        t0 = time.time()
        res = pc.plan(single_plan_parameters=PlanRequestParameters(self.moveit, "pilz_lin"))
        if not res:
            return None, "Pilz LIN failed (unreachable line or collision)", time.time() - t0
        return res.trajectory, None, time.time() - t0

    def plan(self, arm, goal=None, joints=None, planner="ompl"):
        """Plan one arm to a pose / joints / 'home'. Returns (trajectory | None, info dict)."""
        st = self.state()
        goal = joints if joints is not None else goal
        t0 = time.time()
        if planner == "lin":
            traj, err, tp = self._plan_lin(arm, goal, st)
            goal_q = None
        else:
            goal_q, err = self._goal_joints(arm, goal, st)
            traj, tp = None, 0.0
            if goal_q is not None:
                traj, err, tp = self._plan_joints(f"{arm}_arm", {arm: goal_q}, st)
        info = {"ok": traj is not None, "error": err, "plan_s": round(time.time() - t0, 3),
                "planner_s": round(tp, 3), "goal_q": None if goal_q is None else list(map(float, goal_q))}
        if traj is not None:
            info["duration_s"] = round(traj.duration, 3)
        return traj, info

    def plan_both(self, left, right):
        """Plan both arms together (both_arms group) to goals as in plan()."""
        st = self.state()
        t0 = time.time()
        goals, err = {}, None
        for arm, g in (("left", left), ("right", right)):
            goals[arm], e = self._goal_joints(arm, g, st)
            err = err or (e and f"{arm}: {e}")
        traj, tp = None, 0.0
        if err is None:
            traj, err, tp = self._plan_joints("both_arms", goals, st)
        info = {"ok": traj is not None, "error": err, "plan_s": round(time.time() - t0, 3),
                "planner_s": round(tp, 3),
                "goal_q": {a: (None if q is None else list(map(float, q))) for a, q in goals.items()}}
        if traj is not None:
            info["duration_s"] = round(traj.duration, 3)
        return traj, info

    # ---------------------------------------------------------------- execution
    def execute(self, traj, settle_tol=0.01, settle_timeout=3.0, record=True):
        """Play a MoveIt trajectory on the robot (unchanged), wait for the end + settling.
        Returns the RobotExecutor result: {final_q, final_joint_err (max |q - q_end| over moved joints), exec_wall_s, history, ...}."""
        msg = traj.get_robot_trajectory_msg().joint_trajectory
        t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points]
        return self.robot.execute(list(msg.joint_names), t, [list(p.positions) for p in msg.points],
                                  settle_tol=settle_tol, settle_timeout=settle_timeout, record=record)

    def plan_and_execute(self, arm, goal=None, joints=None, planner="ompl"):
        traj, info = self.plan(arm, goal, joints, planner)
        if traj is not None:
            info.update(self.execute(traj))
        return info

    def plan_and_execute_both(self, left, right):
        traj, info = self.plan_both(left, right)
        if traj is not None:
            info.update(self.execute(traj))
        return info

    def gripper(self, arm, width, wait=True, tol=0.003, timeout_sim=2.0):
        """Jaw opening [m] 0..0.1. With wait, returns the opening reached (it stops early on
        an object: then the result is the object's width)."""
        self.robot.gripper(arm, width)
        if not wait:
            return None
        t0 = self.state()["t"]
        st = self.robot.wait(lambda s: abs(s["arms"][arm]["grip"] - width) < tol or s["t"] > t0 + timeout_sim,
                             timeout=60)
        return st["arms"][arm]["grip"]

    def path_collisions(self, history, stride=1):
        """Executed sim states (execute()['history']) in collision (real, unpadded geometry)."""
        bad = []
        st = self.state()
        for h in history[::stride]:
            rs = self.robot_state(st, override={a: h[a] for a in ARMS})
            if self.colliding(rs, padded=False):
                bad.append(h["t"])
        return bad
