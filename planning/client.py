"""Python client of the planning node (planning/server/node.py): rclpy action / service clients, NO MoveIt import.
Task code calls these; everything is task-agnostic (arms, poses, widths, scene object ids).

    from planning.client import PlannerClient
    from planning.poses import top_down
    pc = PlannerClient()                                  # own rclpy context + executor thread; waits for the node
    pc.load_scene()                                       # perception's latest detections -> MoveIt scene (once)
    g = pc.choose_grasp("left", "obj_1", candidates)      # poses / 4x4s / candidates.py dicts ("T", "width")
    pc.open("left", g["width"] + 0.01)
    pc.move_joints("left", g["pre_grasp_joints"])         # free move (OMPL) to the chosen pre-grasp
    pc.move_ee("left", g["grasp"], linear=True, touch=["obj_1"])
    pc.close("left", effort=2.0); pc.attach("left", "obj_1")
    pc.move_ee("left", lifted, linear=True, speed="lift", touch=["table"])
    pc.move_both(top_down(0.3, 0.15, 0.15), "home")       # both arms, one synchronized trajectory
    pc.home()

Poses: (x, y, z, qw, qx, qy, qz) or 4x4 of the TCP (<arm>_tcp) in the world frame (planning/poses.py). Every call returns
a dict with "ok" and "message" (and raises only when the node is unreachable). speed: a profile motion kind
(planning/config/profiles.yaml: transit | carry | approach | lift | retreat).
"""
import os
import threading
import time

import numpy as np

from planning.poses import matrix, pose7

NS = "/planning"


def _pose_msg(pose):
    from geometry_msgs.msg import Pose
    x = pose7(pose)
    p = Pose()
    p.position.x, p.position.y, p.position.z = x[:3]
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = x[3:]
    return p


def _pose(msg):
    return (msg.position.x, msg.position.y, msg.position.z,
            msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)


def _target(arm, goal, allow_flip=False, jaw_width=0.0):
    """ArmTarget from a goal: a named state (str), 6 joints, or a pose (7-tuple / 4x4)."""
    from planning_interfaces.msg import ArmTarget
    t = ArmTarget(arm=arm, allow_flip=bool(allow_flip), jaw_width=float(jaw_width))
    if isinstance(goal, str):
        t.named = goal
    else:
        g = np.asarray(goal, float)
        if g.shape == (6,):
            t.joints = [float(v) for v in g]
        else:
            t.pose = _pose_msg(g)
    return t


class PlannerClient:
    def __init__(self, ns=NS, wait=60.0):
        import rclpy
        from planning_interfaces.action import Gripper, Move
        from planning_interfaces.srv import AddBox, ChooseGrasp, LoadScene, ObjectOp
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from std_srvs.srv import Trigger
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(f"planner_client_{os.getpid()}", context=self.ctx)
        self.move_ac = ActionClient(self.node, Move, f"{ns}/move")
        self.grip_ac = ActionClient(self.node, Gripper, f"{ns}/gripper")
        self.srv = {name: self.node.create_client(t, f"{ns}/{name}") for name, t in (
            ("choose_grasp", ChooseGrasp), ("load_scene", LoadScene), ("clear_scene", Trigger), ("add_box", AddBox),
            ("attach", ObjectOp), ("detach", ObjectOp), ("remove_object", ObjectOp), ("get_object", ObjectOp))}
        self.ex = MultiThreadedExecutor(num_threads=2, context=self.ctx)
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()
        if wait:
            self.wait(wait)

    def wait(self, timeout=60.0):
        """Block until every action / service of the node is there."""
        end = time.time() + timeout
        for ac in (self.move_ac, self.grip_ac):
            if not ac.wait_for_server(timeout_sec=max(0.1, end - time.time())):
                raise TimeoutError(f"planning node not up ({ac._action_name})")
        for name, c in self.srv.items():
            if not c.wait_for_service(timeout_sec=max(0.1, end - time.time())):
                raise TimeoutError(f"planning node not up ({name})")

    def close_client(self):
        self.ex.shutdown()
        self.node.destroy_node()
        self.ctx.try_shutdown()

    @staticmethod
    def _done(fut, timeout, what):
        end = time.time() + timeout
        while not fut.done():
            if time.time() > end:
                raise TimeoutError(f"{what}: no answer within {timeout:.0f} s")
            time.sleep(0.005)
        return fut.result()

    def _call(self, name, req, timeout=120.0):
        return self._done(self.srv[name].call_async(req), timeout, f"{NS}/{name}")

    def _action(self, ac, goal, timeout):
        h = self._done(ac.send_goal_async(goal), 30.0, f"{ac._action_name} goal")
        if not h.accepted:
            return None
        return self._done(h.get_result_async(), timeout, f"{ac._action_name} result").result

    # ---------------------------------------------------------------- scene
    def load_scene(self, timeout=10.0, keep_existing=False):
        """MoveIt scene from perception's latest detections (asset meshes at their poses) + a table box at the perceived
        table height. -> {ok, message, object_ids, table_z}."""
        from planning_interfaces.srv import LoadScene
        r = self._call("load_scene", LoadScene.Request(timeout=float(timeout), keep_existing=bool(keep_existing)))
        return dict(ok=r.success, message=r.message, object_ids=list(r.object_ids), table_z=r.table_z)

    def clear_scene(self):
        from std_srvs.srv import Trigger
        r = self._call("clear_scene", Trigger.Request())
        return dict(ok=r.success, message=r.message)

    def add_box(self, oid, pose, size):
        from geometry_msgs.msg import Vector3
        from planning_interfaces.srv import AddBox
        r = self._call("add_box", AddBox.Request(id=oid, pose=_pose_msg(pose), size=Vector3(
            x=float(size[0]), y=float(size[1]), z=float(size[2]))))
        return dict(ok=r.success, message=r.message)

    def _object(self, op, oid, arm="", touch_links=()):
        from planning_interfaces.srv import ObjectOp
        r = self._call(op, ObjectOp.Request(arm=arm, object_id=oid, touch_links=list(touch_links)))
        out = dict(ok=r.success, message=r.message, attached_to=r.attached_to)
        if r.success and op != "remove_object":
            out["pose"] = _pose(r.pose)
            out["T"] = matrix(out["pose"])
        return out

    def attach(self, arm, oid, touch_links=()):
        """The scene object is fixed to the arm's TCP where it is now (call after closing on it)."""
        return self._object("attach", oid, arm, touch_links)

    def detach(self, oid, arm=""):
        """The held object stays in the world where it is now."""
        return self._object("detach", oid, arm)

    def remove(self, oid):
        return self._object("remove_object", oid)

    def object_pose(self, oid):
        """-> {ok, pose, T, attached_to}: the scene object's pose now (a held one moves with the hand)."""
        return self._object("get_object", oid)

    # ---------------------------------------------------------------- grasp choice
    def choose_grasp(self, arm, oid, grasps, widths=None, pre_distance=0.06, pre_width=0.0, check_approach=True,
                     timeout=30.0, assume=None):
        """First reachable candidate (in the given order): collision-free IK at it and at its pre-pose pre_distance
        back along the approach (pre_distance < 0: none, IK at the pose only); check_approach: + a free plan to the
        pre-pose and a straight approach line. Nothing
        moves. grasps: poses / 4x4s / dicts with "T" (+ "width", e.g. planning/grasps/candidates.py). oid "" = no
        object (e.g. choosing among place poses). assume=(arm, q6): check as if that arm were at q6 (e.g. where the
        other arm will meet this one). -> {ok, message, index, grasp, pre_grasp, grasp_joints, pre_grasp_joints, width,
        tried} (poses as 7-tuples)."""
        from planning_interfaces.srv import ChooseGrasp
        poses, ws = [], []
        for g in grasps:
            if isinstance(g, dict):
                poses.append(g["T"])
                ws.append(g.get("width"))
            else:
                poses.append(g)
        if widths is None:
            widths = ws if ws and all(w is not None for w in ws) else []
        req = ChooseGrasp.Request(arm=arm, object_id=oid, grasps=[_pose_msg(p) for p in poses],
                                  widths=[float(w) for w in widths], pre_distance=float(pre_distance),
                                  pre_width=float(pre_width), check_approach=bool(check_approach), timeout=float(timeout))
        if assume:
            req.assume_arm, req.assume_joints = assume[0], [float(v) for v in assume[1]]
        r = self._call("choose_grasp", req, timeout + 60.0)
        out = dict(ok=r.success, message=r.message, index=r.index, tried=r.tried)
        if r.success:
            out.update(grasp=_pose(r.grasp), pre_grasp=_pose(r.pre_grasp), grasp_joints=list(r.grasp_joints),
                       pre_grasp_joints=list(r.pre_grasp_joints), width=r.width)
        return out

    # ---------------------------------------------------------------- motion
    def move(self, targets, linear=False, speed="", touch=(), plan_only=False, planning_time=0.0, timeout=600.0):
        """targets: [(arm, goal)] or [(arm, goal, allow_flip, jaw_width)]; one per arm. -> {ok, message, executed,
        plan_time, duration, final_joint_error, final_joints {arm: q6}, final_poses {arm: pose}, executed_states,
        executed_collisions}."""
        from planning_interfaces.action import Move
        ts = [_target(*t) for t in targets]
        goal = Move.Goal(targets=ts, linear=bool(linear), speed=speed, touch_objects=list(touch),
                         plan_only=bool(plan_only), planning_time=float(planning_time))
        r = self._action(self.move_ac, goal, timeout)
        if r is None:
            return dict(ok=False, message="goal rejected", executed=False)
        arms = [t.arm for t in ts]
        q = list(r.final_joints)
        return dict(ok=r.success, message=r.message, executed=r.executed, plan_time=r.plan_time, duration=r.duration,
                    final_joint_error=r.final_joint_error,
                    final_joints={a: q[6 * i:6 * i + 6] for i, a in enumerate(arms)} if len(q) == 6 * len(arms) else {},
                    final_poses={a: _pose(p) for a, p in zip(arms, r.final_poses)},
                    executed_states=r.executed_states, executed_collisions=r.executed_collisions)

    def move_ee(self, arm, pose, linear=False, speed="", touch=(), allow_flip=False, jaw_width=0.0, plan_only=False,
                planning_time=0.0):
        """TCP to pose: free motion (OMPL; allow_flip: the 180-deg twin about the approach is fine too) or a straight
        line (linear, Pilz LIN). touch: scene objects the hand and what it holds may touch on the way. jaw_width: the
        fingers' opening in the plan's collision checks (0 = as measured)."""
        return self.move([(arm, pose, allow_flip, jaw_width)], linear, speed, touch, plan_only, planning_time)

    def move_joints(self, arm, goal, speed="", touch=(), plan_only=False, planning_time=0.0):
        """Free motion to 6 joint values or a named SRDF state ("home"); arm "both" + a name moves both arms together."""
        if arm == "both":
            return self.move([("left", goal), ("right", goal)], False, speed, touch, plan_only, planning_time)
        return self.move([(arm, goal)], False, speed, touch, plan_only, planning_time)

    def move_both(self, left, right, speed="", touch=(), allow_flip=False, plan_only=False, planning_time=0.0):
        """Both arms in ONE synchronized trajectory; each goal a pose, 6 joints or a named state."""
        return self.move([("left", left, allow_flip), ("right", right, allow_flip)], False, speed, touch, plan_only,
                         planning_time)

    def home(self, arm="both", speed=""):
        return self.move_joints(arm, "home", speed)

    # ---------------------------------------------------------------- grippers
    def gripper(self, arm, width, effort=0.0, speed=0.0, timeout=60.0):
        """Jaw opening [m] -> {ok, message, width (measured), reached_goal, stalled}."""
        from planning_interfaces.action import Gripper
        r = self._action(self.grip_ac, Gripper.Goal(arm=arm, width=float(width), effort=float(effort), speed=float(speed)),
                         timeout)
        if r is None:
            return dict(ok=False, message="goal rejected")
        return dict(ok=r.success, message=r.message, width=r.width, reached_goal=r.reached_goal, stalled=r.stalled)

    def open(self, arm, width=0.08, speed=0.0):
        """Open to width [m] (e.g. 0.05 = 5 cm); -> measured opening [m] (None on failure)."""
        r = self.gripper(arm, width, speed=speed)
        return r["width"] if r["ok"] else None

    def close(self, arm, effort=0.0, speed=0.0):
        """Close (effort N per finger, 0 = rig default); -> measured opening [m]: ~the object's width when holding one."""
        r = self.gripper(arm, 0.0, effort, speed)
        return r["width"] if r["ok"] else None
