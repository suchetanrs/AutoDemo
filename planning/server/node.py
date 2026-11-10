"""The planning ROS 2 node (MoveIt image): task-agnostic motion planning for both PiperX arms behind ROS 2 actions and
services (types: planning/interfaces, package planning_interfaces). MoveIt (planning/server/motion.py) plans; the rig's
own interface executes (planning/server/rig.py: FollowJointTrajectory / GripperCommand, joint states; same names on the
sim and the real rig). Client helper without MoveIt: planning/client.py.

  actions   /planning/move           planning_interfaces/action/Move      one arm, or both arms synchronized: named
                                                                          state / joints / TCP pose; free (OMPL) or
                                                                          linear (Pilz LIN); plan_only
            /planning/gripper        planning_interfaces/action/Gripper   jaw opening (effort, speed) -> measured width
  services  /planning/choose_grasp   planning_interfaces/srv/ChooseGrasp  first reachable candidate + pre-pose (no motion)
            /planning/load_scene     planning_interfaces/srv/LoadScene    scene ONCE from /perception/detections + /scene
            /planning/clear_scene    std_srvs/srv/Trigger
            /planning/add_box        planning_interfaces/srv/AddBox
            /planning/attach, /planning/detach, /planning/remove_object, /planning/get_object
                                     planning_interfaces/srv/ObjectOp
  parameters profile (sim | real, default $PIPERX_PROFILE or sim: planning/config/profiles.yaml), gripper_speed_node
            (sim_rig), settle_tol (0.005 rad), settle_timeout (3 s), detections_topic, scene_topic

  python3 -m planning.server.node
"""
import json
import os
import threading
import time
import traceback

import numpy as np

from planning.poses import pose7
from planning.server import scene as sc
from planning.server.motion import Motion, Target, arm_end, traj_points

ARMS = ("left", "right")


def pose_of(msg):
    return (msg.position.x, msg.position.y, msg.position.z,
            msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)


def to_msg(pose):
    from geometry_msgs.msg import Pose
    p = Pose()
    x = pose7(pose)
    p.position.x, p.position.y, p.position.z = x[:3]
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = x[3:]
    return p


def latched_qos():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class PlanningNode:
    def __init__(self):
        import rclpy
        from planning_interfaces.action import Gripper, Move
        from planning_interfaces.srv import AddBox, ChooseGrasp, LoadScene, ObjectOp
        from rclpy.action import ActionServer, CancelResponse, GoalResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from vision_msgs.msg import Detection3DArray
        from planning.server.rig import Rig
        if not rclpy.ok():
            rclpy.init()
        self.node = n = rclpy.create_node("planning")
        for k, v in (("profile", os.environ.get("PIPERX_PROFILE", "sim")), ("gripper_speed_node", "sim_rig"),
                     ("settle_tol", 0.005), ("settle_timeout", 3.0), ("detections_topic", "/perception/detections"),
                     ("scene_topic", "/perception/scene")):
            n.declare_parameter(k, v)
        self.cbg = ReentrantCallbackGroup()
        self.lock = threading.Lock()            # one planning-scene operation at a time (moves included)
        self.rig = Rig(n, self.cbg, self.p("gripper_speed_node"))
        self.motion = Motion(self.p("profile"))
        self.perceived = {"det": None, "facts": None}
        n.create_subscription(Detection3DArray, self.p("detections_topic"), lambda m: self.perceived.__setitem__("det", m),
                              latched_qos(), callback_group=self.cbg)
        n.create_subscription(String, self.p("scene_topic"), lambda m: self.perceived.__setitem__("facts", m),
                              latched_qos(), callback_group=self.cbg)
        acc = dict(goal_callback=lambda r: GoalResponse.ACCEPT, cancel_callback=lambda g: CancelResponse.ACCEPT,
                   callback_group=self.cbg)
        ActionServer(n, Move, "~/move", execute_callback=self.on_move, **acc)
        ActionServer(n, Gripper, "~/gripper", execute_callback=self.on_gripper, **acc)
        n.create_service(ChooseGrasp, "~/choose_grasp", self.guard(self.on_choose), callback_group=self.cbg)
        n.create_service(LoadScene, "~/load_scene", self.guard(self.on_load_scene), callback_group=self.cbg)
        n.create_service(Trigger, "~/clear_scene", self.guard(self.on_clear_scene), callback_group=self.cbg)
        n.create_service(AddBox, "~/add_box", self.guard(self.on_add_box), callback_group=self.cbg)
        for op in ("attach", "detach", "remove_object", "get_object"):
            n.create_service(ObjectOp, f"~/{op}", self.guard(lambda q, r, op=op: self.on_object(op, q, r)),
                             callback_group=self.cbg)
        n.get_logger().info(f"planning node up (profile {self.motion.profile}): /planning/{{move,gripper}} actions, "
                            "/planning/{choose_grasp,load_scene,clear_scene,add_box,attach,detach,remove_object,get_object}")

    def p(self, k):
        return self.node.get_parameter(k).value

    def guard(self, fn):
        """Service callback under the scene lock; an exception -> success False + message."""
        def cb(req, resp):
            try:
                with self.lock:
                    return fn(req, resp)
            except Exception as e:  # noqa: BLE001 - reported to the caller
                self.node.get_logger().error(traceback.format_exc())
                resp.success, resp.message = False, f"{type(e).__name__}: {e}"
                return resp
        return cb

    def sync(self):
        st = self.rig.state(timeout=10.0)
        self.motion.sync(st)
        return st

    # ---------------------------------------------------------------- actions
    def on_move(self, gh):
        from planning_interfaces.action import Move
        g, res = gh.request, Move.Result()
        try:
            targets = [Target(t.arm, t.named, list(t.joints), pose_of(t.pose), t.allow_flip, t.jaw_width) for t in g.targets]
            arms = [t.arm for t in targets]
            with self.lock:
                self.sync()
                jaws = {t.arm: t.jaw_width for t in targets if t.jaw_width > 0}
                if jaws:
                    self.motion.set_state(jaws=jaws)
                with self.motion.touching(arms, list(g.touch_objects)):
                    gh.publish_feedback(Move.Feedback(stage="planning"))
                    traj, info = self.motion.plan(targets, g.linear, g.speed, g.planning_time or 5.0)
                    res.plan_time = info["plan_s"]
                    if traj is None:
                        res.message = info["error"]
                        gh.abort()
                        return res
                    names, t, q, qd = traj_points(traj)
                    res.duration = float(t[-1]) if len(t) else 0.0
                    final = {a: arm_end(names, q, a) for a in arms}
                    if not g.plan_only:
                        gh.publish_feedback(Move.Feedback(stage="executing"))
                        ex = self.rig.execute(names, t, q, qd, self.p("settle_tol"), self.p("settle_timeout"),
                                              cancelled=lambda: gh.is_cancel_requested)
                        res.executed = True
                        res.final_joint_error = float(ex["final_joint_err"])
                        final = {a: np.array(ex["final_q"][a]) for a in arms}
                        self.motion.set_state(q=final)
                        res.executed_states, res.executed_collisions = self.motion.path_collisions(ex["history"])
                    res.final_joints = [float(v) for a in arms for v in final[a]]
                    res.final_poses = [to_msg(self.motion.tcp(a, final[a])) for a in arms]
            res.success = True
            res.message = (f"{'planned' if g.plan_only else 'done'} ({info['planner']}, plan {info['plan_s']} s, "
                           f"trajectory {res.duration:.2f} s)")
            gh.succeed()
        except Exception as e:  # noqa: BLE001 - reported to the caller
            self.node.get_logger().error(traceback.format_exc())
            res.success, res.message = False, f"{type(e).__name__}: {e}"
            if gh.is_cancel_requested:
                gh.canceled()
            else:
                gh.abort()
        return res

    def on_gripper(self, gh):
        from planning_interfaces.action import Gripper
        g, res = gh.request, Gripper.Result()
        try:
            if g.arm not in ARMS:
                raise ValueError(f"arm must be left | right, got {g.arm!r}")
            r = self.rig.gripper(g.arm, g.width, g.effort, g.speed)
            res.success, res.width, res.reached_goal, res.stalled = r["ok"], r["width"], r["reached_goal"], r["stalled"]
            res.message = f"opening {r['width'] * 1000:.1f} mm (status {r['status']})"
            gh.succeed()
        except Exception as e:  # noqa: BLE001
            self.node.get_logger().error(traceback.format_exc())
            res.success, res.message = False, f"{type(e).__name__}: {e}"
            gh.abort()
        return res

    # ---------------------------------------------------------------- services
    def on_choose(self, req, resp):
        if req.arm not in ARMS:
            raise ValueError(f"arm must be left | right, got {req.arm!r}")
        if req.widths and len(req.widths) != len(req.grasps):
            raise ValueError(f"{len(req.widths)} widths for {len(req.grasps)} grasps")
        if req.object_id and self.motion.object_pose(req.object_id) is None:
            raise ValueError(f"no object {req.object_id!r} in the scene")
        self.sync()
        assume = None
        if req.assume_arm:
            if req.assume_arm not in ARMS or len(req.assume_joints) != 6:
                raise ValueError(f"assume: arm left | right and 6 joints, got {req.assume_arm!r}, {len(req.assume_joints)}")
            assume = {req.assume_arm: np.array(req.assume_joints, float)}
        r = self.motion.choose(req.arm, req.object_id, [pose_of(p) for p in req.grasps], list(req.widths),
                               req.pre_distance if req.pre_distance else 0.06, req.pre_width, req.check_approach, req.timeout or 30.0,
                               assume)
        resp.success, resp.index, resp.tried = r["ok"], r["index"], r["tried"]
        if r["ok"]:
            resp.grasp, resp.pre_grasp = to_msg(r["grasp"]), to_msg(r["pre_grasp"])
            resp.grasp_joints = [float(v) for v in r["q_grasp"]]
            resp.pre_grasp_joints = [float(v) for v in r["q_pre"]]
            resp.width = float(r["width"])
            resp.message = f"candidate {r['index']} of {len(req.grasps)} ({r['tried']} tried)"
        else:
            resp.message = f"no feasible candidate of {len(req.grasps)} ({r['tried']} tried): " + "; ".join(r["why"][-5:])
        return resp

    def on_load_scene(self, req, resp):
        end = time.time() + (req.timeout or 10.0)
        while self.perceived["det"] is None and time.time() < end:
            time.sleep(0.05)
        det, facts = self.perceived["det"], self.perceived["facts"]
        if det is None:
            raise TimeoutError(f"nothing on {self.p('detections_topic')} (perception not run?)")
        if not req.keep_existing:
            for oid in list(self.motion.poses):
                self.motion.remove(oid)
        ids = []
        for oid, cls, pose in sc.detections(det):
            if oid in self.motion.attached:      # held now: it stays where the hand has it
                continue
            self.motion.add_meshes(oid, pose, sc.asset_meshes(cls))
            ids.append(oid)
        z = sc.table_z(json.loads(facts.data) if facts is not None else None)
        if z is not None:
            pose, size = sc.table_box(z)
            self.motion.add_box(sc.TABLE_ID, pose, size)
            ids.append(sc.TABLE_ID)
        resp.success, resp.object_ids, resp.table_z = True, ids, float(z if z is not None else float("nan"))
        resp.message = f"{len(ids)} objects" + ("" if z is not None else " (no table height in the scene facts)")
        return resp

    def on_clear_scene(self, req, resp):
        self.motion.clear()
        resp.success, resp.message = True, "scene cleared"
        return resp

    def on_add_box(self, req, resp):
        self.motion.add_box(req.id, pose_of(req.pose), (req.size.x, req.size.y, req.size.z))
        resp.success, resp.message = True, f"box {req.id}"
        return resp

    def on_object(self, op, req, resp):
        oid = req.object_id
        if op in ("attach", "detach"):
            self.sync()       # attach / detach where the object is NOW (robot state)
        if op == "attach":
            if req.arm not in ARMS:
                raise ValueError(f"arm must be left | right, got {req.arm!r}")
            self.motion.attach(oid, req.arm, list(req.touch_links))
        elif op == "detach":
            if oid not in self.motion.attached:
                raise ValueError(f"{oid!r} is not held")
            if req.arm and self.motion.attached[oid][0] != req.arm:
                raise ValueError(f"{oid!r} is held by the {self.motion.attached[oid][0]} arm, not {req.arm}")
            self.motion.detach(oid)
        elif op == "remove_object":
            if not self.motion.remove(oid):
                raise ValueError(f"no object {oid!r} in the scene")
            resp.success, resp.message = True, f"{oid} removed"
            return resp
        T = self.motion.object_pose(oid)
        if T is None:
            raise ValueError(f"no object {oid!r} in the scene")
        resp.pose = to_msg(T)
        resp.attached_to = self.motion.attached.get(oid, ("",))[0]
        resp.success, resp.message = True, f"{oid} {op} ok" + (f" (held by {resp.attached_to})" if resp.attached_to else "")
        return resp


def main():
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    pn = PlanningNode()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(pn.node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    try:
        st = pn.rig.state(timeout=120.0)
        pn.node.get_logger().info(f"joint states OK (t = {st['t']:.2f} s)")
    except TimeoutError:
        pn.node.get_logger().warn("no /left|right/joint_states yet (operations wait for them)")
    try:
        while spin.is_alive():
            spin.join(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        os._exit(0)     # MoveItPy threads can hang interpreter shutdown


if __name__ == "__main__":
    main()
