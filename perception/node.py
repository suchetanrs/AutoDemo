"""The perception ROS 2 node (pose image): step 1 = segment + 6D pose + relations of the objects of an objects.yaml scene,
on frames it grabs itself from the rig's camera topics (perception/ros_capture.py; the sim serves the same topics).
ROS 2 only: no other comms. Standard interfaces (no custom package):

  services  /perception/perceive/<scene>   std_srvs/srv/Trigger, one per objects.yaml scene (table, vials, ...): grab ->
                                           segment -> estimate -> publish; response message = JSON {out_dir, stamp,
                                           objects, rrd} or the error (success false)
  topics    /perception/detections         vision_msgs/msg/Detection3DArray (frame "world", stamp = the frames'): per
                                           posed instance id = instance key, class_id = objects.yaml object, score,
                                           pose of the mesh frame (bottom centre, z up; = bbox.center, bbox.size = mesh extent)
            /perception/scene              std_msgs/msg/String, JSON {scene, stamp, results, relations, detections (2D, per
                                           camera), meta}: the relations adapters' scene facts (perception/pose/relations.py)
            both RELIABLE + TRANSIENT_LOCAL depth 1 (a late subscriber gets the last result)
  parameters out_dir (output/perception/<scene>; files only: masks, overlays, perception.json, perceive.rrd), backend
            ($AUTODEMO_POSE_BACKEND or foundationpose; cpu = no-GPU fallback), zoom (objects.yaml zoom crops, real scene
            cam), cams (comma list of cameras to grab; default perception/cameras.yaml), pose_cams (comma list; default
            $POSE_CAMS / all), render, rerun ($AUTODEMO_RERUN, default true),
            dump_frames (out_dir/frames.npz for perception/pose/rerun_view.py)

  python -m perception.node [--model gdino-base+sam2.1-large+siglip]        # the node
  python -m perception.node call SCENE [--out-dir D] [--param k=v ...]      # client: set parameters, call, print
  python -m perception.node wait [--timeout S]                              # exit 0 once the services are up
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

MODEL = "gdino-base+sam2.1-large+siglip"
BACKEND = os.environ.get("AUTODEMO_POSE_BACKEND") or "foundationpose"   # foundationpose | cpu
RERUN = os.environ.get("AUTODEMO_RERUN", "1") == "1"


def dets_of(seg):
    return {cam: {o: {k: d[k] for k in ("score", "pixels", "box")} for o, d in r["objects"].items()} for cam, r in seg.items()}


def perceive(seg, frames, scene, out, backend=BACKEND, zoom=False, render=True, rerun=RERUN, pose_cams=None):
    """segment (objects.yaml) -> estimate_capture -> relations adapter; files into `out`. -> perception.json dict."""
    from perception.capture_io import segment_objects
    from perception.pose import estimator, relations
    from perception.pose.overlay import render_capture
    t0 = time.time()
    specs, scenes = estimator.load_specs()
    objs = scenes[scene]
    masks = os.path.join(out, "masks")
    sg = segment_objects(seg, frames, masks, objs, specs, zoom=zoom)
    t1 = time.time()
    est = estimator.estimate_capture(frames, masks, objs, specs, backend_name=backend, cams=pose_cams or None)
    fl = est["_meta"].get("floor")
    if scene == "vials":
        res, rel = relations.vials_results(est, specs, objs, fl), None
    else:
        res, rel = relations.table_results(est, specs, objs, fl)
        res["_meta"] = est["_meta"]
    t2 = time.time()
    if render:
        render_capture(frames, est, out, specs)
    t3 = time.time()
    rrd = None
    if rerun:                             # 3D view (world frame) of this call; never fails the perception
        try:
            from perception.pose import rerun_view
            rrd = rerun_view.write(frames, est, os.path.join(out, "perceive.rrd"), masks=masks, specs=specs,
                                   title=f"perceive {scene} ({backend})")
        except Exception as e:  # noqa: BLE001
            rrd = f"not written: {type(e).__name__}: {e}"
            print(f"[perception] rerun: {rrd}", flush=True)
    js = dict(scene=scene, stamp=frames.meta.get("stamp"), frames=frames.meta, results=res, detections=dets_of(sg),
              model=seg.name, backend=backend, estimate=est,
              timings=dict(grab_s=frames.meta.get("wait_s"), segment_s=round(t1 - t0, 3), estimate_s=round(t2 - t1, 3),
                           render_s=round(t3 - t2, 3), rerun_s=round(time.time() - t3, 3),
                           per_object=est["_meta"]["per_object"]))
    if rrd:
        js["rerun"] = rrd
    if rel is not None:
        js["relations"] = rel
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "perception.json"), "w") as fh:
        json.dump(js, fh, indent=1, default=float)
    return js


def quat_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def pose_msg(T):
    from geometry_msgs.msg import Pose
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat_xyzw(T[:3, :3]))
    return p


def T_of_pose(p):
    x, y, z, w = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p.position.x, p.position.y, p.position.z
    return T


def detections_msg(est, stamp, specs):
    from builtin_interfaces.msg import Time
    from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
    from perception.pose import estimator
    arr = Detection3DArray()
    arr.header.frame_id = "world"
    arr.header.stamp = Time(sec=int(stamp), nanosec=int(round((stamp - int(stamp)) * 1e9)) % 1000000000)
    for k, r in est.items():
        if k.startswith("_") or not r.get("ok"):
            continue
        d = Detection3D()
        d.header = arr.header
        d.id = k
        h = ObjectHypothesisWithPose()
        h.hypothesis.class_id = r.get("object") or estimator.key_class(k, specs)
        h.hypothesis.score = float(r.get("score") or 0.0)
        h.pose.pose = pose_msg(np.asarray(r["T_obj"], float))
        d.results.append(h)
        d.bbox.center = h.pose.pose
        size = r.get("size")
        if isinstance(size, (list, tuple)) and len(size) == 3:
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = (float(v) for v in size)
        arr.detections.append(d)
    return arr


def latched_qos():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def make_node(seg=None, model=MODEL):
    """The perception node (rclpy must be initialised). seg: an already loaded segmenter (tests share one)."""
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from vision_msgs.msg import Detection3DArray
    from perception.pose import estimator
    from perception.ros_capture import RosCamera

    class PerceptionNode(Node):
        def __init__(self):
            super().__init__("perception")
            if seg is None:
                from perception.segmentation.segmenter import make_segmenter
                self.seg = make_segmenter(model)
            else:
                self.seg = seg
            self.specs, self.scenes = estimator.load_specs()
            for name, val in (("out_dir", ""), ("backend", BACKEND), ("zoom", False), ("pose_cams", os.environ.get("POSE_CAMS", "")),
                              ("cams", ""), ("render", True), ("rerun", RERUN), ("dump_frames", False)):
                self.declare_parameter(name, val)
            self.camera = RosCamera(self, callback_group=ReentrantCallbackGroup())
            self.pub_det = self.create_publisher(Detection3DArray, "~/detections", latched_qos())
            self.pub_scene = self.create_publisher(String, "~/scene", latched_qos())
            self.lock = threading.Lock()
            srv_group = MutuallyExclusiveCallbackGroup()      # one perceive at a time
            for scene in self.scenes:
                self.create_service(Trigger, f"~/perceive/{scene}", lambda req, resp, s=scene: self.on_perceive(s, resp),
                                    callback_group=srv_group)
            self.get_logger().info(f"perception up: {self.seg.name} on {self.seg.device}, services "
                                   f"{[f'/perception/perceive/{s}' for s in self.scenes]}")

        def p(self, name):
            return self.get_parameter(name).value

        def on_perceive(self, scene, resp):
            t0 = time.time()
            out = self.p("out_dir") or os.path.join("output", "perception", scene)
            try:
                with self.lock:
                    frames = self.camera.grab([c for c in str(self.p("cams")).split(",") if c] or None)
                    if self.p("dump_frames"):
                        os.makedirs(out, exist_ok=True)
                        frames.save(os.path.join(out, "frames.npz"))
                    pc = [c for c in str(self.p("pose_cams")).split(",") if c]
                    js = perceive(self.seg, frames, scene, out, backend=self.p("backend"), zoom=bool(self.p("zoom")),
                                  render=bool(self.p("render")), rerun=bool(self.p("rerun")), pose_cams=pc)
                    stamp = float(frames.meta["stamp"])
                    self.pub_det.publish(detections_msg(js["estimate"], stamp, self.specs))
                    facts = {k: js.get(k) for k in ("scene", "stamp", "results", "relations", "detections")}
                    facts["meta"] = js["estimate"]["_meta"]
                    self.pub_scene.publish(String(data=json.dumps(facts, default=float)))
                resp.success = True
                resp.message = json.dumps({"out_dir": out, "stamp": stamp, "rrd": js.get("rerun"),
                                           "objects": sorted(k for k, v in js["estimate"].items()
                                                             if not k.startswith("_") and v.get("ok")),
                                           "total_s": round(time.time() - t0, 2)})
            except Exception as e:  # noqa: BLE001 - reported to the caller
                import traceback
                traceback.print_exc()
                resp.success, resp.message = False, f"{type(e).__name__}: {e}"
            self.get_logger().info(f"perceive {scene}: {resp.success} {resp.message[:300]}")
            return resp

    return PerceptionNode()


class Client:
    """ROS 2 client of the perception node: set its parameters, call /perception/perceive/<scene>, get the published
    Detection3DArray + scene facts of that call. Used by `python -m perception.node call` and the tests."""

    def __init__(self, node, target="perception"):
        from rclpy.parameter_client import AsyncParameterClient
        from std_msgs.msg import String
        from vision_msgs.msg import Detection3DArray
        self.node, self.target = node, target
        self.params = AsyncParameterClient(node, target)
        self.lock, self.det, self.scene = threading.Lock(), None, None
        node.create_subscription(Detection3DArray, f"/{target}/detections", lambda m: self._set("det", m), latched_qos())
        node.create_subscription(String, f"/{target}/scene", lambda m: self._set("scene", m), latched_qos())

    def _set(self, k, m):
        with self.lock:
            setattr(self, k, m)

    def wait(self, scene=None, timeout=600):
        from std_srvs.srv import Trigger
        cli = self.node.create_client(Trigger, f"/{self.target}/perceive/{scene or 'table'}")
        ok = cli.wait_for_service(timeout_sec=timeout)
        self.node.destroy_client(cli)
        return ok

    def set_params(self, **kw):
        from rclpy.parameter import Parameter
        if not kw:
            return
        if not self.params.wait_for_services(timeout_sec=30):
            raise TimeoutError(f"no parameter services of /{self.target}")
        fut = self.params.set_parameters([Parameter(k, value=v) for k, v in kw.items()])
        t0 = time.time()
        while not fut.done():
            if time.time() - t0 > 30:
                raise TimeoutError("set_parameters")
            time.sleep(0.01)
        bad = [r.reason for r in fut.result().results if not r.successful]
        if bad:
            raise RuntimeError(f"set_parameters: {bad}")

    def perceive(self, scene, timeout=900, **params):
        """-> (response dict (+ "success"), Detection3DArray of this call or None, scene facts dict or None)."""
        from std_srvs.srv import Trigger
        self.set_params(**params)
        cli = self.node.create_client(Trigger, f"/{self.target}/perceive/{scene}")
        try:
            if not cli.wait_for_service(timeout_sec=60):
                raise TimeoutError(f"no service /{self.target}/perceive/{scene}")
            fut = cli.call_async(Trigger.Request())
            t0 = time.time()
            while not fut.done():
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"/{self.target}/perceive/{scene}: no answer in {timeout} s")
                time.sleep(0.02)
        finally:
            self.node.destroy_client(cli)
        r = fut.result()
        if not r.success:
            return {"success": False, "error": r.message}, None, None
        resp = dict(json.loads(r.message), success=True)
        t0 = time.time()
        while time.time() - t0 < 10:            # the topics of this call (same stamp)
            with self.lock:
                det, sc = self.det, self.scene
            st = det.header.stamp.sec + det.header.stamp.nanosec * 1e-9 if det else None
            facts = json.loads(sc.data) if sc else None
            if det and abs(st - resp["stamp"]) < 1e-6 and facts and abs(float(facts["stamp"]) - resp["stamp"]) < 1e-6:
                return resp, det, facts
            time.sleep(0.02)
        return resp, None, None


def spin_in_thread(*nodes):
    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor(num_threads=8)
    for n in nodes:
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    return ex


def main():
    import rclpy
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "call", "wait"])
    ap.add_argument("scene", nargs="?", default="table")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--param", action="append", default=[], help="k=v (true/false, ints, floats, strings)")
    ap.add_argument("--timeout", type=float, default=900)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=[sys.argv[0], *ros_args])
    if a.cmd == "run":
        node = make_node(model=a.model)
        from rclpy.executors import MultiThreadedExecutor
        ex = MultiThreadedExecutor(num_threads=8)
        ex.add_node(node)
        try:
            ex.spin()
        except KeyboardInterrupt:
            pass
        return 0
    from rclpy.node import Node
    node = Node(f"perception_client_{os.getpid()}")
    cl = Client(node)
    spin_in_thread(node)
    if a.cmd == "wait":
        ok = cl.wait(a.scene, a.timeout)
        print("perception up" if ok else "perception NOT up", flush=True)
        os._exit(0 if ok else 1)

    def val(v):
        return {"true": True, "false": False}.get(v.lower(), int(v) if v.lstrip("-").isdigit() else
                                                  (float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v))
    params = dict(kv.split("=", 1) for kv in a.param)
    params = {k: val(v) for k, v in params.items()}
    if a.out_dir:
        params["out_dir"] = a.out_dir
    resp, det, facts = cl.perceive(a.scene, a.timeout, **params)
    print(json.dumps(resp), flush=True)
    if det is not None:
        for d in det.detections:
            h = d.results[0]
            p = h.pose.pose.position
            print(f"  {d.id:14s} {h.hypothesis.class_id:10s} score {h.hypothesis.score:.3f} "
                  f"xyz ({p.x:+.3f}, {p.y:+.3f}, {p.z:+.3f})", flush=True)
        print(f"DETECTIONS {len(det.detections)} on /perception/detections, scene facts keys "
              f"{sorted((facts or {}).get('results') or {})}", flush=True)
    os._exit(0 if resp.get("success") and det is not None else 1)


if __name__ == "__main__":
    sys.exit(main())
