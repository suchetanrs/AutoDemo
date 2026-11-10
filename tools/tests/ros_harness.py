"""Perception tests through ROS 2 (pose image): a fixture is played on the rig's topics by system_tests/fixture_pub.py
(subprocess), perception grabs it from there (perception/ros_capture.py) and is driven by its ROS interface
(/perception/perceive/<scene> -> /perception/detections + /perception/scene, perception/node.py). The node runs in THIS
process (one segmenter load shared with the tests) on a private ROS_DOMAIN_ID ($PERCEPTION_TEST_DOMAIN, default 91), so a
running sim / other stack is never seen.

  h = harness()                        # one per process
  with h.play(fixture_dir):
      frames = h.grab(depth=False)     # ROS grab only (seg_test)
      resp, det, facts = h.perceive("table", out_dir=...)
"""
import contextlib
import functools
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Harness:
    def __init__(self):
        os.environ["ROS_DOMAIN_ID"] = os.environ.get("PERCEPTION_TEST_DOMAIN", "91")
        import rclpy
        from rclpy.node import Node
        from perception import node as pnode
        from perception.ros_capture import RosCamera
        rclpy.init()
        self.client_node = Node("perception_test_client")
        self.camera = RosCamera(self.client_node)
        self.client = pnode.Client(self.client_node)
        self.ex = pnode.spin_in_thread(self.client_node)
        self.node = None

    def _ensure_node(self):
        if self.node is None:
            from perception import node as pnode
            from perception.segmentation.segmenter import make_segmenter
            self.node = pnode.make_node(seg=make_segmenter())
            self.ex.add_node(self.node)
            if not self.client.wait("table", 120):
                raise RuntimeError("perception node services not up")

    @contextlib.contextmanager
    def play(self, fixture, rate=5.0):
        p = subprocess.Popen([sys.executable, "-m", "system_tests.fixture_pub", fixture, "--rate", str(rate)], cwd=ROOT,
                             env=dict(os.environ, PYTHONPATH=ROOT))
        try:
            time.sleep(0.5)
            yield p
        finally:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()

    def grab(self, cams=None, depth=True, timeout=60):
        return self.camera.grab(cams, depth=depth, timeout=timeout)

    def perceive(self, scene, **params):
        self._ensure_node()
        params.setdefault("cams", "")
        params.setdefault("pose_cams", "")
        params.setdefault("zoom", False)
        return self.client.perceive(scene, **params)


@functools.lru_cache(maxsize=1)
def harness():
    return Harness()


def detections(det):
    """Detection3DArray -> {instance key: (class_id, score, 4x4 world pose)}."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    out = {}
    for d in det.detections:
        p = d.results[0].pose.pose
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]).as_matrix()
        T[:3, 3] = p.position.x, p.position.y, p.position.z
        out[d.id] = (d.results[0].hypothesis.class_id, d.results[0].hypothesis.score, T)
    return out
