"""What a skill runs against: a CameraSource and a RobotExecutor (execution/interfaces.py; sim or real backend,
picked by tools/entry.py), the perception service and one MoveIt-backed executor (execution/table_clean_loop.Loop),
created lazily so a read-only skill (describe_scene) never starts MoveIt. One context per process.

Needs the MoveIt image (piperx-moveit-jazzy) for the action skills; describe_scene needs only the camera, the robot
state and the perception service (numpy + stdlib).
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # repo root


class SkillContext:
    def __init__(self, camera, robot, out_root=None, scene=None):
        """out_root: every call writes its captures / trace under out_root/<NN>_<skill>/. scene: "table" (plate, bowl,
        cup, tub) or "vials" (tubes, rack, dishes; task D): what describe_scene perceives (default $AUTODEMO_SCENE)."""
        self.camera, self.robot = camera, robot
        self.out_root = out_root or os.environ.get("SKILL_OUT", os.path.join(ROOT, "output", "skills"))
        self.scene = scene or os.environ.get("AUTODEMO_SCENE", "table")
        self._loop = None
        self._vials = None

    def robot_time(self):
        return float(self.robot.state()["t"])

    def loop(self):
        """The closed-loop executor of task 7 (MoveIt + planner + perception client)."""
        if self._loop is None:
            from execution.table_clean_loop import Loop
            self._loop = Loop(self.out_root, [], max_iters=10, camera=self.camera, robot=self.robot, node_name="skills")
        return self._loop

    def vial_task(self):
        """Task D executor (MoveIt for both arms + the vial perception client); one per process like loop()."""
        if self._vials is None:
            from execution.vial_task import VialTask
            self._vials = VialTask(self.camera, self.robot, self.out_root, node_name="skills_vials")
        return self._vials

    def call_dir(self, name):
        """Fresh output dir per call; numbered across processes sharing out_root."""
        os.makedirs(self.out_root, exist_ok=True)
        n = 1 + sum(1 for d in os.listdir(self.out_root) if d[:2].isdigit())
        d = os.path.join(self.out_root, f"{n:02d}_{name}")
        os.makedirs(d, exist_ok=True)
        return d

    def say(self, text):
        self.robot.status(f"[skill] {text}")
