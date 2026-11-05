"""What a skill runs against: the UDP bridge to the sim (or, later, the rig), the perception service and
one MoveIt-backed executor (scripts/table_clean_loop.Loop), all created lazily so a read-only skill
(describe_scene) never starts MoveIt. One context per process (the bridge client binds the state port).

Needs the MoveIt image (piperx-moveit-jazzy) for the action skills; describe_scene needs only the bridge
and the perception service (numpy + stdlib).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # gz_mujoco_demo
for _p in (os.path.join(ROOT, "scripts"), os.path.join(ROOT, "moveit"), os.path.join(ROOT, "perception")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class SkillContext:
    def __init__(self, out_root=None, unpause=True, state_timeout=600.0):
        """out_root: every call writes its captures / trace under out_root/<NN>_<skill>/.
        unpause: if the (paused) world sends no state within a few seconds, unpause it through the bridge
        (an interactive `./run.sh skill-sim`); False where another process owns the start (sim_test.py
        starts the MP4 first, `./run.sh skill-test`)."""
        self.out_root = out_root or os.environ.get("SKILL_OUT", os.path.join(ROOT, "output", "skills"))
        self.unpause = unpause
        self.state_timeout = state_timeout
        self._bridge = None
        self._loop = None

    def bridge(self):
        if self._bridge is None:
            from piperx_moveit.api import BridgeClient
            b = BridgeClient()
            try:
                b.wait(timeout=5.0)
            except TimeoutError:
                if self.unpause:
                    b.send({"cmd": "unpause"})
                b.wait(timeout=self.state_timeout)
            self._bridge = b
        return self._bridge

    def sim_time(self):
        return float(self.bridge().wait()["t"])

    def loop(self):
        """The closed-loop executor of task 7 (MoveIt + planner + perception client)."""
        if self._loop is None:
            from table_clean_loop import Loop
            self._loop = Loop(self.out_root, [], max_iters=10, bridge=self.bridge(), node_name="skills")
        return self._loop

    def call_dir(self, name):
        """Fresh output dir per call; numbered across processes sharing out_root."""
        os.makedirs(self.out_root, exist_ok=True)
        n = 1 + sum(1 for d in os.listdir(self.out_root) if d[:2].isdigit())
        d = os.path.join(self.out_root, f"{n:02d}_{name}")
        os.makedirs(d, exist_ok=True)
        return d

    def say(self, text):
        print(f"[skill] {text}", flush=True)
        try:
            self.bridge().send({"cmd": "status", "text": f"[skill] {text}"[:8000]})
        except Exception:  # noqa: BLE001 - status lines are best effort
            pass
