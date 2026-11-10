"""The pipeline's only view of the hardware. execution/, tasks/ and planning/ use these two interfaces and never
import a backend: simulation/backends.py (the sim's rig interface over ROS 2) or real_rig/backends.py (rig over DDS) is picked
at the entry point (tools/entry.py --backend sim|real).
"""
from abc import ABC, abstractmethod


class CameraSource(ABC):
    @abstractmethod
    def capture(self, out_dir):
        """One synchronized capture of every camera into out_dir, in the perception capture format
        (perception/capture_io.py: <cam>/{color.png, depth.npy, camera_info.json with K, T_world_optical,
        T_color_depth}, meta.json). Returns out_dir; raises on failure."""


class RobotExecutor(ABC):
    """Both arms' state and motion. A state is {"t": robot clock [s] (sim time in sim),
    "arms": {arm: {"q": [6 joints], "grip": jaw opening [m], "fingers": [2]}}}."""

    @abstractmethod
    def state(self, timeout=10.0):
        """The next fresh state (TimeoutError if none arrives)."""

    @abstractmethod
    def wait(self, pred=lambda st: True, timeout=10.0):
        """Block until a new state satisfies pred; returns it (TimeoutError otherwise)."""

    @abstractmethod
    def sleep(self, dt):
        """Let dt seconds of robot time pass."""

    @abstractmethod
    def execute(self, names, t, q, qd=None, settle_tol=0.01, settle_timeout=3.0, record=False):
        """Play one joint trajectory (MoveIt's, time-parameterised by MoveIt) unchanged (names: e.g. right_joint1..6,
        t: (N,) s from start, q: (N, len(names)), qd: its velocities) and wait for its end + settling. Returns {final_q, final_joint_err, exec_wall_s, traj_duration_s, q_end,
        history (states during the move if record, else [])}. Raises on a refused / failed trajectory."""

    @abstractmethod
    def gripper(self, arm, width, speed=None, effort=None):
        """Command a jaw opening [m] (returns at once; watch state()["arms"][arm]["grip"]); speed [m/s]: jaw speed,
        effort [N]: squeeze force per finger, where the backend supports them (None = the gripper's own)."""

    def add_listener(self, cb):
        """cb(state) on every new state (optional)."""
        raise NotImplementedError

    def status(self, text):
        """Progress line for whoever monitors the run (sim: the scorer's status topic)."""
        print(text, flush=True)

