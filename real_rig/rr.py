"""Shared settings and docker helpers of the real-rig backends (real_rig/backends.py; both arms).

Everything runs on the LAPTOP. ROS 2 talks to the rig over DDS on the LAN (CycloneDDS, cyclone_lan.xml) from a throwaway
Jazzy container (ROS_IMAGE).

Domain: 27 (R1b run 1, 2026-11-05: the FOLLOWER_ONLY stack publishes /right/joint_states and the arm actions only on 27,
77 is empty; user decision "domain is 27, not 77"). Still a setting (--domain / R1_ROS_DOMAIN_ID); link_check.py probes
27 and 77 and SAYS where the rig is; nothing switches domains silently.

Capture: images do not reach the laptop over DDS on Wi-Fi (colour stops after ~2 s, depth never arrives), so the default
capture backend is "ssh" (rig_capture.py): a throwaway, subscribe-only container on the RIG runs dds_capture.py and the
result is copied back over ssh. "dds" = dds_capture.py in a laptop container (needs a link that carries the images).
Joint states (executor) and trajectory / gripper goals always go laptop <-> rig over DDS.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))                      # repo root
DEFAULT_DATA = os.environ.get("REAL_RIG_DATA", os.path.join(ROOT, "output", "real_rig"))

DOMAIN = int(os.environ.get("R1_ROS_DOMAIN_ID", "27"))
OTHER_DOMAINS = (27, 77)
IFACE = os.environ.get("R1_IFACE", "wlp63s0")
PEER = os.environ.get("R1_PEER", "192.168.20.59")
ROS_IMAGE = os.environ.get("R1_ROS_IMAGE", "suchetan-ros2-mock:jazzy")   # ros:jazzy-ros-base + control_msgs + cyclonedds
CAPTURE = os.environ.get("R1_CAPTURE", "ssh")                        # ssh (rig-side container) | dds (laptop)
RIG_SSH = os.environ.get("R1_RIG_SSH", "clutterbot@100.103.65.90")
SSH_OPTS = os.environ.get("R1_SSH_OPTS", "").split()                 # e.g. -i / UserKnownHostsFile inside a container
RIG_SCRATCH = "/home/clutterbot/suchetan_ws/AutoDemo/r1_capture"     # the only rig path written (and mounted)
RIG_ROS_IMAGE = os.environ.get("R1_RIG_ROS_IMAGE", "ros2-ws:jazzy")  # already on the rig (rclpy, cyclonedds)
SEG_IMAGE = "autodemo-perception:latest"
MOVEIT_IMAGE = "piperx-moveit-jazzy:latest"

# Rig interfaces (right arm only; the left arm is never commanded). SCOPING_REAL_RIG.md: as used on 2026-11-04.
ARM = "right"
JOINT_STATES = "/right/joint_states"
TRAJ_ACTION = "/right/arm_controller/follow_joint_trajectory"
GRIPPER_ACTION = "/right/arm_controller/gripper_cmd"
CAM = "cam_335lg"

# Scene camera extrinsic override (R1: fitted to the table per run starting from these; AprilTag calibration later)
CAM_PITCH, CAM_ROLL = 50.8, 0.3
# scene cloud minus right-arm FK at the wrist (fk_grid.py, 2026-11-04); RealCamera subtracts it from the camera position
CAM_OFFSET = [0.02, -0.02, -0.0025]


class Refuse(Exception):
    """A step that cannot continue safely: the pipeline stops, nothing is sent."""
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def log_run(cmd, log=None, timeout=1800, check=True, env=None):
    """Run a command, tee its output into LOG; raise Refuse(command_failed) if check and rc != 0."""
    shown = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"  $ {shown}"[:240], flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=timeout, text=True, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log:
        with open(log, "w") as f:
            f.write(r.stdout)
    if check and r.returncode != 0:
        raise Refuse("command_failed", f"rc {r.returncode}: {shown[:200]}\n" + "\n".join(r.stdout.strip().splitlines()[-15:]))
    return r.returncode, r.stdout


def ros_docker(name, work, cmd, domain=None, interactive=False, extra=()):
    """docker run argv for a throwaway ROS 2 container on the LAN (host net, Cyclone peer config). WORK is mounted at
    /work (rw), real_rig/ at /rr (ro). --init: Ctrl-C on the laptop reaches the python process (tini forwards it)."""
    d = DOMAIN if domain is None else domain
    return (["docker", "run", "--rm", "--init", "--name", name, "--network", "host", "-u", f"{os.getuid()}:{os.getgid()}",
             "-e", "HOME=/tmp", "-e", f"ROS_DOMAIN_ID={d}", "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
             "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET", "-e", "CYCLONEDDS_URI=file:///rr/cyclone_lan.xml",
             "-e", f"R1_IFACE={IFACE}", "-e", f"R1_PEER={PEER}", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
             "-v", f"{HERE}:/rr:ro", "-v", f"{work}:/work", "-w", "/work"]
            + (["-i"] if interactive else []) + list(extra)
            + [ROS_IMAGE, "bash", "-c", f"source /opt/ros/jazzy/setup.bash; exec {cmd}"])

