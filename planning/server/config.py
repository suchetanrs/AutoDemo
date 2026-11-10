"""MoveIt 2 configuration for the bimanual PiperX rig, built in Python (no ament package).

Source of truth: ../robot_description/urdf/bimanual_rig.urdf (the rig's calibrated URDF, also used to generate the
Gazebo world) + ../config/ (SRDF, kinematics, limits, planners, profiles). robot_urdf() rewrites it for MoveIt:
  - package://tf_publisher/ mesh URIs -> file:// paths (piperx_kin.mesh_path: ThirdParty/agx_arm_urdf for the
    PiperX meshes, robot_description/meshes/ for the rest; no ament package needed);
  - adds the bench (the arm table the arms stand on: robot_description/rig_geometry.json, not in the rig URDF) as a
    fixed "bench" link.
moveit_config(profile) returns the parameter dict for moveit.planning.MoveItPy (planning/server/motion.py): the profile (config/profiles.yaml)
sets the joint-limit margin (narrowed position bounds) and the joint velocity limit.
"""
import json
import os
import pathlib
import xml.etree.ElementTree as ET

import yaml

from planning.piperx_kin import mesh_path

MOVEIT_DIR = pathlib.Path(__file__).resolve().parent.parent     # planning/
DESC = MOVEIT_DIR / "robot_description"
URDF = pathlib.Path(os.environ.get("PIPERX_URDF", DESC / "urdf" / "bimanual_rig.urdf"))
CONFIG = MOVEIT_DIR / "config"
SRDF = CONFIG / "piperx_rig.srdf"

ARMS = ("left", "right")
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
HOME = [-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405]   # arms_ll.yaml (SRDF state "home" of each arm)
BENCH = {k: tuple(v) for k, v in json.loads((DESC / "rig_geometry.json").read_text())["bench"].items() if k != "note"}
PROFILES = yaml.safe_load((CONFIG / "profiles.yaml").read_text())
# links padded 0 instead of default_robot_padding: the fingers touch what they grasp right above the table, and the
# lightbox (a robot link here) is the table under them
UNPADDED_LINKS = ["lightbox"] + [f"{a}_{l}" for a in ARMS for l in ("gripper_link1", "gripper_link2")]


def named_states(srdf=SRDF):
    """{group: {state name: {joint: value}}} of the SRDF's group_states (home, open, closed, ...)."""
    out = {}
    for gs in ET.parse(srdf).getroot().iter("group_state"):
        out.setdefault(gs.get("group"), {})[gs.get("name")] = {j.get("name"): float(j.get("value")) for j in gs.iter("joint")}
    return out


def profile_name(profile=None):
    return profile or os.environ.get("PIPERX_PROFILE", "sim")


def robot_urdf(urdf=URDF):
    root = ET.parse(urdf).getroot()
    for m in root.iter("mesh"):
        fn = m.get("filename", "")
        if fn.startswith("package://tf_publisher/"):
            m.set("filename", "file://" + mesh_path(fn))
    bench = ET.SubElement(root, "link", name="bench")
    for tag in ("visual", "collision"):
        el = ET.SubElement(bench, tag)
        ET.SubElement(el, "origin", xyz="0 0 0")
        g = ET.SubElement(ET.SubElement(el, "geometry"), "box")
        g.set("size", " ".join(map(str, BENCH["size"])))
    j = ET.SubElement(root, "joint", name="bench_joint", type="fixed")
    ET.SubElement(j, "parent", link="world")
    ET.SubElement(j, "child", link="bench")
    ET.SubElement(j, "origin", xyz=" ".join(map(str, BENCH["xyz"])), rpy="0 0 0")
    return ET.tostring(root, encoding="unicode")


def urdf_limits(urdf=URDF):
    """{joint: (lower, upper)} of the arm joints."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None and any(j.get("name") == f"{a}_{n}" for a in ARMS for n in ARM_JOINTS):
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


def _yaml(name):
    with open(CONFIG / name) as f:
        return yaml.safe_load(f)


def planning_limits(profile=None):
    """robot_description_planning: joint_limits.yaml + Pilz Cartesian limits, with the profile's position margin and
    velocity limit on every arm joint, and the per-link padding."""
    prof = PROFILES[profile_name(profile)]
    lim = _yaml("joint_limits.yaml")
    m = float(prof["joint_limit_margin"])
    k = float(prof.get("speed", 1.0))          # sim-only time scale: joint + Cartesian velocity and acceleration x k
    for name, (lo, hi) in urdf_limits().items():
        jl = lim["joint_limits"][name]
        jl.update(has_position_limits=True, min_position=lo + m, max_position=hi - m,
                  max_velocity=min(k * float(jl["max_velocity"]), float(prof["max_joint_velocity"])),
                  max_acceleration=k * float(jl["max_acceleration"]))
    lim["default_robot_link_padding"] = {link: 0.0 for link in UNPADDED_LINKS}
    cart = _yaml("pilz_cartesian_limits.yaml")
    cart["cartesian_limits"] = {n: k * float(v) for n, v in cart["cartesian_limits"].items()}
    return {**lim, **cart}


def moveit_config(srdf=SRDF, profile=None):
    kin = _yaml("kinematics.yaml")
    if os.environ.get("PIPERX_IK") == "kdl":
        kin = {g: {"kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                   "kinematics_solver_search_resolution": 0.005,
                   "kinematics_solver_timeout": kin[g]["kinematics_solver_timeout"]} for g in kin}
    cfg = {
        "robot_description": robot_urdf(),
        "robot_description_semantic": pathlib.Path(srdf).read_text(),
        "robot_description_kinematics": kin,
        "robot_description_planning": planning_limits(profile),
        "planning_pipelines": {"pipeline_names": ["ompl", "pilz_industrial_motion_planner"]},
        "ompl": _yaml("ompl_planning.yaml"),
        "pilz_industrial_motion_planner": _yaml("pilz_planning.yaml"),
        "use_sim_time": False,
    }
    cfg.update(_yaml("moveit_py.yaml"))
    # MoveItPy dumps this to a params file: shared (YAML-anchored) dicts would become
    # aliases, which rcl refuses ("Will not support aliasing")
    return json.loads(json.dumps(cfg))
