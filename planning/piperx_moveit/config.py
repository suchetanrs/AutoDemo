"""MoveIt 2 configuration for the bimanual PiperX rig, built in Python (no ament package).

Source of truth: ../robot_description/urdf/bimanual_rig.urdf (the rig's calibrated
URDF, also used to generate the Gazebo world) + ../config/ (SRDF, kinematics, limits,
planners). robot_urdf() rewrites it for MoveIt:
  - package://tf_publisher/ mesh URIs -> file:// paths into robot_description/ (no ament
    package needed);
  - adds the bench (the arm table the arms stand on: robot_description/rig_geometry.json, as in the
    sim world, not in the rig URDF) as a fixed "bench" link, so plans avoid it like in the sim;
  - pads the lightbox walls/back/roof inward by WALL_PAD (the sim collides convex
    hulls, which are a bit fatter than the meshes MoveIt checks). Floor unpadded so
    grasps near the table stay possible.
moveit_config() returns the parameter dict for moveit.planning.MoveItPy.
"""
import json
import os
import pathlib
import xml.etree.ElementTree as ET

import yaml

MOVEIT_DIR = pathlib.Path(__file__).resolve().parent.parent     # planning/
DESC = MOVEIT_DIR / "robot_description"
URDF = pathlib.Path(os.environ.get("PIPERX_URDF", DESC / "urdf" / "bimanual_rig.urdf"))
CONFIG = MOVEIT_DIR / "config"
SRDF = CONFIG / "piperx_rig.srdf"

ARMS = ("left", "right")
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
HOME = [-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405]   # arms_ll.yaml
WALL_PAD = 0.01
# bench (arm table) under the arms: the same box as simulation/rig/gen_piperx_rig.py (world frame, generated)
BENCH = {k: tuple(v) for k, v in json.loads((DESC / "rig_geometry.json").read_text())["bench"].items() if k != "note"}


def robot_urdf(urdf=URDF, wall_pad=WALL_PAD):
    root = ET.parse(urdf).getroot()
    for m in root.iter("mesh"):
        fn = m.get("filename", "")
        if fn.startswith("package://tf_publisher/"):
            m.set("filename", "file://" + str(DESC / fn[len("package://tf_publisher/"):]))
    for link in root.findall("link"):
        if link.get("name") != "lightbox":
            continue
        for k, col in enumerate(link.findall("collision")):
            if k == 0:          # floor
                continue
            box = col.find("geometry/box")
            size = [float(v) for v in box.get("size").split()]
            i = size.index(min(size))
            size[i] += 2 * wall_pad
            box.set("size", " ".join(f"{v:g}" for v in size))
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


def _yaml(name):
    with open(CONFIG / name) as f:
        return yaml.safe_load(f)


def write_urdf(path):
    with open(path, "w") as f:
        f.write(robot_urdf())
    return path


def moveit_config(srdf=SRDF):
    ompl = _yaml("ompl_planning.yaml")
    pilz = _yaml("pilz_planning.yaml")
    cfg = {
        "robot_description": robot_urdf(),
        "robot_description_semantic": pathlib.Path(srdf).read_text(),
        "robot_description_kinematics": _yaml("kinematics.yaml"),
        "robot_description_planning": {**_yaml("joint_limits.yaml"), **_yaml("pilz_cartesian_limits.yaml")},
        "planning_pipelines": {"pipeline_names": ["ompl", "pilz_industrial_motion_planner"]},
        "ompl": ompl,
        "pilz_industrial_motion_planner": pilz,
        "use_sim_time": False,
    }
    cfg.update(_yaml("moveit_py.yaml"))
    # MoveItPy dumps this to a params file: shared (YAML-anchored) dicts would become
    # aliases, which rcl refuses ("Will not support aliasing")
    return json.loads(json.dumps(cfg))
