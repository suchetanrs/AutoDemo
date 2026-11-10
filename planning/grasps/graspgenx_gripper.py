"""Write a GraspGen-X gripper description (assets/x_grippers/<name>/) for a ParallelGripper, headless.

Reproduces what GraspGen-X's browser wizard (scripts/gripper_config_wizard.py @ 44eb1d7) saves, by script:
  step 1 align: base_rotation = the rotation that turns the gripper base frame into our TCP orientation
         (+Z approach, +X jaw opening), origin kept at the gripper base link (GraspGen-X grasp poses are poses of this frame)
  step 2 open: each finger at max_width/2 (real PiperX 69.8 mm), close: 0
  step 3 open sweep box (--box pad, default): x = the jaw gap at open, y/z = the finger contact face (the flat inner pad,
         planning/piperx_kin finger_pad); --box finger = the wizard's untouched initial guess (union of the finger bboxes)
  step 4 half-open box: the open box with extent_x halved, same offset (the wizard's initial guess; exact here: the pads
         only move along x)
  step 6 save: fingertip = [0, 0, tip] (the real fingertip, as GraspGen-X's make_sweep_volume_gripper_info and its YAM
         exporter do; the wizard itself writes the box centre), standoff = [0, extent_z/2] (wizard), symmetric, parallel_2f,
         bbox of the open gripper, plus gripper.urdf + meshes/, vis_mesh.obj, coll_mesh.obj, points.json
         (cpp_runtime/tools/export_yam_gripper_asset.py does the same for its YAM gripper).
Extra key "autodemo" (ignored by GraspGen-X): T_canonical_tcp, to convert its grasp poses to our TCP.

  python3 -m planning.grasps.graspgenx_gripper --out ~/g1/assets/x_grippers/piperx       (needs trimesh)
"""
import argparse
import copy
import json
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from planning import piperx_kin as pk
from planning.grasps.gripper import ParallelGripper


def sweep_box(g, width, rule):
    """(extents, offset) of the inner sweep box in the TCP frame with the jaws `width` apart."""
    if rule == "pad":
        yz = g.pad["tris"].reshape(-1, 2)
        lo = np.array([-width / 2, yz[:, 0].min(), yz[:, 1].min()])
        hi = np.array([width / 2, yz[:, 0].max(), yz[:, 1].max()])
    else:   # the wizard's estimate_inner_sweep_volume: union of the finger bboxes, x between the inner faces
        M = g.meshes(width)
        bb = [(M[f][0].min(0), M[f][0].max(0)) for f in g.fingers]
        bb.sort(key=lambda b: (b[0][0] + b[1][0]))
        lo, hi = np.min([b[0] for b in bb], 0), np.max([b[1] for b in bb], 0)
        lo[0], hi[0] = bb[0][1][0], bb[-1][0][0]
    return (hi - lo), (hi + lo) / 2


def gripper_urdf(g, out):
    """Standalone URDF of the gripper (base + 2 fingers as independent prismatic joints, mimic dropped) + meshes/."""
    robot = ET.Element("robot", {"name": g.name})
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    for ln, uri in g.mesh_files().items():
        el = copy.deepcopy(g.rig.links[ln])
        el.set("name", ln[len(g.prefix):])
        for m in el.iter("mesh"):
            m.set("filename", "meshes/" + os.path.basename(uri))
        shutil.copyfile(os.path.join(pk.DESC, "meshes", uri), os.path.join(out, "meshes", os.path.basename(uri)))
        robot.append(el)
    names = {}
    for f in g.fingers:
        j = g.rig.child_joint[f]
        src = ET.parse(g.rig.path).getroot().find(f"joint[@name='{j['name']}']")
        el = copy.deepcopy(src)
        el.set("name", j["name"][len(g.prefix):])
        names[f] = el.get("name")
        el.find("parent").set("link", g.base[len(g.prefix):])
        el.find("child").set("link", f[len(g.prefix):])
        for m in el.findall("mimic"):
            el.remove(m)
        robot.append(el)
    ET.SubElement(robot, "link", {"name": "tcp"})
    jt = ET.SubElement(robot, "joint", {"name": "tcp_joint", "type": "fixed"})
    T = g.T_base_tcp
    ET.SubElement(jt, "origin", {"xyz": " ".join(f"{v:.6g}" for v in T[:3, 3]),
                                 "rpy": " ".join(f"{v:.8g}" for v in pk.matrix_rpy(T[:3, :3]))})
    ET.SubElement(jt, "parent", {"link": g.base[len(g.prefix):]})
    ET.SubElement(jt, "child", {"link": "tcp"})
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(os.path.join(out, "gripper.urdf"), encoding="utf-8", xml_declaration=True)
    return names


def finger_joint_values(g, width, names):
    """{standalone joint: value} for the jaws `width` apart (the rig's mimic multipliers)."""
    q = g.rig.joint_values({g.width_joint: width})
    return {names[f]: float(q[g.rig.child_joint[f]["name"]]) for f in g.fingers}


def merged(g, width, T):
    ms = []
    for V, F in g.meshes(width).values():
        m = trimesh.Trimesh(V @ T[:3, :3].T + T[:3, 3], F, process=True)
        ms.append(m)
    return trimesh.util.concatenate(ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="gripper dir to write (<assets>/x_grippers/<name>)")
    ap.add_argument("--box", choices=("pad", "finger"), default="pad")
    ap.add_argument("--max_width", type=float, default=None, help="open jaw gap [m] (default: the gripper's, 69.8 mm)")
    ap.add_argument("--points", type=int, default=10500, help="surface samples per state in points.json")
    a = ap.parse_args()
    g = ParallelGripper()
    w = a.max_width or g.max_width
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    names = gripper_urdf(g, out)
    # canonical frame: TCP orientation, origin at the gripper base -> T_canonical_tcp is a pure z offset
    R = np.eye(4)
    R[:3, :3] = g.T_base_tcp[:3, :3].T                          # base -> canonical (= TCP axes)
    R = np.round(R, 9) + 0.0
    T_ct = np.round(R @ g.T_base_tcp, 9) + 0.0                  # TCP pose in the canonical frame
    ext, off = sweep_box(g, w, a.box)
    ext, off = np.round(ext, 6) + 0.0, np.round(off, 6) + 0.0
    ext2 = ext * np.array([0.5, 1.0, 1.0])
    to_c = lambda p: (T_ct @ np.append(p, 1.0))[:3]
    open_mesh = merged(g, w, T_ct)
    cfg = {
        "open": finger_joint_values(g, w, names),
        "close": finger_joint_values(g, 0.0, names),
        "fingertip": [0.0, 0.0, round(float(to_c([0, 0, g.fingertip_z])[2]), 6)],
        "sweep_volume": {"extents": ext.tolist(), "offset": to_c(off).tolist(),
                         "extents2": ext2.tolist(), "offset2": to_c(off).tolist()},
        "links": [ln[len(g.prefix):] for ln in g.links],
        "standoff": [0.0, float(ext[2] / 2)],
        "symmetric": True,
        "type": "parallel_2f",
        "bbox": np.round(open_mesh.bounds, 6).tolist(),
        "base_rotation": R.tolist(),
        "autodemo": {"T_canonical_tcp": T_ct.tolist(), "max_width": w, "box_rule": a.box,
                     "source": "planning/grasps/graspgenx_gripper.py from planning/robot_description/urdf/bimanual_rig.urdf "
                               f"({g.base}, {', '.join(g.fingers)}, {g.tcp})"},
    }
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    open_mesh.export(os.path.join(out, "vis_mesh.obj"))
    open_mesh.export(os.path.join(out, "coll_mesh.obj"))
    rng = np.random.default_rng(0)
    pts = {"open": trimesh.sample.sample_surface(open_mesh, a.points, seed=rng)[0].tolist(),
           "close": trimesh.sample.sample_surface(merged(g, 0.0, T_ct), a.points, seed=rng)[0].tolist()}
    json.dump(pts, open(os.path.join(out, "points.json"), "w"))
    print(json.dumps({k: v for k, v in cfg.items() if k not in ("links",)}, indent=1))


if __name__ == "__main__":
    main()
