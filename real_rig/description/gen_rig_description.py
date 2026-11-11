#!/usr/bin/env python3
"""Build planning/robot_description/ (the sim's and MoveIt's copy of the rig) from the real rig's robot_description + /tf_static.

Inputs
  real_rig/description/rig_snapshot/robot_description.urdf  the rig's URDF (tf_publisher bimanual_rig.urdf = what
                                                        arms_ll's robot_state_publisher publishes)
  real_rig/description/rig_snapshot/tf_static.json           the rig's /tf_static (+ where it came from)
  real_rig/description/measured.yaml                      what neither says: camera height/pitch/roll, tables,
                                                        lightbox walls, start pose, wrist camera seat on our mount
                                                        (sources in the file)
  real_rig/description/real_camera_info.yaml              the cameras' own camera_info (or rig_snapshot/real_camera_info.yaml
                                                        when --live wrote one)
Outputs (deterministic: same inputs -> byte-identical files)
  planning/robot_description/urdf/bimanual_rig.urdf   robot_description with every fixed joint /tf_static has set to /tf_static's
                                           value, <cam>_color frames (depth -> colour from /tf_static), the scene camera
                                           at the measured pose, the lightbox at the measured walls / floor height
  planning/robot_description/cameras.yaml           sim intrinsics = the real camera_info (distortion recorded, not modelled)
  planning/robot_description/rig_geometry.json      derived numbers for the scripts (tables, lightbox, bench, start pose)

  gen_rig_description.py                       regenerate from the snapshot
  gen_rig_description.py --check               exit 1 if the files on disk differ from a fresh generation
  gen_rig_description.py --from-capture META   take /tf_static from a capture's meta_raw.json (real_rig_grab / grab.py)
  gen_rig_description.py --live [--rig HOST]   refresh the snapshot from the running rig over ssh (read-only: one
                                               throwaway --rm container, subscriptions only, real_rig/description/rig_live_dump.py),
                                               then generate. --dry-run prints the ssh command only.
"""
import argparse
import datetime
import json
import math
import os
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from planning import piperx_kin as pk  # noqa: E402

SRC = ROOT / "real_rig" / "description"          # inputs: snapshot, measured.yaml, real_camera_info.yaml
DESC = ROOT / "planning" / "robot_description"   # outputs
SNAP = SRC / "rig_snapshot"
RIG = "clutterbot@100.103.65.90"
CAMS = ("cam_335lg", "cam_305g", "cam_305g_b")
SCENE_CAM = "cam_335lg"
# Not in camera_info / tf: the sim's depth ranges, rates, serials (rig config/boards/BiManualRig.yaml, camera_hal
# cam_hal.yaml, as in the previous cameras.yaml) and which arm a wrist camera rides on (rig URDF mapping).
CAM_STATIC = {"cam_335lg": dict(serial="CP4R84P00023", parent="world", near=0.34, far=6.0, rate=30),
              "cam_305g": dict(serial="CV3N8610017R", parent="left", near=0.04, far=1.0, rate=30),
              "cam_305g_b": dict(serial="CV3N861000SX", parent="right", near=0.04, far=1.0, rate=30)}


def fmt(v):
    v = 0.0 if abs(v) < 5e-12 else v
    return f"{v:.9g}"


def vec(v):
    return " ".join(fmt(x) for x in v)


def T_of(xyz_wxyz):
    x, y, z, qw, qx, qy, qz = xyz_wxyz
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    T[:3, 3] = [x, y, z]
    return T


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def origin_T(j):
    o = j.find("origin")
    if o is None:
        return np.eye(4)
    return pk.tf(pk._vec(o.get("xyz")), pk._vec(o.get("rpy")))


def set_origin(j, T):
    o = j.find("origin")
    if o is None:
        o = ET.SubElement(j, "origin")
    r, p, y = pk.matrix_rpy(T[:3, :3])
    o.set("xyz", vec(T[:3, 3]))
    o.set("rpy", vec((r, p, y)))


def block(link, xyz, size):
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=vec(xyz))
        ET.SubElement(ET.SubElement(el, "geometry"), "box", size=vec(size))


# ------------------------------------------------------------------ snapshot I/O
def snapshot_from_capture(meta_path, snap):
    m = json.load(open(meta_path))
    rel = str(meta_path).split("suchetan_claude_management/autodemo/", 1)[-1]     # session data folder, not in git
    out = {"source": f"capture {rel} (/tf_static as recorded by real_rig_grab.py / grab.py)",
           "recorded_wall": m.get("wall"), "tf_static": sorted(m["tf_static"], key=lambda t: (t["parent"], t["child"]))}
    (snap / "tf_static.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {snap / 'tf_static.json'} ({len(out['tf_static'])} transforms) from {meta_path}")


def live_cmd(rig):
    run = ("timeout 90 docker run --rm -i --name suchetan_simmatch_live --network host -u $(id -u):$(id -g) "
           "-e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e ROS_DOMAIN_ID=27 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp "
           "-e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET --entrypoint bash ros2-ws:jazzy "
           "-c 'source /opt/ros/jazzy/setup.bash; python3 -'")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", rig, run]


def snapshot_live(rig, snap, dry_run=False):
    cmd = live_cmd(rig)
    script = SRC / "rig_live_dump.py"
    print("live:", " ".join(cmd[:-1]), repr(cmd[-1]), "<", script)
    if dry_run:
        return False
    res = subprocess.run(cmd, stdin=open(script), capture_output=True, text=True, timeout=150)
    txt = res.stdout
    if "@@RIG_DUMP_BEGIN@@" not in txt:
        sys.exit(f"live dump failed (rc {res.returncode}):\n{res.stderr[-2000:]}")
    d = json.loads(txt.split("@@RIG_DUMP_BEGIN@@\n", 1)[1].split("\n@@RIG_DUMP_END@@", 1)[0])
    if not d["robot_description"]:
        sys.exit("live dump: no robot_description topic answered (tf_static alone is not enough to rebuild the URDF)")
    descs = sorted(d["robot_description"].items())
    if len({v for _, v in descs}) > 1:
        print("WARNING: robot_description topics differ; using", descs[0][0])
    stamp = datetime.datetime.fromtimestamp(d["wall"], datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    (snap / "robot_description.urdf").write_text(descs[0][1])
    (snap / "tf_static.json").write_text(json.dumps(
        {"source": f"live {rig} {descs[0][0]} + /tf_static at {stamp} (rig_live_dump.py)", "recorded_wall": d["wall"],
         "tf_static": sorted(d["tf_static"], key=lambda t: (t["parent"], t["child"]))}, indent=1) + "\n")
    cams = {}
    for cam in CAMS:
        c, dp = d["camera_info"].get(f"{cam}/color"), d["camera_info"].get(f"{cam}/depth")
        if not (c and dp):
            sys.exit(f"live dump: no camera_info for {cam}")
        cams[cam] = {"color": {"width": c["width"], "height": c["height"], "fx": c["k"][0], "fy": c["k"][4],
                               "cx": c["k"][2], "cy": c["k"][5], "distortion_model": c["distortion_model"],
                               "d": c["d"]},
                     "depth": {"width": dp["width"], "height": dp["height"], "fx": dp["k"][0], "fy": dp["k"][4],
                               "cx": dp["k"][2], "cy": dp["k"][5], "d": 0}}
    (snap / "real_camera_info.yaml").write_text(
        f"# live camera_info from {rig} at {stamp} (gen_rig_description.py --live)\n"
        + yaml.safe_dump({"cameras": cams}, sort_keys=True))
    (snap / "joint_states_live.json").write_text(json.dumps(d["joint_states"], indent=1) + "\n")
    print(f"live snapshot written to {snap}")
    return True


# ------------------------------------------------------------------ generation
def generate(snap=SNAP):
    """Returns {path: text} of every output file."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(snap / "robot_description.urdf", parser)
    root = tree.getroot()
    tfj = json.load(open(snap / "tf_static.json"))
    tfs = {(t["parent"], t["child"]): T_of(t["xyz_wxyz"]) for t in tfj["tf_static"]}
    meas = yaml.safe_load((SRC / "measured.yaml").read_text())
    ci_path = snap / "real_camera_info.yaml"
    if not ci_path.exists():
        ci_path = SRC / "real_camera_info.yaml"
    # the notes: section of real_camera_info.yaml is free text that is not valid YAML: parse the cameras only
    real_ci = yaml.safe_load(ci_path.read_text().split("\nnotes:", 1)[0])["cameras"]
    joints = {j.get("name"): j for j in root.findall("joint")}
    by_pc = {(j.find("parent").get("link"), j.find("child").get("link")): j for j in joints.values()}
    links = {ln.get("name"): ln for ln in root.findall("link")}
    log = []

    # 1) fixed joints: /tf_static wins
    n_tf = 0
    for (p, c), T in sorted(tfs.items()):
        j = by_pc.get((p, c))
        if j is None or j.get("type") != "fixed":
            continue
        T0 = origin_T(j)
        dp = float(np.linalg.norm(T0[:3, 3] - T[:3, 3]))
        dr = pk.rot_err_deg(T0[:3, :3], T[:3, :3])
        if dp > 1e-6 or dr > 1e-4:
            log.append(f"tf_static {p} -> {c}: robot_description differs by {dp * 1000:.2f} mm / {dr:.3f} deg; "
                       f"tf_static used")
        set_origin(j, T)
        n_tf += 1
    log.insert(0, f"{n_tf} fixed joints set from tf_static ({len(log)} differed from robot_description)")
    # 1b) wrist cameras: the real 305g body and optical centre on our mount (measured.yaml wrist_cameras) win over tf_static
    wc = meas["wrist_cameras"]
    for arm in pk.ARMS:
        w = wc[arm]
        cam = w["camera"]
        jl, jd = joints[f"{cam}_link_joint"], joints[f"{cam}_depth_joint"]
        T_old = origin_T(jl) @ origin_T(jd)
        set_origin(jl, pk.tf(w["link_xyz"], w["link_rpy"]))
        Td = origin_T(jd)
        Td[:3, 3] = wc["link_to_depth"]
        set_origin(jd, Td)
        for box in links[f"{cam}_link"].iter("box"):
            box.set("size", vec(wc["body_box"]))
        for m in links[f"{arm}_wrist_camera_mount"].iter("mesh"):
            m.set("filename", m.get("filename").rsplit("/", 1)[0] + "/" + w["mount_mesh"])
        T_new = origin_T(jl) @ origin_T(jd)
        log.append(f"wrist camera {cam}: depth optical frame moved {np.linalg.norm(T_new[:3, 3] - T_old[:3, 3]) * 1000:.2f} mm"
                   f" / {pk.rot_err_deg(T_old[:3, :3], T_new[:3, :3]):.3f} deg vs tf_static (measured.yaml wrist_cameras)")
    # 2) colour optical frames (published by camera_hal, not in the URDF)
    for cam in CAMS:
        T = tfs.get((f"{cam}_depth", f"{cam}_color"))
        if T is None:
            raise SystemExit(f"tf_static has no {cam}_depth -> {cam}_color")
        if f"{cam}_color" not in links:
            ET.SubElement(root, "link", name=f"{cam}_color")
            j = ET.SubElement(root, "joint", name=f"{cam}_color_joint", type="fixed")
            ET.SubElement(j, "parent", link=f"{cam}_depth")
            ET.SubElement(j, "child", link=f"{cam}_color")
            joints[j.get("name")] = j
        set_origin(joints[f"{cam}_color_joint"], T)

    # 3) tables: arm table = the arm mounts' z (tf_static); bowl table (lightbox floor) measured below it
    arm_z = [tfs[("world", f"{a}_world")][2, 3] for a in pk.ARMS]
    if abs(arm_z[0] - arm_z[1]) > 1e-6:
        log.append(f"arm mounts at different heights {arm_z}: arm table = their mean")
    arm_table_z = float(np.mean(arm_z))
    tb = meas["tables"]
    floor_z = arm_table_z - tb["bowl_table_below_arm_table"]

    # 4) scene camera: x, y, yaw from tf_static; height from the lens measurement; pitch/roll from the depth fit
    sc = meas["scene_camera"]
    jc = by_pc[("world", f"{SCENE_CAM}_link")]
    Ttf = origin_T(jc)
    yaw_tf = pk.matrix_rpy(Ttf[:3, :3])[2]
    if abs(yaw_tf) > 1e-6:
        log.append(f"scene camera yaw {math.degrees(yaw_tf):.3f} deg in tf_static: kept (applied before pitch/roll)")
    Rz = pk.rpy_matrix(0, 0, yaw_tf)
    R = rot_x(math.radians(sc["roll_deg"])) @ rot_y(math.radians(sc["pitch_deg"])) @ Rz
    T_link_depth = origin_T(by_pc[(f"{SCENE_CAM}_link", f"{SCENE_CAM}_depth")])
    axis = R @ T_link_depth[:3, :3][:, 2]                   # optical axis (depth z) in the world
    z_lens = arm_table_z + sc["lens_height_above_arm_table"]
    z_opt = z_lens - sc["lens_to_optical"] * axis[2]        # optical centre behind the glass, along the axis
    Tc = np.eye(4)
    Tc[:3, :3] = R
    Tc[:3, 3] = [Ttf[0, 3], Ttf[1, 3], z_opt - (R @ T_link_depth[:3, 3])[2]]
    set_origin(jc, Tc)
    log.append(f"scene camera link: tf_static ({vec(Ttf[:3, 3])}) pitch {math.degrees(pk.matrix_rpy(Ttf[:3, :3])[1]):.2f}"
               f" -> ({vec(np.round(Tc[:3, 3], 5))}) pitch {sc['pitch_deg']} roll {sc['roll_deg']}; optical centre "
               f"{z_opt - floor_z:.4f} m above the bowl table")

    # 5) lightbox: robot_description's depth / height / panel, measured side walls and floor height
    lb = links["lightbox"]
    boxes = [(c.find("origin"), [float(v) for v in c.find("geometry/box").get("size").split()])
             for c in lb.findall("collision")]
    d, t, h = boxes[0][1][0], boxes[0][1][2], boxes[1][1][2]
    T_lb = origin_T(by_pc[("world", "lightbox")])
    yl, yr = meas["lightbox"]["wall_left_inner_y"] - T_lb[1, 3], meas["lightbox"]["wall_right_inner_y"] - T_lb[1, 3]
    fz = floor_z - T_lb[2, 3]
    yc, span = (yl + yr) / 2, yl - yr + 2 * t
    for el in list(lb):
        if el.tag in ("visual", "collision"):
            lb.remove(el)
    block(lb, (0, yc, fz - t / 2), (d, span, t))                       # floor (top = the bowl table)
    block(lb, (0, yl + t / 2, fz + h / 2), (d, t, h))                  # left wall (+y)
    block(lb, (0, yr - t / 2, fz + h / 2), (d, t, h))                  # right wall (-y)
    block(lb, ((d - t) / 2, yc, fz + h / 2), (t, span, h))             # back
    block(lb, (0, yc, fz + h - t / 2), (d, span, t))                   # roof

    # 6) desk-tag calibration (measured.yaml calibration): wins over everything above. Tables stay on tf_static's mounts.
    cal = meas.get("calibration") or {}
    if "scene_camera_link" in cal:
        Tc = pk.tf(cal["scene_camera_link"]["xyz"], cal["scene_camera_link"]["rpy"])
        set_origin(jc, Tc)
        z_opt = (Tc @ T_link_depth)[2, 3]
        log.append(f"calibration: scene camera link ({vec(np.round(Tc[:3, 3], 5))}) rpy deg "
                   f"({vec(np.round(np.degrees(pk.matrix_rpy(Tc[:3, :3])), 3))})")
    for arm, b in cal.get("arm_base", {}).items():
        set_origin(by_pc[("world", f"{arm}_world")], pk.tf(b["xyz"], b["rpy"]))
        log.append(f"calibration: {arm} base ({vec(b['xyz'])}) rpy ({vec(b['rpy'])})")
    for arm, offs in cal.get("joint_offsets", {}).items():
        for i, off in enumerate(offs, 1):
            if off:
                j = joints[f"{arm}_joint{i}"]
                set_origin(j, origin_T(j) @ pk.axis_angle(pk._vec(j.find("axis").get("xyz")), off))
        log.append(f"calibration: {arm} joint zero offsets (rad) {vec(offs)} in the joint origins")
    for arm, w in cal.get("wrist_camera_link", {}).items():
        set_origin(joints[f"{wc[arm]['camera']}_link_joint"], pk.tf(w["xyz"], w["rpy"]))
        log.append(f"calibration: {wc[arm]['camera']} link ({vec(w['xyz'])}) rpy ({vec(w['rpy'])})")
    for arm, dx in cal.get("tcp_offset", {}).items():
        j = joints[f"{arm}_tcp_joint"]
        T = origin_T(j)
        T[:3, 3] += dx
        set_origin(j, T)
        log.append(f"calibration: {arm} tcp moved ({vec(dx)}) in gripper_base")

    root.insert(0, ET.Comment(
        "\n  GENERATED by real_rig/description/gen_rig_description.py (do not edit): the rig's robot_description "
        f"(rig_snapshot/robot_description.urdf)\n  with /tf_static ({tfj['source']}),\n  colour optical frames, "
        "and real_rig/description/measured.yaml (scene camera pose, wrist cameras on our mount, lightbox walls, floor height,\n"
        "  desk-tag calibration: left base, joint zero offsets, cameras, left tcp).\n"))
    ET.indent(tree, "  ")
    urdf = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"

    # 6) cameras.yaml
    cams = {}
    for cam in CAMS:
        r, s = real_ci[cam], CAM_STATIC[cam]
        Tdc = tfs[(f"{cam}_depth", f"{cam}_color")]
        cams[cam] = {
            "serial": s["serial"], "parent": s["parent"], "rate": s["rate"],
            "color": {k: r["color"][k] for k in ("width", "height", "fx", "fy", "cx", "cy")}
            | {"distortion_model": r["color"].get("distortion_model", "none"), "d": r["color"].get("d", 0),
               "source": "real camera_info"},
            "depth": {k: r["depth"][k] for k in ("width", "height", "fx", "fy", "cx", "cy")}
            | {"near": s["near"], "far": s["far"], "source": "real camera_info"},
            "depth_to_color": {"xyz": [round(float(v), 6) for v in Tdc[:3, 3]],
                               "source": "tf_static (sim: the colour sensor sits on <cam>_color)"}}
    cam_yaml = ("# GENERATED by real_rig/description/gen_rig_description.py (do not edit). Sim camera intrinsics = the real rig's\n"
                f"# camera_info ({ci_path.relative_to(ROOT)}); poses: urdf/bimanual_rig.urdf (<cam>_depth for depth,\n"
                "# <cam>_color for colour + segmentation). Distortion is recorded but NOT modelled in the sim (gz pinhole).\n"
                + yaml.safe_dump({"cameras": cams}, sort_keys=False, default_flow_style=None, width=120))

    # 7) rig_geometry.json: what the scripts need without parsing the URDF
    x_front = T_lb[0, 3] - d / 2
    tables_xy = meas["tables"]["arm_table_size"]
    geo = {
        "generated_by": "real_rig/description/gen_rig_description.py",
        "sources": {"robot_description": "rig_snapshot/robot_description.urdf", "tf_static": tfj["source"],
                    "measured": "measured.yaml", "camera_info": str(ci_path.relative_to(SRC))},
        "arm_table_z": round(arm_table_z, 6),
        "bowl_table_z": round(floor_z, 6),
        "lightbox_inner": {"x": [round(x_front, 6), round(T_lb[0, 3] + d / 2 - t, 6)],
                           "y": [meas["lightbox"]["wall_right_inner_y"], meas["lightbox"]["wall_left_inner_y"]],
                           "z": [round(floor_z, 6), round(floor_z + h - t, 6)]},
        "bench": {"xyz": [round(meas["tables"]["arm_table_x_front"] - tables_xy[0] / 2, 6), 0.0,
                          round(arm_table_z - 0.015, 6)],
                  "size": [tables_xy[0], tables_xy[1], 0.03],
                  "note": "the arm table, top at arm_table_z (thickness 3 cm, x/y size assumed)"},
        "arm_base": {a: [round(float(v), 6) for v in origin_T(by_pc[("world", f"{a}_world")])[:3, 3]] for a in pk.ARMS},
        "start_pose": {a: meas["start_pose"][a] for a in pk.ARMS},
        "arms_ll_home": meas["start_pose"]["arms_ll_home"],
        "scene_camera": {"link_xyz": [round(float(v), 6) for v in Tc[:3, 3]],
                         "pitch_deg": round(math.degrees(pk.matrix_rpy(Tc[:3, :3])[1]), 3),
                         "roll_deg": round(math.degrees(pk.matrix_rpy(Tc[:3, :3])[0]), 3),
                         "optical_above_bowl_table": round(z_opt - floor_z, 6),
                         "residual_cam_minus_arm": sc["residual_cam_minus_arm"]},
        "gripper": meas["gripper"],
        "log": log,
    }
    return {DESC / "urdf" / "bimanual_rig.urdf": urdf, DESC / "cameras.yaml": cam_yaml,
            DESC / "rig_geometry.json": json.dumps(geo, indent=1) + "\n"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=str(SNAP))
    ap.add_argument("--from-capture", metavar="META_RAW_JSON")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--rig", default=RIG)
    ap.add_argument("--dry-run", action="store_true", help="--live: print the ssh command, change nothing")
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    a = ap.parse_args()
    snap = pathlib.Path(a.snapshot)
    snap.mkdir(parents=True, exist_ok=True)
    if a.from_capture:
        snapshot_from_capture(a.from_capture, snap)
    if a.live and not snapshot_live(a.rig, snap, a.dry_run):
        return 0
    files = generate(snap)
    if a.check:
        bad = [p for p, txt in files.items() if not p.exists() or p.read_text() != txt]
        for p in bad:
            print("DIFFERS:", p.relative_to(ROOT))
        print("check:", "OK (outputs reproduce byte-identically)" if not bad else f"{len(bad)} file(s) differ")
        return 1 if bad else 0
    for p, txt in files.items():
        p.write_text(txt)
        print("wrote", p.relative_to(ROOT))
    for line in json.loads(files[DESC / "rig_geometry.json"])["log"]:
        print("  ", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
