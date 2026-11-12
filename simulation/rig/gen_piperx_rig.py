#!/usr/bin/env python3
"""Generate the bimanual PiperX rig for Gazebo + MuJoCo from the rig's own URDF.

Source of truth: planning/robot_description/, built by real_rig/description/gen_rig_description.py from the rig's
robot_description + /tf_static + measured.yaml: urdf/bimanual_rig.urdf, cameras.yaml (the real
camera_info), rig_geometry.json (tables, lightbox, bench); meshes/bimanual_rig/. PiperX meshes: ThirdParty/agx_arm_urdf (MIT).

Writes into $SIM_GEN_DIR (default /tmp/autodemo_sim: a temp folder inside the sim container, regenerated at every
launch by simulation/launch_sim.sh, never in the repo tree):
  models/piperx_rig/   model.sdf (both arms, wrist cameras), meshes/, model.config
  worlds/piperx_rig.sdf  lightbox + stands + bench, scene camera (colour, depth,
                         segmentation), the arms, controller system
CoACD collision pieces are cached in $SIM_CACHE_DIR (default $SIM_GEN_DIR/.piperx_collision_cache; run.sh mounts a
host cache there).

What the conversion does:
- links welded by fixed joints are merged into one body (flange, gripper_base,
  camera mount and wrist camera all ride on <arm>_link6); inertia is combined;
  URDF frames that disappear are kept as SDF <frame>s (<arm>_tcp, <arm>_gripper_base,
  camera frames);
- the gripper's mimic joint (<arm>_gripper, 0..0.1 m) is dropped: its two fingers
  (<arm>_gripper_joint1/2, +-0.05 m) are force-controlled by piperx_rig_system.py;
- collisions: convex pieces of each STL (hull, or CoACD for non-convex links),
  each piece in its own .obj, per arm (gz-physics#1162); arm links do not collide
  with each other (category 2, collide with 1), only with the world;
- revolute <effort> unset (-1): a saturating servo limit-cycles in the plugin;
- cameras: gz sensors on the URDF's optical frames: depth on <camera>_depth, colour and the
  scorer-only segmentation on <camera>_color (the rig's depth -> colour extrinsic, 23.7 mm on the
  335Lg); intrinsics from cameras.yaml (fx, fy, cx, cy via <lens><intrinsics>, matching
  horizontal_fov). Depth range = the camera's min/max depth. Distortion is not modelled.

Not in the URDF: the arm table (bench) the arms and the scene camera stand on (rig_geometry.json:
top at the arm mounts' z, 5 mm above the lightbox floor; its x/y size is a guess) and the front
rail (visual only); materials/colours; light placement.

Scenes (--scene):
  rig          worlds/piperx_rig.sdf, no objects (task 2)
  table_clean  worlds/piperx_table_clean.sdf (world "piperx_table_clean"): the same rig plus
               the plate, bowl and bin from assets/ (assets/gen_assets.py),
               copied to models/table_<name>/; poses in TABLE_CLEAN_POSES below
               (measured on the rig).
  vials        worlds/piperx_vials.sdf (world "piperx_vials", task D): the rig plus the yellow 2x2 rack
               (left) holding --layout vials1|vials2|vials3 tubes (vial_1..3, dynamic) and the black tray (right) with
               dish_1..3 (rack, tray, dishes static); poses in VIAL_POSES (the 2026-11-05 rig captures). Also writes
               worlds/piperx_vials_gt.json (every object's pose: SCORER only). --layout <name> with a file
               simulation/rig/scenes/<name>.yaml = a measured multi-object layout instead (racks, dishes, tubes; see the file).

Usage: gen_piperx_rig.py [--scene rig|table_clean|vials] [--layout L] [--out $SIM_GEN_DIR/models/piperx_rig] [--world W]
"""
import json
import argparse
import hashlib
import math
import os
import pathlib
import shutil
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from planning import piperx_kin as pk  # noqa: E402
from assets import ASSETS  # noqa: E402

DESC = ROOT / "planning" / "robot_description"
OBJ_MODELS = ASSETS
GEN = pathlib.Path(os.environ.get("SIM_GEN_DIR", "/tmp/autodemo_sim"))     # generated models/ + worlds/
NAME = "piperx_rig"
WORLD = "piperx_rig"

# Per mesh: how its collision is built (non-convex links -> CoACD).
COLLISION_MODE = {"base_link": "coacd", "link2": "coacd", "link3": "coacd", "link4": "coacd",
                  "gripper_base": "coacd"}
COACD = dict(threshold=0.08, max_convex_hull=8, preprocess_resolution=40, seed=0)
# Joint damping [N m s/rad] (fingers: N s/m). Integrated implicitly by MuJoCo:
# the controller's D term lives here (see README "Notes on the MuJoCo plugin").
DAMPING = {"joint1": 6.0, "joint2": 8.0, "joint3": 4.0, "joint4": 0.4, "joint5": 0.3,
           "joint6": 0.1, "gripper_joint1": 2.0, "gripper_joint2": 2.0}
ARM_MASK = ("<surface><contact><category_bitmask>2</category_bitmask>"
            "<collide_bitmask>1</collide_bitmask></contact></surface>")
# gz camera frame (x forward, y left, z up) in the optical frame (z forward, x right, y down)
R_OPT_GZ = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)

BLACK = (0.08, 0.08, 0.09)
COLOURS = {"link2": (0.62, 0.63, 0.65), "link3": (0.62, 0.63, 0.65)}   # aluminium tubes
LIGHTBOX = [("floor", (0.86, 0.83, 0.76)), ("wall_left", (0.95, 0.95, 0.95)),
            ("wall_right", (0.95, 0.95, 0.95)), ("back", (0.72, 0.75, 0.78)),
            ("roof", (0.95, 0.95, 0.95))]
# Semantic labels for the segmentation camera (scorers only)
LABELS = {"lightbox": 1, "bench": 2, "left": 10, "right": 20, "plate": 30, "bowl": 40, "bin": 50, "cup": 60,
          "vial": 70, "rack": 80, "dish": 90, "tray": 100}

GEO = pk.GEOMETRY                      # planning/robot_description/rig_geometry.json (gen_rig_description.py)
TABLE_Z = GEO["bowl_table_z"]          # lightbox floor (bowl table) top
INNER = GEO["lightbox_inner"]          # lightbox inner faces: x front/back, y right/left
SPECS = yaml.safe_load((OBJ_MODELS / "specs.yaml").read_text())
MEASURED = SPECS["real_layout"]
# Object poses in the world frame (x, y, z above the floor, yaw_deg), origin = bottom centre.
# Where the real plate, bowl and tub stood on 2026-11-04 (assets/specs.yaml real_layout, arm frame).
#   The bowl and the tub are far out (x ~0.6) for the T3/T4 top-down reach band: grasps there are tilted.
TABLE_CLEAN_POSES = {n: (*MEASURED[n]["opening_xy" if n == "bin" else "xy"], 0.0005, MEASURED[n]["yaw_deg"])
                     for n in ("plate", "bowl", "bin")}
# Task S layouts (--layout): which objects the table_clean world holds. The cup stands alone at CUP_POSE
# (cup_only) or in the plate's big compartment at CUP_ON_PLATE (plate frame x, y; moves with the plate).
LAYOUTS = {"nominal": ("plate", "bowl", "bin"), "cup_only": ("cup", "bin"),
           "cup_on_plate": ("plate", "bowl", "bin", "cup")}
CUP_POSE = (0.28, -0.12, 0.0005, 0.0)
CUP_ON_PLATE = (0.03, -0.042)
# Task D (vials), arm frame (x, y, yaw_deg), from the 2026-11-05 captures (VIALS_FEASIBILITY.md, scene_measure.json):
# rack top centre (0.50, 0.20) +- 1 cm and caps at (0.529, 0.249), (0.473, 0.252), (0.543, 0.195) -> rack (0.505, 0.222);
# tray centre (0.52, -0.225). The dishes sit on the tray at assets/specs.yaml dish_layout (tray
# frame), lift_on_tray above its floor. Rack, tray and dishes are static.
VIAL_POSES = {"rack": (0.505, 0.222, 0.0), "tray": (0.52, -0.225, 0.0)}
STATIC = ("rack", "tray", "dish")
# rack holes holding a vial, by name (rack/model.json "holes" sorted far+Y, far-Y, near+Y, near-Y; the real rig: far+Y,
# near+Y, far-Y filled; near-Y empty)
VIAL_LAYOUTS = {"vials1": ("far_left",), "vials2": ("far_left", "near_left"), "vials3": ("far_left", "near_left", "far_right"),
                "vials_lying": ("far_left",)}
# pose-GT captures only (tools/tests/pose_gt_test.py): one more tube laid flat in a dish, (dish, axis yaw in the world [deg])
VIAL_LYING = {"vials_lying": ("dish_2", 45.0)}
RACK_HOLE = {"far_left": 0, "far_right": 1, "near_left": 2, "near_right": 3}
# measured layouts (vials world): simulation/rig/scenes/<layout>.yaml
SCENE_FILES = {q.stem: q for q in sorted((pathlib.Path(__file__).parent / "scenes").glob("*.yaml"))}


def layout_spec(layout):
    """-> poses {name: (x, y, yaw)}, names standing on the tray, tubes in racks [(rack, hole)], lying tubes
    [(dish, axis yaw, along, across)] of a vials layout (VIAL_* tables, or a scenes/<layout>.yaml file)."""
    if layout in SCENE_FILES:
        y = yaml.safe_load(SCENE_FILES[layout].read_text())
        v = y.get("vials") or {}
        return ({n: tuple(map(float, p)) for n, p in y["objects"].items()}, set(y.get("on_tray") or ()),
                [(r, h) for r, hs in (v.get("rack") or {}).items() for h in hs], [tuple(t) for t in v.get("lying") or ()])
    poses = dict(VIAL_POSES)
    tx, ty, tyaw = poses["tray"]
    ct, st = math.cos(math.radians(tyaw)), math.sin(math.radians(tyaw))
    for n, (u, v, yaw) in SPECS["dish_layout"].items():
        poses[n] = (tx + ct * u - st * v, ty + st * u + ct * v, tyaw + yaw)
    lying = [(VIAL_LYING[layout][0], VIAL_LYING[layout][1], 0.0, 0.0)] if layout in VIAL_LYING else []
    return poses, set(SPECS["dish_layout"]), [("rack", h) for h in VIAL_LAYOUTS[layout]], lying


def tube_rest_z(rack, vial):
    """Height of a conical tube's tip over the rack bottom when it sits upright in a hole: the lowest tip height at which
    the tube's silhouette (tip radius -> body radius over the cone, then the body) clears the hole profile r(z) (both
    piecewise linear, so checking the vertices of each against the other suffices)."""
    r_tip, r_b, h_c = vial["tip_radius"], vial["body_radius"], vial["cone_length"]
    zp, rp = np.array(rack["profile"]).T

    def tube_r(h):                      # tube radius at height h over its tip
        return np.where(h < 0, -1.0, np.minimum(r_b, r_tip + (r_b - r_tip) * h / h_c))
    tip = 0.0
    for z, r in zip(zp, rp):           # profile vertices vs the tube silhouette
        if r < r_b:
            tip = max(tip, z - (max(r, r_tip) - r_tip) * h_c / (r_b - r_tip))
    for rt, ht in ((r_tip, 0.0), (r_b, h_c)):   # tube vertices vs the profile segments
        k = np.nonzero((rp[:-1] <= rt) & (rp[1:] > rt))[0]
        if len(k):
            i = k[0]
            tip = max(tip, zp[i] + (rt - rp[i]) / (rp[i + 1] - rp[i]) * (zp[i + 1] - zp[i]) - ht)
    assert (tube_r(zp - tip) <= rp + 1e-6).all()
    return float(tip)


def keep_inside_lightbox(name, x, y, yaw, clear=0.003):
    """Jittered poses: shift an object so its rotated top footprint (model.json size) stays clear of the
    lightbox side / back walls (inner faces from rig_geometry.json). The bin stood 7 mm from the
    right wall nominally; +-10 deg of yaw put its lip 2-3 cm INTO the wall, wedged until something popped
    it out (task 7 ep2: bin jumped 5.7 cm mid-episode)."""
    meta = json.load(open(OBJ_MODELS / name / "model.json"))
    hx, hy = meta["size"][0] / 2, meta["size"][1] / 2
    c, s = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
    ex, ey = hx * c + hy * s, hx * s + hy * c          # half extents of the rotated box
    x2 = min(x, INNER["x"][1] - clear - ex)
    y2 = min(max(y, INNER["y"][0] + clear + ey), INNER["y"][1] - clear - ey)
    if (x2, y2) != (x, y):
        print(f"inside lightbox {name}: x {x:.4f} -> {x2:.4f}, y {y:.4f} -> {y2:.4f}")
    return x2, y2


def footprint(name, x, y, yaw):
    """Corners (4x2) of an object's top footprint (model.json size) at a world pose."""
    meta = json.load(open(OBJ_MODELS / name / "model.json"))
    hx, hy = meta["size"][0] / 2, meta["size"][1] / 2
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([(x + c * u - s * v, y + s * u + c * v) for u, v in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))])


def poly_gap(A, B):
    """Distance between two convex polygons (corners in order); 0 when they overlap."""
    def inside(p, P):
        sg = [(P[(i + 1) % len(P)] - P[i]) @ np.array([[0, 1], [-1, 0]]) @ (p - P[i]) for i in range(len(P))]
        return all(v >= 0 for v in sg) or all(v <= 0 for v in sg)

    def seg_d(p, a, b):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        return np.linalg.norm(p - (a + t * (b - a)))
    if any(inside(p, B) for p in A) or any(inside(p, A) for p in B):
        return 0.0
    return min(seg_d(p, Q[i], Q[(i + 1) % len(Q)]) for P, Q in ((A, B), (B, A)) for p in P for i in range(len(Q)))


def keep_gap_to_bin(poses, gap):
    """Jittered scenes: move plate / bowl straight away from the bin until their footprints are at least gap m
    from the bin's lip footprint. The inside-lightbox clamp can push the bin several cm toward the objects
    (task 7 seed 304: plate 2 mm from the bin, under its flaring wall)."""
    bx, by, _, byaw = poses["bin"]
    B = footprint("bin", bx, by, byaw)
    for n in [k for k in poses if k != "bin"]:
        x, y, z, yaw = poses[n]
        d = np.array([x - bx, y - by]) / math.hypot(x - bx, y - by)
        x2, y2 = x, y
        for _ in range(100):
            if poly_gap(footprint(n, x2, y2, yaw), B) >= gap:
                break
            x2, y2 = x2 + 0.002 * d[0], y2 + 0.002 * d[1]
        if (x2, y2) != (x, y):
            print(f"gap to bin {n}: x {x:.4f} -> {x2:.4f}, y {y:.4f} -> {y2:.4f} (min gap {gap} m)")
            poses[n] = (x2, y2, z, yaw)


def f(*v):
    return " ".join(f"{x:.9g}" for x in v)


def pose(T):
    r, p, y = pk.matrix_rpy(T[:3, :3])
    return f(*T[:3, 3], r, p, y)


def mat(rgb, spec=0.2, emissive=0.0):
    e = f"<emissive>{f(*[emissive * c for c in rgb])} 1</emissive>" if emissive else ""
    return (f"<material><ambient>{f(*rgb)} 1</ambient><diffuse>{f(*rgb)} 1</diffuse>"
            f"<specular>{f(spec, spec, spec)} 1</specular>{e}</material>")


def label(n):
    return (f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
            f"<label>{n}</label></plugin>")


def origin_of(el):
    o = el.find("origin")
    if o is None:
        return np.eye(4)
    return pk.tf(pk._vec(o.get("xyz")), pk._vec(o.get("rpy")))


def mesh_file(el):
    m = el.find("geometry/mesh")
    return None if m is None else m.get("filename").split("/meshes/", 1)[1]


def box_size(el):
    b = el.find("geometry/box")
    return None if b is None else [float(v) for v in b.get("size").split()]


# --- collision pieces (cached: CoACD takes ~10 s per link) -------------------
def convex_pieces(rel, cache_dir):
    import trimesh
    src = pathlib.Path(pk.mesh_path(rel))
    stem = pathlib.Path(rel).stem
    mode = COLLISION_MODE.get(stem, "hull")
    key = hashlib.sha1(src.read_bytes() + repr((mode, COACD)).encode()).hexdigest()[:12]
    cache = cache_dir / f"{stem}_{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return [(d[f"v{i}"], d[f"f{i}"]) for i in range(int(d["n"]))]
    mesh = trimesh.load(src, force="mesh")
    if mode == "coacd":
        import coacd
        coacd.set_log_level("error")
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)),
                                **COACD)
        pieces = [trimesh.Trimesh(v, fc).convex_hull for v, fc in parts]
    else:
        pieces = [mesh.convex_hull]
    out = [(np.asarray(p.vertices), np.asarray(p.faces)) for p in pieces]
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, n=len(out), **{f"v{i}": v for i, (v, _) in enumerate(out)},
             **{f"f{i}": fc for i, (_, fc) in enumerate(out)})
    return out


def write_obj(path, v, fc):
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in fc)


class Gen:
    def __init__(self, out, wrist_seg=False):
        self.out = out
        self.wrist_seg = wrist_seg      # scorer-only segmentation cameras on the wrist cams too
        self.rig = pk.Rig(str(DESC / "urdf" / "bimanual_rig.urdf"))
        self.cams = yaml.safe_load((DESC / "cameras.yaml").read_text())["cameras"]
        self.T0 = self.rig.fk()
        self.cache = pathlib.Path(os.environ.get("SIM_CACHE_DIR") or out.parent / ".piperx_collision_cache")
        (out / "meshes" / "collision").mkdir(parents=True, exist_ok=True)
        self.visual_meshes = set()

    # one URDF link's visuals/collisions, placed in its body frame
    def geometry(self, link, T_body, arm=None):
        el = self.rig.links[link]
        stem = link.split("_", 1)[1] if arm else link
        rgb = COLOURS.get(stem, BLACK)
        vis, col = [], []
        for k, v in enumerate(el.findall("visual")):
            T = T_body @ origin_of(v)
            m, b = mesh_file(v), box_size(v)
            geo = (f"<mesh><uri>model://{NAME}/meshes/visual/{m}</uri></mesh>" if m
                   else f"<box><size>{f(*b)}</size></box>")
            if m:
                self.visual_meshes.add(m)
            lab = label(LABELS[arm]) if arm else ""
            vis.append(f"""
      <visual name="{link}_visual{k}"><pose>{pose(T)}</pose>
        <geometry>{geo}</geometry>{mat(rgb)}{lab}
      </visual>""")
        for k, c in enumerate(el.findall("collision")):
            T = T_body @ origin_of(c)
            m, b = mesh_file(c), box_size(c)
            if b:
                col.append((f"{link}_collision{k}", T, f"<box><size>{f(*b)}</size></box>"))
                continue
            for i, (pv, pf) in enumerate(convex_pieces(m, self.cache)):
                fn = f"{link}_c{k}_{i}.obj"          # one file per collision (gz-physics#1162)
                write_obj(self.out / "meshes" / "collision" / fn, pv, pf)
                col.append((f"{link}_collision{k}_{i}", T,
                            f"<mesh><uri>model://{NAME}/meshes/collision/{fn}</uri></mesh>"))
        cols = "".join(f"""
      <collision name="{n}"><pose>{pose(T)}</pose>
        <geometry>{g}</geometry>{ARM_MASK if arm else ''}
      </collision>""" for n, T, g in col)
        return "".join(vis) + cols

    def inertial(self, d):
        I = d["inertia"].copy()
        # sdformat rejects tensors violating the triangle inequality: pad isotropically
        e = np.sort(np.linalg.eigvalsh(I))
        I += np.eye(3) * max(0.0, e[2] - e[0] - e[1]) * 1.05
        return f"""
      <inertial><pose>{f(*d['com'])} 0 0 0</pose><mass>{d['mass']:.9g}</mass>
        <inertia><ixx>{I[0, 0]:.9g}</ixx><ixy>{I[0, 1]:.9g}</ixy><ixz>{I[0, 2]:.9g}</ixz>
          <iyy>{I[1, 1]:.9g}</iyy><iyz>{I[1, 2]:.9g}</iyz><izz>{I[2, 2]:.9g}</izz></inertia>
      </inertial>"""

    def camera_sensors(self, cam, T_parent_depth, T_parent_color, scene=False, seg=None):
        """depth sensor on the camera's depth optical frame, colour (+ segmentation) on its colour frame."""
        c = self.cams[cam]
        P, Pc = pose(T_parent_depth @ R_OPT_GZ), pose(T_parent_color @ R_OPT_GZ)
        out = []

        def cam_el(s, fmt, extra=""):
            hfov = 2 * math.atan(s["width"] / (2 * s["fx"]))
            return f"""<camera name="{cam}">
            <horizontal_fov>{hfov:.9g}</horizontal_fov>
            <image><width>{s['width']}</width><height>{s['height']}</height><format>{fmt}</format></image>
            <clip><near>0.01</near><far>20</far></clip>{extra}
            <lens><intrinsics><fx>{s['fx']}</fx><fy>{s['fy']}</fy><cx>{s['cx']}</cx><cy>{s['cy']}</cy><s>0</s></intrinsics></lens>
          </camera>"""
        col, dep = c["color"], c["depth"]
        rec = f"""
          <plugin filename="gz-sim-camera-video-recorder-system" name="gz::sim::systems::CameraVideoRecorder">
            <service>/{cam}/record_video</service><use_sim_time>true</use_sim_time>
            <fps>30</fps><bitrate>8000000</bitrate>
          </plugin>""" if scene else ""
        out.append(f"""
        <sensor name="{cam}_color" type="camera"><pose>{Pc}</pose><frame_id>{cam}_color</frame_id>
          <update_rate>{c['rate']}</update_rate><always_on>true</always_on>
          <topic>/cam_hal/{cam}/color/image</topic>
          {cam_el(col, 'R8G8B8')}{rec}
        </sensor>
        <sensor name="{cam}_depth" type="depth_camera"><pose>{P}</pose><frame_id>{cam}_depth</frame_id>
          <update_rate>{c['rate']}</update_rate><always_on>true</always_on>
          <topic>/cam_hal/{cam}/depth/image</topic>
          {cam_el(dep, 'R_FLOAT32', f'''
            <depth_camera><clip><near>{dep['near']}</near><far>{dep['far']}</far></clip></depth_camera>''')}
        </sensor>""")
        if scene if seg is None else seg:   # ground-truth labels, co-located with the colour camera; SCORERS only
            out.append(f"""
        <sensor name="{cam}_segmentation" type="segmentation"><pose>{Pc}</pose>
          <update_rate>{c['rate']}</update_rate><always_on>true</always_on>
          <topic>/cam_hal/{cam}/segmentation</topic>
          <camera name="{cam}_seg">
            <segmentation_type>semantic</segmentation_type>
            <horizontal_fov>{2 * math.atan(col['width'] / (2 * col['fx'])):.9g}</horizontal_fov>
            <image><width>{col['width']}</width><height>{col['height']}</height></image>
            <clip><near>0.01</near><far>20</far></clip>
            <lens><intrinsics><fx>{col['fx']}</fx><fy>{col['fy']}</fy><cx>{col['cx']}</cx><cy>{col['cy']}</cy><s>0</s></intrinsics></lens>
          </camera>
        </sensor>""")
        return "".join(out)

    def model(self):
        rig, T0 = self.rig, self.T0
        skip = [f"{a}_gripper_link" for a in pk.ARMS]          # the mimic joint's dummy link
        bodies = rig.bodies(skip=skip)
        parts = []
        for arm in pk.ARMS:
            base = f"{arm}_base_link"
            parts.append(f"""
    <link name="{base}">
      <pose>{pose(T0[base])}</pose>
      {self.inertial(dict(zip(('mass', 'com', 'inertia'), rig.inertial(base))))}
      {self.geometry(base, np.eye(4), arm)}
    </link>
    <joint name="{arm}_base_fixed" type="fixed"><parent>world</parent><child>{base}</child></joint>""")
            for b in [n for n in rig.order if n in bodies and n.startswith(arm + "_")]:
                d = bodies[b]
                j = d["joint"]
                if j is None or j["type"] == "fixed":
                    continue
                parent = rig.body_of(j["parent"])
                parent = base if parent == rig.root else parent
                Tj = np.linalg.inv(T0[parent]) @ T0[j["parent"]] @ j["origin"]
                short = j["name"].split("_", 1)[1]
                lim = (f"<lower>{j['lower']:.9g}</lower><upper>{j['upper']:.9g}</upper>"
                       f"<effort>{-1 if j['type'] == 'revolute' else 10}</effort>"
                       f"<velocity>{5 if j['type'] == 'revolute' else 3}</velocity>")
                geo = "".join(self.geometry(n, Tb, arm) for n, Tb in d["members"])
                sensors, frames = "", []
                for n, Tb in d["members"]:
                    if n != b:
                        frames.append(f"""
    <frame name="{n}" attached_to="{b}"><pose relative_to="{b}">{pose(Tb)}</pose></frame>""")
                    if n.endswith("_depth") and n[:-6] in self.cams:
                        Tc = dict(d["members"])[f"{n[:-6]}_color"]
                        sensors += self.camera_sensors(n[:-6], Tb, Tc, seg=self.wrist_seg)
                parts.append(f"""
    <joint name="{j['name']}" type="{j['type']}">
      <pose relative_to="{parent}">{pose(Tj)}</pose>
      <parent>{parent}</parent><child>{b}</child>
      <axis><xyz>{f(*j['axis'])}</xyz>
        <limit>{lim}</limit>
        <dynamics><damping>{DAMPING[short]}</damping></dynamics>
      </axis>
    </joint>
    <link name="{b}">
      <pose relative_to="{j['name']}">0 0 0 0 0 0</pose>
      {self.inertial(d)}{geo}{sensors}
    </link>{''.join(frames)}""")
        parts.append("""
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/piperx/joint_states</topic><update_rate>50</update_rate>
    </plugin>""")
        sdf = f"""<?xml version="1.0"?>
<!-- Generated by simulation/rig/gen_piperx_rig.py from planning/robot_description/ (do not edit). -->
<sdf version="1.11">
  <model name="{NAME}">
{''.join(parts)}
  </model>
</sdf>
"""
        (self.out / "meshes" / "visual").mkdir(parents=True, exist_ok=True)
        for m in self.visual_meshes:
            dst = self.out / "meshes" / "visual" / m
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pk.mesh_path(m), dst)
        shutil.copy(pathlib.Path(pk.AGX_ARM_URDF) / "LICENSE", self.out / "LICENSE.agx_arm_urdf")
        (self.out / "model.sdf").write_text(sdf)
        (self.out / "model.config").write_text(f"""<?xml version="1.0"?>
<model><name>{NAME}</name><version>1.0</version><sdf version="1.11">model.sdf</sdf>
  <description>BiManualRig: two AgileX PiperX followers with wrist cameras, from the rig URDF.</description>
</model>
""")

    def static_blocks(self, link, colours, lab, emissive=0.0):
        el = self.rig.links[link]
        out = []
        for k, (v, c) in enumerate(zip(el.findall("visual"), el.findall("collision"))):
            name, rgb = colours[k] if k < len(colours) else (f"block{k}", colours[-1][1])
            T, b = origin_of(v), box_size(v)
            out.append(f"""
        <visual name="{name}"><pose>{pose(T)}</pose><geometry><box><size>{f(*b)}</size></box></geometry>{mat(rgb, 0.05, emissive)}{label(lab)}</visual>
        <collision name="{name}"><pose>{pose(origin_of(c))}</pose><geometry><box><size>{f(*box_size(c))}</size></box></geometry></collision>""")
        return "".join(out)

    def world(self, name=WORLD, objects="", light_scale=1.0):
        T0 = self.T0
        stands = "".join(f"""
      <link name="{a}_stand"><pose>{pose(T0[f'{a}_stand'])}</pose>{self.static_blocks(f'{a}_stand', [('stand', (0.12, 0.12, 0.13))], LABELS['bench'])}
      </link>""" for a in pk.ARMS)
        lb = T0["lightbox"]
        b = GEO["bench"]
        bench_p, bench_s = f(*b["xyz"], 0, 0, 0), f(*b["size"])
        # front rail under the lightbox's open front, as long as the lightbox is wide (visual only)
        rail_p = f(INNER["x"][0] - 0.02, sum(INNER["y"]) / 2, GEO["arm_table_z"] - 0.035, 0, 0, 0)
        rail_s = f(0.04, INNER["y"][1] - INNER["y"][0], 0.04)
        cam = "cam_335lg"
        cam_link = self.rig.links[f"{cam}_link"]
        Tcl = np.linalg.inv(T0[f"{cam}_depth"]) @ T0[f"{cam}_link"]
        # Directional lights only: point lights render a white screen-space square in
        # every headless ogre2 camera image (seen with this Kura build).
        fill = f(*(light_scale * np.array([0.35, 0.35, 0.34])))
        room = f(*(light_scale * np.array([0.45, 0.45, 0.45])))
        lights = f"""
    <light type="directional" name="lightbox_fill">
      <cast_shadows>false</cast_shadows>
      <pose>-1 0 1 0 0 0</pose>
      <diffuse>{fill} 1</diffuse><specular>0.05 0.05 0.05 1</specular>
      <direction>1 0 -0.35</direction>
    </light>"""
        return f"""<?xml version="1.0"?>
<!-- Generated by simulation/rig/gen_piperx_rig.py from planning/robot_description/ (do not edit).
     The BiManualRig: two PiperX arms at the open front of the lightbox, scene camera
     behind them. World frame = the rig URDF's world: on the lightbox floor, midway
     between the arm bases, x into the lightbox, y toward the left arm. -->
<sdf version="1.11">
  <world name="{name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics">
      <engine><filename>gz-physics-mujoco-plugin</filename></engine>
    </plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <!-- Joint-position servo + gravity compensation for both arms, gripper force control,
         command topic /piperx/joint_trajectory (simulation/rig/piperx_rig_system.py) -->
    <plugin filename="gz-sim-python-system-loader-system" name="gz::sim::systems::PythonSystemLoader">
      <module_name>piperx_rig_system</module_name>
    </plugin>

    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.7 0.7 0.7 1</ambient>
      <background>0.55 0.56 0.58 1</background>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="room">
      <cast_shadows>true</cast_shadows>
      <pose>-1 0 3 0 0 0</pose>
      <diffuse>{room} 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <direction>0.25 0.1 -1</direction>
    </light>{lights}

    <!-- Office floor: the bench height is a guess (not in the URDF) -->
    <model name="ground_plane">
      <static>true</static>
      <pose>0 0 -0.75 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>
        <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>{mat((0.45, 0.45, 0.47), 0.05)}</visual>
      </link>
    </model>

    <!-- From the URDF: the lightbox (floor, side walls, back, roof; open at the front) and
         the arm stands. Bench (the arm table, rig_geometry.json) and rail: not in the URDF. -->
    <model name="lightbox">
      <static>true</static>
      <link name="lightbox"><pose>{pose(lb)}</pose>{self.static_blocks('lightbox', LIGHTBOX, LABELS['lightbox'], 0.2)}
      </link>{stands}
      <link name="bench">
        <visual name="top"><pose>{bench_p}</pose><geometry><box><size>{bench_s}</size></box></geometry>{mat((0.80, 0.74, 0.62), 0.05)}{label(LABELS['bench'])}</visual>
        <collision name="top"><pose>{bench_p}</pose><geometry><box><size>{bench_s}</size></box></geometry></collision>
        <visual name="rail"><pose>{rail_p}</pose><geometry><box><size>{rail_s}</size></box></geometry>{mat((0.70, 0.71, 0.73), 0.4)}{label(LABELS['bench'])}</visual>
      </link>
    </model>

    <!-- Scene camera cam_335lg (Gemini 335Lg) at the URDF pose: colour 1280x720, depth 848x480,
         plus a co-located segmentation camera for scorers. -->
    <model name="{cam}">
      <static>true</static>
      <pose>{pose(T0[f'{cam}_depth'])}</pose>
      <link name="link">
        <visual name="body"><pose>{pose(Tcl)}</pose><geometry><box><size>{f(*box_size(cam_link.find('visual')))}</size></box></geometry>{mat((0.15, 0.15, 0.16))}</visual>
        {self.camera_sensors(cam, np.eye(4), np.linalg.inv(T0[f'{cam}_depth']) @ T0[f'{cam}_color'], scene=True)}
      </link>
    </model>

    <include>
      <uri>model://{NAME}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>{objects}
  </world>
</sdf>
"""


def object_model(name, models_dir, inst=None):
    """models/table_<inst or name>/ (model.sdf + meshes) from assets/<name>/
    (assets/gen_assets.py). model.json "visuals" (one mesh per material, optional transparency) replace the single
    visual; STATIC objects get <static>. inst: one model dir per instance (vial_2, dish_3): MuJoCo names meshes by
    file path and refuses a mesh used twice (gz-physics#1162)."""
    src = OBJ_MODELS / name
    meta = json.loads((src / "model.json").read_text())
    d = models_dir / f"table_{inst or name}"
    if d.exists():
        shutil.rmtree(d)
    (d / "meshes").mkdir(parents=True)
    visuals = meta.get("visuals") or [dict(mesh=meta["visual"], colour_rgb=meta["colour_rgb"])]
    for v in visuals:
        shutil.copy(src / v["mesh"], d / "meshes" / v["mesh"])
    shutil.copytree(src / "collision", d / "meshes" / "collision")
    I, uri = meta["inertia"], f"model://table_{inst or name}/meshes"
    # no <friction>: the MuJoCo plugin ignores it (MuJoCo's default sliding friction 1.0 applies to every pair)
    cols = "".join(f"""
      <collision name="c{i:02d}"><geometry><mesh><uri>{uri}/{c}</uri></mesh></geometry></collision>""" for i, c in enumerate(meta["collision"]))
    (d / "model.sdf").write_text(f"""<?xml version="1.0"?>
<!-- Generated by simulation/rig/gen_piperx_rig.py from assets/{name}/ (do not edit). -->
<sdf version="1.11">
  <model name="{name}">{'<static>true</static>' if name in STATIC else ''}
    <link name="link">
      <inertial><pose>{f(*meta['com'])} 0 0 0</pose><mass>{meta['mass']}</mass>
        <inertia><ixx>{I['ixx']}</ixx><ixy>{I['ixy']}</ixy><ixz>{I['ixz']}</ixz>
          <iyy>{I['iyy']}</iyy><iyz>{I['iyz']}</iyz><izz>{I['izz']}</izz></inertia>
      </inertial>{''.join(f"""
      <visual name="visual{k}"><geometry><mesh><uri>{uri}/{v['mesh']}</uri></mesh></geometry>
        {mat(v['colour_rgb'], 0.15)}{f"<transparency>{v['transparency']}</transparency>" if v.get('transparency') else ''}{label(LABELS[name])}
      </visual>""" for k, v in enumerate(visuals))}{cols}
    </link>
  </model>
</sdf>
""")
    (d / "model.config").write_text(f"""<?xml version="1.0"?>
<model><name>table_{inst or name}</name><version>1.0</version><sdf version="1.11">model.sdf</sdf>
  <description>{name} for the table-cleaning scene (task 4), from assets/{name}/.</description>
</model>
""")


def vials_scene(layout, rng, models_dir, world_path):
    """Task D world objects (SDF includes) + <world>_gt.json (scorer only). rng: jitter rack / dishes +-1 cm, +-8 deg
    (tray +-1 cm), the same offset for the tray and its dishes."""
    poses, on_tray, holes, lying = layout_spec(layout)
    if rng is not None and layout in SCENE_FILES:
        print(f"jitter: ignored for the measured layout {layout}")
    elif rng is not None:
        def jit(p, d=0.01, yaw=8.0):
            return (p[0] + rng.uniform(-d, d), p[1] + rng.uniform(-d, d), p[2] + rng.uniform(-yaw, yaw))
        poses["rack"] = jit(poses["rack"])
        dx, dy = rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)
        for n in ("tray", "dish_1", "dish_2", "dish_3"):
            x, y, yaw = poses[n]
            poses[n] = (x + dx, y + dy, yaw)
        for n in ("dish_1", "dish_2", "dish_3"):
            poses[n] = jit(poses[n], 0.006, 6.0)
        print("jitter: " + ", ".join(f"{n} ({x:.4f}, {y:.4f}, {yaw:.1f})" for n, (x, y, yaw) in poses.items()))
    tray_floor = json.load(open(OBJ_MODELS / "tray" / "model.json"))["floor"]
    dish = json.load(open(OBJ_MODELS / "dish" / "model.json"))
    rack = json.load(open(OBJ_MODELS / "rack" / "model.json"))
    vial = json.load(open(OBJ_MODELS / "vial" / "model.json"))
    out = {}
    for n, (x, y, yaw) in poses.items():     # dishes on the tray: static, lift_on_tray over the tray floor (the real trays' 5 mm)
        out[n] = (x, y, TABLE_Z + 0.0002 + (tray_floor + dish["lift_on_tray"] if n in on_tray else 0.0), yaw)
    z_tip = tube_rest_z(rack, vial)
    for k, (rn, hole) in enumerate(holes):
        rx, ry, rz, ryaw = out[rn]
        c, s_ = math.cos(math.radians(ryaw)), math.sin(math.radians(ryaw))
        u, v = rack["holes"][RACK_HOLE[hole]]
        out[f"vial_{k + 1}"] = (rx + c * u - s_ * v, ry + s_ * u + c * v, rz + z_tip + 0.0003, 0.0)
    pitch = {}
    for k, (dn, ayaw, along, across) in enumerate(lying):   # tube axis horizontal (pitch 90 deg: tube z -> world x, then
        dx_, dy_, dz_, _ = out[dn]                         # yaw), centred over the dish (+ offsets along / across the axis),
        n = f"vial_{len(holes) + k + 1}"                   # axis 2 mm above the cap's resting height; settles before use
        ax = np.array([math.cos(math.radians(ayaw)), math.sin(math.radians(ayaw))])
        tip = np.array([dx_, dy_]) + ax * (along - vial["length"] / 2) + np.array([-ax[1], ax[0]]) * across
        out[n] = (tip[0], tip[1], dz_ + dish["floor"] + vial["cap_radius"] + 0.002, ayaw)
        pitch[n] = 90.0
    objects = ""
    for n, (x, y, z, yaw) in out.items():
        object_model(n.split("_")[0], models_dir, n)
        objects += f"""
    <include>
      <uri>model://table_{n}</uri><name>{n}</name>
      <pose>{f(x, y, z)} 0 {math.radians(pitch.get(n, 0.0)):.9g} {math.radians(yaw):.9g}</pose>
    </include>"""
    gt = world_path.with_name(world_path.stem + "_gt.json")
    gt.write_text(json.dumps(dict(layout=layout, note="sim ground truth for scorers only; x y z yaw_deg, bottom centre "
                                  "(pitch_deg: tubes spawned lying, dynamic: their real pose is in the capture's gt/)",
                                  poses={n: [round(v, 5) for v in p] for n, p in out.items()}, pitch_deg=pitch,
                                  static=[n for n in out if n.split("_")[0] in STATIC]), indent=1))
    print(f"vials layout {layout}: " + ", ".join(f"{n} {np.round(p[:2], 4).tolist()}" for n, p in out.items()))
    return objects


def closeup_camera(eye=(0.80, -0.06, 0.36), at=(0.40, 0.08, 0.15), hfov_deg=55.0):
    """VIDEO ONLY (sim): a static close-up colour camera with a video recorder (/closeup_cam/record_video), aimed at
    the vials handover region. Not in cameras.yaml, so perception never reads it."""
    d = np.subtract(at, eye)
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    return f"""
    <model name="closeup_cam">
      <static>true</static>
      <pose>{f(*eye, 0.0, pitch, yaw)}</pose>
      <link name="link">
        <sensor name="closeup_cam" type="camera">
          <update_rate>30</update_rate><always_on>true</always_on><topic>/video/closeup_cam/image</topic>
          <camera name="closeup_cam">
            <horizontal_fov>{math.radians(hfov_deg):.9g}</horizontal_fov>
            <image><width>1280</width><height>720</height><format>R8G8B8</format></image>
            <clip><near>0.01</near><far>20</far></clip>
          </camera>
          <plugin filename="gz-sim-camera-video-recorder-system" name="gz::sim::systems::CameraVideoRecorder">
            <service>/closeup_cam/record_video</service><use_sim_time>true</use_sim_time>
            <fps>30</fps><bitrate>8000000</bitrate>
          </plugin>
        </sensor>
      </link>
    </model>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("rig", "table_clean", "vials"), default="rig")
    ap.add_argument("--out", default=str(GEN / "models" / NAME))
    ap.add_argument("--world", default="")
    ap.add_argument("--wrist-seg", action="store_true",
                    help="scorer-only segmentation cameras on the wrist cameras too (task 5 scoring)")
    ap.add_argument("--jitter", type=int, default=-1,
                    help="table_clean: seed for small random object pose (+-2 cm, +-10 deg) and light (x0.85-1.15) changes")
    ap.add_argument("--yaw-offset", action="append", default=[], metavar="NAME=DEG",
                    help="table_clean: add DEG to an object's yaw (after --jitter), e.g. plate=180 (task 6)")
    ap.add_argument("--bin-gap", type=float, default=0.01,
                    help="table_clean, jittered: min gap [m] between the bin's and the other objects' footprints "
                         "(0 = off, the pre-task-7b scenes)")
    ap.add_argument("--layout", choices=tuple(LAYOUTS) + tuple(VIAL_LAYOUTS) + tuple(SCENE_FILES), default="",
                    help="table_clean: nominal (default; plate, bowl, bin), cup_only (cup, bin), cup_on_plate (nominal + "
                         "the cup standing on the plate); vials: vials1 (default) | vials2 | vials3 (tubes in the rack) | "
                         "a measured layout simulation/rig/scenes/<name>.yaml")
    ap.add_argument("--closeup-cam", action="store_true",
                    help="add a video-only close-up camera at the vials handover region (never used by perception)")
    a = ap.parse_args()
    yaw_off = {k: float(v) for k, v in (s.split("=") for s in a.yaw_offset)}
    world_name = WORLD if a.scene == "rig" else f"{WORLD.split('_')[0]}_{a.scene}"
    world_path = a.world or str(GEN / "worlds" / f"{world_name}.sdf")
    pathlib.Path(world_path).parent.mkdir(parents=True, exist_ok=True)   # new in a fresh container
    out = pathlib.Path(a.out)
    if (out / "meshes").exists():
        shutil.rmtree(out / "meshes")
    g = Gen(out, a.wrist_seg)
    g.model()
    objects, light_scale = "", 1.0
    rng = np.random.default_rng(a.jitter) if a.jitter >= 0 else None
    if rng is not None:
        light_scale = float(rng.uniform(0.85, 1.15))
    if a.scene == "vials":
        objects = vials_scene(a.layout or "vials1", rng, out.parent, pathlib.Path(world_path))
    if a.scene == "table_clean":
        poses = {}
        layout = LAYOUTS[a.layout or "nominal"]
        base = {**TABLE_CLEAN_POSES, "cup": CUP_POSE}
        for n in layout:
            if n == "cup" and "plate" in layout:
                continue                    # placed on the plate below
            x, y, z, yaw = base[n]
            if rng is not None:
                x, y = x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02)
                yaw += rng.uniform(-10, 10)
                print(f"jitter {n}: x {x:.4f} y {y:.4f} yaw {yaw:.1f} deg")
            if n in yaw_off:
                yaw += yaw_off[n]
                print(f"yaw offset {n}: {yaw_off[n]:+.1f} -> yaw {yaw:.1f} deg")
            if rng is not None or n in yaw_off:
                x, y = keep_inside_lightbox(n, x, y, yaw)
            poses[n] = (x, y, TABLE_Z + z, yaw)
        if (rng is not None or yaw_off) and a.bin_gap > 0:
            keep_gap_to_bin(poses, a.bin_gap)
        if "cup" in layout and "plate" in layout:
            px, py, pz, pyaw = poses["plate"]
            c, s_ = math.cos(math.radians(pyaw)), math.sin(math.radians(pyaw))
            u, v = CUP_ON_PLATE
            floor = json.load(open(OBJ_MODELS / "plate" / "model.json"))["floor"]
            poses["cup"] = (px + c * u - s_ * v, py + s_ * u + c * v, pz + floor + 0.0005, pyaw)
            print(f"cup on the plate: x {poses['cup'][0]:.4f} y {poses['cup'][1]:.4f} z {poses['cup'][2]:.4f}")
        for n, (x, y, z, yaw) in poses.items():
            object_model(n, out.parent)
            objects += f"""
    <include>
      <uri>model://table_{n}</uri><name>{n}</name>
      <pose>{f(x, y, z)} 0 0 {math.radians(yaw):.9g}</pose>
    </include>"""
    if rng is not None:
        print(f"jitter light scale {light_scale:.3f}")
    if a.closeup_cam:
        objects += closeup_camera()
    pathlib.Path(world_path).write_text(g.world(world_name, objects, light_scale))
    print(f"Wrote {out / 'model.sdf'} and {world_path}")


if __name__ == "__main__":
    main()
