# AutoDemo

VLA data generation on the bimanual PiperX rig: Gazebo Kura + MuJoCo sim, Grounded-SAM2 + FoundationPose perception,
MoveIt 2 planning, granular robot skills (`execution/skills/`) and the tasks built from them, an LLM task planner (broken).

## Layout (7 folders + `ThirdParty/` + `assets/` + `system_tests/`; run everything from the repo root, `./run.sh MODE` -> `tools/run.sh`)

| Folder | What | May import |
|---|---|---|
| `simulation/` | the rig in Gazebo Kura + MuJoCo behind the real rig's ROS 2 interface ([`simulation/README.md`](simulation/README.md)): `gz/` (one image Kura + ROS 2 Jazzy + ros_gz: `build_gz.sh`, `docker/`; sources + workspaces in `ThirdParty/gazebo/`, `ThirdParty/ros_gz/`), `launch_sim.sh`, rig/world generator + in-sim controller (`rig/`), `ros/` (ros_gz bridge config, the rig-interface node), sim robot backend (`backends.py`, a ROS 2 client) | anything |
| `perception/` | step 1: `segmentation/`, `pose/` (generic 6D pose of any mesh: `estimator.py`, `relations.py`, `rgbd.py`, overlays, Rerun view), `node.py` (the ROS 2 node: services + detections), `ros_capture.py` (camera topics + tf), `capture_io.py`, `docker/` (the pose image) | assets |
| `planning/` | MoveIt + PiperX only: `config/`, `robot_description/`, `server/` (the planning ROS 2 node: task-agnostic actions + services over MoveIt), `interfaces/` (their types), `client.py` (rclpy client for task code, no MoveIt), `poses.py`, `piperx_kin.py`, `docker/`, `grasps/` (PiperX grasps on model meshes: offline antipodal sampler / GraspGen-X config + generator, metrics, MP4 renderer -> `assets/<m>/grasps/*.npz` (objects.yaml `grasps`); run time: `candidates.py` = load + step-1 pose + task rule + rank, used by both pick tasks) | - |
| `execution/` | `skills/` (one file per granular, arm-agnostic skill: `base.py` + `perceive_scene`, `go_home`, `pick_vial_from_rack`, `transfer_vial_to_other_arm`, `place_vial_in_tray`, `pick_object`, `place_object_in_bin`), the tasks that call them: `table_clean_loop.py`, `vial_task.py`; `interfaces.py` (CameraSource, RobotExecutor) | perception, planning |
| `tasks/` | `planner/` (LLM task planner; BROKEN: its skill registry was removed, not wired to `execution/skills/` yet) | execution, perception, planning |
| `tools/` | `run.sh`, `entry.py` (`--backend sim\|real` factory), `tests/`, `reports/`, scorer, fixtures | anything |
| `ThirdParty/` | third-party modules, one folder each with `MANIFEST` + `patches/` (table: `ThirdParty/README.md`): `gazebo/` (Kura `kura.repos`, 3 patches, git-ignored workspace `ws/`), `agx_arm_urdf/` (AgileX PiperX meshes, MIT), `foundationpose/`, `nvdiffrast/`, `pytorch3d/` (pose image), `graspgenx/` (offline grasps); `fetch.sh` clones the pinned sources into `<module>/src` (git-ignored) and applies the patches | - |
| `assets/` | object models, the ONE source for sim, perception, MoveIt and grasps: `specs.yaml` (every object's dimensions, mass, colour) -> `gen_assets.py` -> `<obj>/{<obj>.obj, collision/, model.json}` (committed), `<obj>/grasps/<gripper>_<method>.npz`, `objects.yaml` (perception metadata); code finds it via `from assets import ASSETS` | - |
| `system_tests/` | regression test drivers: `sim_test.py` (generic PASS/FAIL driver of a scripted sim run); the rest of `tools/tests/` moves here later | anything |
| `real_rig/` | real backends (DDS camera, FollowJointTrajectory executor), link check, `description/` (rig snapshot -> robot_description generator), `calibration/` | anything |

perception/, planning/, execution/ and tasks/ never import simulation/ or real_rig/ (`python3 tools/tests/check_layers.py`).
Generated (git-ignored): `ThirdParty/gazebo/ws/`, `ThirdParty/ros_gz/ws/`, `ThirdParty/*/src/` (`ThirdParty/fetch.sh`), `output/`, `perception/.cache/`. Sim models + worlds are generated into a temp folder of the sim container at every launch (`SIM_KEEP_GENERATED=1` keeps a copy in `output/sim_generated/`).

## Why it's built from source

The MuJoCo plugin, presented at ROSCon 2025, exists only on `gz-physics` **main**
as of 2026-11-01. No released Gazebo (Jetty / gz-physics 9 or older) ships it.
So `simulation/gz/build_gz.sh` builds the unreleased **Gazebo Kura** collection from source
(gz-sim 11, gz-physics 10, all `main` branches). Commits are pinned in
`ThirdParty/gazebo/kura.repos`. gz-physics vendors and builds MuJoCo 3.11.0 itself.

## Simulator build (`simulation/gz/`)

| Path | What |
|---|---|
| `simulation/gz/docker/Dockerfile` | ONE image (ros:jazzy-ros-base = Ubuntu 24.04): stage `build` (compilers, -dev packages) and `runtime` (`gz-kura-mujoco:latest`), **dependencies only** |
| `ThirdParty/gazebo/kura.repos`, `ThirdParty/gazebo/patches/` | Pinned Kura sources; our patches (applied once by `build_gz.sh`); see `ThirdParty/gazebo/MANIFEST` |
| `simulation/gz/build_gz.sh` | Builds Gazebo into `ThirdParty/gazebo/ws/` (mounted at `/opt/gz_ws`) and, with `ros_gz`, ros_gz (`ThirdParty/ros_gz/`, patched for Kura) into `ThirdParty/ros_gz/ws/` (`/opt/ros_gz_ws`); incremental + ccache |
| `system_tests/sim_test.py` | Generic PASS/FAIL driver used by `run.sh`: MP4, status relay, gz / MuJoCo log scan, `summary.{json,txt}` |
| `run.sh` -> `tools/run.sh` | Launcher (every mode; `./run.sh` lists them; run from the repo root) |

```bash
simulation/gz/build_gz.sh        # first time ~10 min; afterwards only changed files recompile
simulation/gz/build_gz.sh --packages-select gz-physics   # extra args go to colcon
simulation/gz/build_gz.sh ros_gz # ros_gz_bridge + ros_gz_interfaces against Kura (~3 min)
simulation/gz/build_gz.sh image  # rebuild only the images (build + runtime stage; rarely needed)
./run.sh shell                   # poke around inside the container
```
Python code is mounted, so editing it needs no rebuild.

## Bimanual PiperX rig (`./run.sh rig`)

The BiManualRig in sim: two AgileX PiperX followers with parallel grippers and
wrist cameras, the lightbox, the arm stands and the scene camera. No objects yet.

| Path | What |
|---|---|
| `planning/robot_description/` | The sim's copy of the real rig, GENERATED by `real_rig/description/gen_rig_description.py` (see "Sim matched to the real rig" below): `urdf/bimanual_rig.urdf`, `cameras.yaml`, `rig_geometry.json`. Inputs: `rig_snapshot/` (the rig's robot_description = tf_publisher `bimanual_rig.urdf` @ 5603376, and its `/tf_static`), `measured.yaml`, `real_camera_info.yaml`. Upstream copies (read-only): `urdf/bimanual_rig.urdf.xacro`, `urdf/piper_x/piper_x_follower.xacro`, `meshes/bimanual_rig/`. The PiperX meshes (AgileX agx_arm_urdf, MIT) are in `ThirdParty/agx_arm_urdf/`, resolved by `piperx_kin.mesh_path()` |
| `real_rig/description/gen_rig_description.py` | robot_description + `/tf_static` + `measured.yaml` -> `planning/robot_description/` (`--check`, `--from-capture`, `--live`) |
| `calibration/` | Scene-camera AprilTag extrinsic calibration (+ hand-eye mode) for the real rig: `CALIBRATION.md` |
| `planning/piperx_kin.py` | URDF parser, FK, merged bodies, gravity compensation (numpy only) |
| `simulation/rig/gen_piperx_rig.py` | Generates `models/piperx_rig/` and `worlds/piperx_rig.sdf` into `$SIM_GEN_DIR` (container temp folder) from `planning/robot_description/`. CoACD pieces are cached in `~/.cache/autodemo/sim_collision` (first run ~80 s) |
| `simulation/rig/piperx_rig_system.py` | In-sim controller (1 kHz): joint-position servo, gripper, `/piperx/joint_trajectory`, `/piperx/state` |
| `tools/tests/rig_test.py` | PASS/FAIL test + frame dump (used by `./run.sh rig`) |
| `simulation/launch_sim.sh`, `simulation/ros/` | sim bring-up in the container; ros_gz bridge config + the rig's ROS 2 interface (`sim_rig.py`): see `simulation/README.md` |
| `planning/` | MoveIt 2 Jazzy image, config (SRDF, limits, planners, profiles), the planning node (`server/`) + its client (`client.py`) |

```bash
./run.sh rig        # headless: generate, test, frames -> output/piperx_rig/{summary.txt,frames/}
                    # SIM_METRICS_DIR / SIM_FRAMES_DIR copy summary + gz log / frames
./run.sh rig-gui    # GUI, running, at home; drive it over the rig's ROS 2 actions (simulation/README.md)
```

World frame = the rig URDF's `world`: on the lightbox floor, midway between the
arm bases, x into the lightbox, y toward the left arm. Joint names are the URDF's
(`left_joint1` .. `right_joint6`, `<arm>_gripper_joint1/2`).

**Interface**: the real rig's ROS 2 interface (FollowJointTrajectory / GripperCommand per arm, `/left|right/joint_states`,
`/cam_hal/<cam>/...`), served by `simulation/ros/sim_rig.py`; table sim vs rig in [`simulation/README.md`](simulation/README.md).
Under it (gz transport, partition = the world under `run.sh`): `/piperx/joint_trajectory` (gz.msgs.JointTrajectory, played
in-loop at 1 kHz against sim time; setpoints slew at <= `PIPERX_MAX_JOINT_VEL` 2.5 rad/s), `/piperx/<arm>/trajectory_done`,
`/piperx/joint_states` (JointStatePublisher, 50 Hz) and the gz-side-only `/piperx/state` (JSON ECM truth for scorers / tests).

`<arm>` = `left` | `right`. Start: each arm where the real arm reads at rest after command mode
drove it to `arms_ll.yaml`'s home (`pk.START`, `measured.yaml`: right `[-0.0221, 0.6776, -0.4293,
-0.0413, -0.0491, 0.0070]`), gripper closed. `pk.HOME` (the "go home" target, SRDF `home`) stays
the commanded arms_ll home `[-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405]`.

**Cameras** (gz topics mirror camera_hal names; `camera_info` next to each image):

| Camera | Mount | Colour | Depth |
|---|---|---|---|
| `cam_335lg` (Gemini 335Lg) | world, measured pose (link x -0.23, optical centre 0.913 m above the bowl table, 50.8 deg down, roll 0.3) | `/cam_hal/cam_335lg/color/image` 1280x720 | `/cam_hal/cam_335lg/depth/image` 848x480, 0.34-6 m |
| `cam_305g` (Gemini 305g) | left wrist (URDF mapping, unverified on hardware) | `/cam_hal/cam_305g/color/image` 848x480 | `/cam_hal/cam_305g/depth/image` 848x480, 0.04-1 m |
| `cam_305g_b` (Gemini 305g) | right wrist (URDF mapping, unverified on hardware) | `/cam_hal/cam_305g_b/color/image` 848x480 | `/cam_hal/cam_305g_b/depth/image` 848x480, 0.04-1 m |

Depth sensors sit on the URDF `<camera>_depth` optical frames, colour and segmentation on
`<camera>_color` (the rig's depth -> colour extrinsic from `/tf_static`: 23.7 mm on the 335Lg, 0 on
the 305g; captures write it as `T_color_depth`). Intrinsics (`fx fy cx cy`, the real camera_info)
go into `<lens><intrinsics>`; distortion is ignored. Depth is float32 metres,
inf outside the range (`rig_test.py` saves it as 16-bit mm with 0 = invalid, like
the Orbbec). `/cam_hal/cam_335lg/segmentation/{labels_map,colored_map}`: semantic
labels (lightbox 1, stands/bench 2, left arm 10, right arm 20), co-located with
the scene camera, for scorers only. `/cam_335lg/record_video` records an MP4.

Modelling notes: fixed-joint links are merged (flange, gripper base, camera mount
and wrist camera ride on `<arm>_link6`; `<arm>_tcp` etc. are SDF frames); the
mimic joint `<arm>_gripper` is replaced by two force-controlled fingers with a
centring PD; collisions are hulls / CoACD pieces, one `.obj` per collision per
arm; arm links do not collide with each other or with the other arm (only with
the world). Not in the URDF: the bench (the arm table, top at the arm mounts' z 0.015, 5 mm above
the lightbox floor; its x/y size guessed), the front rail (visual), colours, lights, the office floor
0.75 m below.

### Sim matched to the real rig (task M)

`real_rig/description/gen_rig_description.py` rebuilds `planning/robot_description/` from the rig itself: every fixed joint
of the rig's robot_description is set to the rig's `/tf_static` (they agree: 0 of 21 differ), the
`<cam>_color` frames are added from `/tf_static`, and `measured.yaml` sets what neither knows (scene
camera height/pitch/roll, floor height, side walls). Deterministic (`--check` regenerates and
compares). Nothing in `planning/robot_description/urdf/bimanual_rig.urdf`, `cameras.yaml` or
`rig_geometry.json` is edited by hand; `gen_piperx_rig.py`, `piperx_kin` (`GEOMETRY`, `START`),
MoveIt (`BENCH`), `table_clean_loop` / `perception/pose/rgbd.py` (lightbox extents, floor) read them.

```bash
python3 real_rig/description/gen_rig_description.py            # regenerate from rig_snapshot/ + measured.yaml
python3 real_rig/description/gen_rig_description.py --check    # exit 1 if the files on disk differ
python3 real_rig/description/gen_rig_description.py --from-capture <raw capture>/meta_raw.json   # /tf_static from a capture
python3 real_rig/description/gen_rig_description.py --live [--dry-run]   # refresh rig_snapshot/ from the running rig, then generate
```
`--live` is read-only: one throwaway `--rm` container on the rig (`ros2-ws:jazzy`, host net,
`ROS_DOMAIN_ID=27`, CycloneDDS) running `real_rig/description/rig_live_dump.py` from stdin: subscriptions to
`/tf_static`, `*/robot_description`, the camera_info topics and joint states; no publishers, nothing
written on the rig. It writes `rig_snapshot/{robot_description.urdf, tf_static.json,
real_camera_info.yaml, joint_states_live.json}`.

Every value that changed, sim before -> sim now (= real), and where it comes from. World = the rig
URDF's world; object positions are in the ARM frame (camera-frame fit minus the camera-to-arm residual).

| What | Sim before | Sim now (real) | Source |
|---|---|---|---|
| Right / left arm base (`<arm>_world`) | (0, -/+0.375, 0.13) | (0, -/+0.355, 0.015) | rig `/tf_static` 2026-11-04 (= rig URDF @ 5603376: arm_spacing 0.71, arm_above_lightbox 0.015) |
| Left mount check | - | tf_static says +0.355 (symmetric); the ~3 cm left-arm residual is NOT a mount value | tf_static used, residual unexplained (CALIBRATION.md hand-eye) |
| Arm stands | 0.13 m blocks | 0.015 m blocks | rig URDF |
| Arm table (bench) top | z 0 | z 0.015 (= arm mounts) | tf_static + assumption: arms stand on it |
| Bowl table (lightbox floor) top | z 0 | z 0.010 | user: arm table ~5 mm higher than the bowl table |
| Scene cam link x, y, yaw | (-0.30, 0), 0 | (-0.23, 0), 0 | tf_static |
| Scene cam height | link z 0.90 | link z 0.9386: optical centre 0.913 above the bowl table | user: front lens 0.905 above the arm table + 4 mm lens -> optical (assumed) |
| Scene cam pitch / roll | 41.0 / 0 deg | 50.8 / 0.3 deg | depth-plane fits 2026-11-04 (11-03: 50.3-50.4) |
| Camera-to-arm residual | - | (+2.0, -2.0, -0.25) cm, documented in `measured.yaml`, NOT applied to the sim camera | fk_grid.py, right wrist, 2026-11-04 |
| Wrist cam mounts | URDF | unchanged (tf_static identical) | tf_static |
| Intrinsics 335Lg colour | fx = fy 596.8, c (640, 360) | fx 612.753 fy 612.582, c (638.706, 361.152) | `real_camera_info.yaml` (rig camera_info) |
| Intrinsics 335Lg depth | 411.10, (424.66, 239.67) | 410.595, (420.025, 238.344) | same |
| Intrinsics 305g colour / depth | 410.7, (424, 240) | 407.834/407.811 (421.361, 239.706) / 409.717 (417.706, 240.331) | same |
| Intrinsics 305g_b colour / depth | 410.7, (424, 240) | 407.403/407.170 (421.175, 242.014) / 412.531 (421.681, 244.969) | same |
| Depth -> colour | co-located | 335Lg 23.7 mm (x), 305g 0 | tf_static (cam_hal) |
| Distortion | ignored | still ignored (recorded in cameras.yaml: 335Lg plumb_bob <= 10 px at the corners, 305g rational <= 7 px) | - |
| Segmentation camera | on the colour pose | unchanged role (scorers), now on `<cam>_color` | - |
| Lightbox side walls (inner) | y +/-0.69 | +0.79 / -0.975 | left: depth fit 2026-11-03; right: assumed, outside the tub (rig URDF's 1.76 m box would put it at -0.87, inside the tub) |
| Lightbox front / back / height | x 0.10 / 1.00, 0.80 | unchanged | rig URDF (depth fit: front edge 0.09-0.10) |
| Bowl | rim r 0.105 (+4 mm lip), h 0.085, wall 25.2 deg | outer r at the lip 0.111, h 0.073, wall 18 deg | bowl_pose.py fits 2026-11-04 |
| Plate | 0.25 x 0.20 x 0.022 | 0.21 x 0.21 x 0.021, 3 compartments kept | 11-03 / 11-04 cloud extents |
| Tub (bin) | 0.466 x 0.366 x 0.27 | 0.57 x 0.40 at the lip, opening 0.55 x 0.354, 0.313 to the rim, 33 convex pieces (wall + lip separate) | bin_fit.json 2026-11-04 (rim top 0.327 camera frame, table 0.014 under it); the nominal 0.30 is the body |
| Layout `nominal` positions | plate (0.27, -0.16, -90), bowl (0.32, 0.12), bin (0.55, -0.50) | plate (0.4045, -0.0849, 180), bowl (0.6126, -0.3233), bin opening (0.581, -0.7415) | bowl_pose_final.json / bin_fit.json, minus the residual |
| Start pose | arms_ll home | measured rest pose per arm (right q0 above) | data/rig_motion/cmdmode joints_cmd |
| Gripper squeeze | ~1.5 N (KP x half wall) | unchanged | real: `gripper_max_effort` 2.0 "N*m" = firmware effort 2000 x 0.001 N*m (0..5), a motor setting with no documented jaw-force conversion; GripperCommand.max_effort ignored |

Known differences left: the sim camera has no distortion; the left arm's ~3 cm residual and the
2 cm right-arm residual are not modelled; the tub mass (1.4 kg), the bench size and the 4 mm lens
offset are assumed; the plate/bowl/tub positions are one day's layout.

## Motion planning: MoveIt 2 (`./run.sh moveit-test`)

A ROS 2 node in the MoveIt 2 (Jazzy) image plans for both arms (collision-aware, arm-arm included) and executes
through the rig's ROS 2 actions (sim or real rig, CycloneDDS). Task code calls its task-agnostic actions / services
(`/planning/move`, `/planning/gripper`, `/planning/choose_grasp`, `/planning/load_scene`, attach / detach, ...) through
`planning/client.py` (no MoveIt import). API, config, profiles (sim / real), the IK benchmark and the test:
[`planning/README.md`](planning/README.md). Arm motion is MoveIt only (`python3 tools/tests/check_moveit_only.py`).

```bash
./run.sh moveit-build     # once
./run.sh moveit-test      # PASS/FAIL, output/moveit_test/summary.txt
./run.sh planning-smoke   # perceived vials scene: load scene, choose a grasp, pre-grasp, grippers
./run.sh moveit-sim       # sim; then ./run.sh planning (the node) and ./run.sh moveit-shell (client / ros2 CLI)
```

## Table-clean scene (objects)

The rig plus the real objects (plate, bowl, tub; task S adds a red cup). Sim object poses are read only by scorers.

| Path | What |
|---|---|
| `assets/specs.yaml` -> `assets/gen_assets.py` -> `assets/<obj>/` | `specs.yaml` = every object's dimensions, mass, colour (+ `real_layout`, `dish_layout`); `gen_assets.py` (needs trimesh: run it in the gz image, `python3 assets/gen_assets.py`) writes procedural meshes (tracked: the "known object models"): visual OBJ, one OBJ per convex collision piece, `model.json` (size, mass, COM, inertia, colour); `tools/tests/check_assets.py` regenerates and compares (quick tier) |
| `assets/{vial,rack,dish,tray}/` | The vial scene's REAL objects (dimensions in `specs.yaml`) (same files on the rig and in sim): LabXprt 50 mL conical tube (119.5 mm with the cap, body 29.15 mm, cap 34.79 x 17 mm, 12.5 g, empty), the rack from its exact STL (`rack/centrifuge_vial_rack_v6.stl`, mm; collision = convex pieces of the measured hole profile, so tubes sit IN the conical seats), beige trays (`dish`) 150 x 150 x 25 mm 5 mm over the black tray floor, black tray 350 x 450 mm with 25 mm walls; checked by `tools/tests/check_vial_assets.py` (quick tier, static) |
| `simulation/rig/gen_piperx_rig.py --scene table_clean` | `worlds/piperx_table_clean.sdf` + `models/table_*` (generated into `$SIM_GEN_DIR`); poses in `TABLE_CLEAN_POSES` (measured on the rig); `--layout cup_only` / `cup_on_plate` (task S) adds the red cup |

- Objects (task M: measured on the real rig, `real_rig/description/measured.yaml`): plate 21 x 21 x 2.1 cm,
  70 g; bowl 22.2 cm across the lip, 7.3 cm deep, wall 18 deg, 130 g; tub 57 x 40 cm at the lip,
  opening 55 x 35.4, 31.3 cm to the rim, 1.4 kg (all dynamic). Collisions are exact convex pieces: thin
  walls cut into ~2 cm segments x height bands, because MuJoCo makes ONE contact per
  convex pair: a finger on a single-piece wall is a hinge and the object rolls out.
- Right arm for every object (the left arm cannot reach the bin). Plate: vertical pinch
  on the long divider next to the T-junction (a vertical pinch on the drafted rim lets the plate roll out).
  Bowl / cup: pinch of the front wall below the lip, hand parallel to the wall.
- Gripper: the rig controller as is (finger PD, 10 N cap). Closing to 0 on a thin wall
  squeezes only ~1.5 N (PD on a few mm), which holds the objects; a harder squeeze made
  the fingers sink through the light plate's walls (soft, mass-scaled MuJoCo contacts) and
  jam. Friction: MuJoCo default 1.0 (SDF `<friction>` is not mapped by the plugin).

## Step 1: perception (segmentation + generic 6D pose)

Capture -> text-prompted instance masks (Grounding DINO + SAM 2.1 + SigLIP) -> 6D pose of every instance of every known
mesh (FoundationPose + multi-view ICP + depth-consistency score) -> scene relations (in_bin, on_top_of, rack slots, dish
occupancy, lying). Everything object-specific is in `assets/objects.yaml` + the model dirs: **a new
asset = its model dir + one objects.yaml entry**. One image, `autodemo-perception-pose` (`./run.sh pose-build`; tokyo04 /
sm_86-89 GPUs, not the laptop). No sim object poses in the pipeline (tests score against `<capture>/gt/`).

```bash
./run.sh pose-build                  # ThirdParty/fetch.sh (FoundationPose, nvdiffrast, pytorch3d) + autodemo-perception-pose:latest (weights: README of perception/, "EC2")
./run.sh seg-capture [DIR]           # test fixture: one synchronized set per camera in the rig's topic form DIR/raw/ (system_tests/capture_frames.py)
./run.sh pose-capture OUT vials vials_lying 7   # the same with gt/object_poses.json for any layout
./run.sh perception                  # the perception ROS 2 node: /perception/perceive/<scene> -> /perception/detections + /perception/scene
./run.sh perceive-sim [LAYOUT]       # sim + perception node + one perceive over ROS 2 (no MoveIt) -> output/perceive_sim/<LAYOUT>/
./run.sh seg-test                    # masks vs sim labels on tools/fixtures/sim/seg_cap1-3 (SEG_LIVE=1: fresh captures)
./run.sh pose-test                   # 6D pose vs sim GT on tools/fixtures/sim/{grasp,pose}_cap* (<= 3 mm / 4 deg)
./run.sh planner-perceive [LAYOUT]   # step 1 alone through the mock planner -> output/planner_perceive/<LAYOUT>/ (+ perceive.rrd)
```
Interface, method and numbers: `perception/README.md`. `gen_piperx_rig.py --wrist-seg` adds scorer-only segmentation
cameras to the wrist cams; `--jitter SEED` moves the objects (+-2 cm, +-10 deg) and scales the lights (x0.85-1.15).

## Closed-loop table cleaning from perception (`./run.sh table-clean`, task 7)

Perceive (perception node: 6D poses, in_bin, supports) -> load the planning scene -> pick the first object on the
table that nothing stands on (choose_grasp over its generated grasps, approach, close, lift), carry, drop over the bin,
home -> perceive again, until no object is left on the table. ROS 2 only (perception + planning nodes,
`planning/client.py`); no MoveIt import in execution/. No sim ground truth in the loop: the loop process runs in the
MoveIt image, which has no Gazebo bindings, and sees the world only through perception, joint states and the
gripper opening. Sim GT is read only by the scorer at the end of each episode.

```bash
./run.sh table-clean         # one episode (TC_JITTER=seed, TC_YAW=plate deg): output/table_clean/ep1/
# scored regression episodes (this loop + scorer): ./run.sh test-e2e | test-full (tools/README.md)
```

```
 sim image (per episode)                MoveIt image (per episode)           pose image (whole run)
 gz sim + ros_gz + sim_rig  <--ROS 2--> execution/table_clean_loop.py  --ROS 2-->  perception node /perception/perceive/table
   rig interface + cameras              planning node /planning (MoveIt;        masks, 6D poses, in_bin, supports
   table_clean_score.py (GT, scorer)      scene from perception)              -> <ep>/loop/perceive_<k>/
   system_tests/sim_test.py (MP4, verdict)
```

| Step | How |
|---|---|
| Capture | the perception node grabs the rig's camera topics itself (`perception/ros_capture.py`; camera poses from tf) |
| Perceive | `/perception/perceive/table`: masks, `estimator.estimate_capture`, `relations.table_results` (`in_bin` = posed mesh centre inside the bin volume, on_top_of) |
| Choose | first of `LOOP_ORDER` (default `cup,bowl,plate`: the task list "pink bowl", "beige plate", plus task S's cup) detected outside the bin, < 3 attempts, nothing standing on it |
| Scene | MoveIt planning scene: table slab at the RANSAC plane, tub and objects as their model meshes (convex pieces) at the estimated poses |
| Plan | MoveIt only, before moving (90 s budget): per grasp candidate (the object's generated grasps at its estimated pose, `GRASP_RULE` + rank, `planning/grasps/candidates.py`; and its 180-deg twin) collision-aware IK of the grasp (ACM: fingers may touch the target and the table) and pre-grasp (8 / 5 cm), OMPL to the pre-grasp, Pilz LIN approach, object attached (touch_links = hand), Pilz LIN lift, IK of drop candidates with the object attached, OMPL carry |
| Execute | open; the planned trajectories (pre-grasp, approach); close (gripper command, cup at 4 cm/s); lift; carry; open; Pilz LIN retreat; OMPL home; close. MoveIt time parameterisation with the profile's scaling (`planning/config/profiles.yaml`) |
| Failure | jaws < 2.5 mm after closing / lifting / at the drop = nothing held: MoveIt back-off, home, re-perceive, retry (max 2 retries per object); no MoveIt plan -> `no motion plan`, no scripted fallback |

Outputs per episode: `trace.json` (per iteration: capture, masks dir, estimates, decision, plan, every move with
planner / tries / plan + exec time, jaw openings, outcome), `loop_summary.json` (verdict, attempts, retries, timing
stats), `summary.{txt,json}` (scorer checks as task 4 + clean log + video; `gt_track` = scorer-side object positions
at 2 Hz for diagnosis), `episode.mp4` (unless SIM_VIDEO=0), `cap<k>/` (RGB-D, masks, overlays, `perception.json`, renders).
`tools/tests/check_no_gt.py` fails if the loop / planner / perception code mentions a sim GT API (run by the test).
`LOOP_INJECT=plate:0.04` (probe) shifts the plate estimate on its first attempt to exercise failure detection.

## Skills (`execution/skills/`)

The only skills: one Python file per granular robot step, arm-agnostic (single-arm skills take `arm`, dual-arm ones
none). `base.py`: `Context` (one per task process: `PlannerClient`, both arms' joint states / robot clock, the perception
scene facts, the status topic), `Skill` (base class: `move` / `choose` / `grip` / `holding` / `retreat` helpers that log
into the caller's record), `Fail` (a skill returns its result or raises `Fail(outcome)`). Skills use only
`planning.client`, `planning.grasps.candidates` and pose helpers + perception over ROS 2 (no MoveIt).

| Skill | Input | Does |
|---|---|---|
| `perceive_scene` | scene, tag | `/perception/perceive/<scene>` -> that call's scene facts |
| `go_home` | arm (`left` / `right` / `both`) | recovery: release the held object in the scene, open, free move home, close |
| `pick_vial_from_rack` | arm | cap grasp (CAP_RULE) -> pre-grasp, straight approach (narrower openings when a neighbour cap blocks), close, lift |
| `transfer_vial_to_other_arm` | - (giver = the arm holding the tube) | handover pose search, rendezvous, taker body grasp at the CoM, giver releases + retreats home |
| `place_vial_in_tray` | arm | lay the tube on the first free dish with a plan, release, retreat (may touch the tray), home |
| `pick_object` | arm | table object grasp (GRASP_RULE; plate pads within 6 cm of the CoM), approach, slow close, lift |
| `place_object_in_bin` | arm | drop poses over the bin (swing margin), straight carry (free fallback), release, retreat, home |

`vial_task.py` = perceive -> load scene -> per tube pick(left) -> transfer -> place(right) -> verify / second round;
`table_clean_loop.py` = perceive -> load scene -> pick_object(right) -> place_object_in_bin(right) -> perceive again.
The red cup (`assets/cup/`, 9 x 9.5 cm, 120 g) can stand on the plate (`--layout cup_on_plate`).

## Vials: rack -> handover -> dish (`./run.sh test-vials`, task D)

The LEFT arm takes a 50 mL tube out of the yellow 2x2 rack by its blue cap and hands it to the RIGHT arm in front of the robot.
The right hand grasps the body (at the CoM, below the cap) perpendicular to the tube axis and lays the tube FLAT on a free paper dish on
the black tray (centred, along the dish diagonal), one tube per dish. The task is a ROS 2 client of the perception node and the
planning node (`planning/client.py`) only: no MoveIt import, no sim state, the same on the sim and the rig.

| Piece | Where |
|---|---|
| Scene | `gen_piperx_rig.py --scene vials --layout vials1\|vials2\|vials3` (world `piperx_vials`; rack, tray, dishes static; tubes `vial_1..3`); models `assets/{vial,rack,dish,tray}` from `assets/gen_assets.py` + `assets/specs.yaml` (real sizes; `dish` = beige tray, `tray` = black tray); rack / tray placement from the 2026-11-05 rig captures, dishes on the tray at `specs.yaml` `dish_layout` (real staggered layout: far middle, near left / right); tubes rest in the rack's conical seats (tip 4.3 mm over the rack base) |
| Perception | step 1 via `/perception/perceive/vials` (objects.yaml scene `vials`: tube, rack, dish, tray prompts and instances): 6D pose of every tube / dish, the rack and the tray (`perception/pose/estimator.py`); `relations.vials_results`: upright / lying from the posed up axis, rack slots from the rack model's `holes`, dish occupancy from `inner_floor`, positional names |
| Motion | `execution/vial_task.py` calling the skills `pick_vial_from_rack(left)` -> `transfer_vial_to_other_arm()` -> `place_vial_in_tray(right)` (`execution/skills/`) on the planning API: perceive once, `load_scene` once, then per tube (nearest the left arm first): left `choose_grasp` over the vial's generated cap grasps (`CAP_RULE`, `planning/grasps/candidates.py`) -> pre-grasp, straight approach, close at 2 N per finger (10 N sank the sim fingers into the 12.5 g tube), attach, straight lift; left to the first handover pose with IK (tube centre x left heading x tilt about k = axis x left jaw, k horizontal so the tube cannot swing in the cap pinch; smallest left rotation first; a right-IK pre-check before moving), 2 s settle; right `choose_grasp` over the body grasps at the CoM perpendicular to the axis (`BODY_RULE`) on the held tube -> pre-grasp, straight approach, close, tube detached from the left / attached to the right, left opens, retreats, home; right `choose_grasp` over lying places on the free dishes (axis horizontal along a diagonal, 15-20 mm over the floor, hand rolled about the axis) -> carry, straight down, release, retreat, home. One verify perception call at the end; `[loop] LOOP_END` on `/table_clean/status` |
| Scorer | `tools/vials_score.py` (GT, scorer only): every tube lying flat (axis < 20 deg from horizontal) with its centre in a dish's inner floor, one per dish, none elsewhere, both arms home |
| Status (V2, 2026-11-06) | 1 tube 3/3, 2 tubes 2/2 (incl. seed 22); 3 tubes not passed: the far dish (0.616, -0.236) has no lying right-arm place with a <= 10 mm release (a 15 mm release reaches it in IK, not finished). The real backend still commands the right arm only |

```bash
./run.sh vials-sim vials2          # dev: world (running) + perception + planning nodes, idle
./run.sh vials-task --out /demo/output/vials_dev/t1      # every tube (--max-tubes N, --plan-only: cap grasp choice only)
VIALS_EPISODES="v1|vials1||;v3|vials3|7|" ./run.sh test-vials   # scored episodes (fresh planning node + vial task) -> output/test_vials/
```

## Notes on the MuJoCo plugin (as pinned)

What it took to get a stable friction grasp, and why:

- **No velocity commands on the arm.** The plugin implements joint velocity
  commands as a velocity servo with gain J/(0.05*dt), applied as implicit
  damping. MuJoCo's contact solver doesn't see that damping, so with an object
  in the gripper every step pumps momentum into the object and throws it out.
  The arm is torque-controlled instead: P gain + gravity compensation + joint
  damping feed-forward.
- **Damping in the SDF, not in the controller.** An explicit D gain went
  unstable near q2 = 0, where joints 1 and 3 line up and their counter-rotation
  mode has tiny inertia. SDF `<damping>` is integrated implicitly by MuJoCo and
  is stable.
- **Noslip solver.** With the default soft contacts a held object creeps through the
  fingers at ~4.5 mm/s. `ThirdParty/gazebo/patches/gz-physics-mujoco-solver-options.patch`
  adds env-var overrides (`GZ_MUJOCO_NOSLIP_ITERATIONS`, `GZ_MUJOCO_CONE`,
  `GZ_MUJOCO_IMPRATIO`), because SDF doesn't expose solver options yet
  ([gz-physics#1119](https://github.com/gazebosim/gz-physics/issues/1119)).
  noslip = 10 removes the creep; elliptic cones / impratio alone did not.
- **Arena size.** The plugin's default MuJoCo arena (~186 KB here) overflowed at ~330 contacts
  (cup pieces in the bin during a bowl grasp: `ERROR: mj_stackAlloc: out of memory`, the sim stops
  stepping for good). `ThirdParty/gazebo/patches/gz-physics-mujoco-arena-memory.patch` adds `GZ_MUJOCO_MEMORY_MB`
  (minimum arena); `run.sh` sets 64.
- **Coupled fingers.** Each finger squeezes with at most 12 N, and a stiff
  common-mode PD keeps the pair centred on the hand (like the real hand's
  mechanical coupling). Otherwise the pair drifts sideways while carrying.
- **Arm effort limits unset.** A servo saturating at an `<effort>` limit
  (`actfrcrange`) falls into a ~1 Hz limit cycle under gravity.
- SDF `<surface><friction>` isn't mapped; MuJoCo defaults apply (friction 1.0).
  `category_bitmask` / `collide_bitmask` map to `contype` / `conaffinity`.
- The Contact system ignores a contact sensor's `<topic>`: it publishes on
  `/world/<w>/model/<m>/link/<l>/sensor/<s>/contact`. Depth is MuJoCo's penetration.
- Collisions sharing a mesh file crash the compile
  ([gz-physics#1162](https://github.com/gazebosim/gz-physics/issues/1162)):
  every collision piece is its own `.obj`.
- Every rig world logs `Nan, Inf or huge value in CTRL at ACTUATOR
  N ... Time = 0.0000` once at load: the plugin's
  `mj_forward` after a recompile (Base.cc) apparently sees stale `ctrl`; MuJoCo zeroes it and
  the plugin clears `ctrl` after every step. `run.sh` allows exactly this line
  (`sim_test.py --allow`).
- Point lights make every headless ogre2 camera image show a white
  screen-space square (the rig world uses directional lights + emissive panels).
- A camera renders only while something subscribes to it: subscribe to images
  only when needed (8 rig streams at 30 Hz cut the RTF from ~0.9 to ~0.1).
