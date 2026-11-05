# AutoDemo

VLA data generation on the bimanual PiperX rig: Gazebo Kura + MuJoCo sim, Grounded-SAM2 perception,
MoveIt 2 planning, a closed-loop table-clean executor, skills + an LLM task planner.

## Layout (7 folders; run everything from the repo root, `./run.sh MODE` -> `tools/run.sh`)

| Folder | What | May import |
|---|---|---|
| `simulation/` | `gz/` (Gazebo/MuJoCo source build: `build_gz.sh`, `docker/`, `gz_ws/`), rig/world generator + in-sim controller (`rig/`), object assets (`assets/`), UDP bridge + sim camera capture (`bridge/`), sim backends (`backends.py`), `sim_test.py`, T1 Panda demo (`panda/`) | anything |
| `perception/` | `segmentation/`, `pose/` (model-free grasp pose), `service/` (HTTP server + numpy client), `capture_io.py`, `object_models/`, `docker/` | planning |
| `planning/` | MoveIt + PiperX only: `config/`, `robot_description/`, `piperx_moveit/` (MoveIt API), `piperx_kin.py`, `docker/` | - |
| `execution/` | `interfaces.py` (CameraSource, RobotExecutor), `table_clean_loop.py`, `pick_planner.py` | perception, planning |
| `tasks/` | `skills/` (registry + skills), `planner/` (LLM task planner) | execution, perception, planning |
| `tools/` | `run.sh`, `entry.py` (`--backend sim\|real` factory), `tests/`, `reports/`, scorer, fixtures | anything |
| `real_rig/` | real backends (DDS camera, FollowJointTrajectory executor), link check, `description/` (rig snapshot -> robot_description generator), `calibration/` | anything |

perception/, planning/, execution/ and tasks/ never import simulation/ or real_rig/ (`python3 tools/tests/check_layers.py`).
Generated (git-ignored): `simulation/models/`, `simulation/worlds/`, `simulation/gz/gz_ws/`, `output/`, `perception/.cache/`.

## T1: Panda can-on-plate with Gazebo + MuJoCo physics

A Franka Panda picks up a can and puts it on a plate in Gazebo Sim, with
MuJoCo as the physics engine (`gz-physics-mujoco-plugin`).

AutoDemo keeps only the Gazebo + MuJoCo base here. The kitchen, mobile Panda
and ReplicaCAD / PartNet / room tooling of the original repo
(suchetanrs/roscon_in_2026_submission @ bb9cfdb) were moved to
`archive/gz_mujoco_demo/` (with their README sections and the full original
`run.sh`).

## Why it's built from source

The MuJoCo plugin, presented at ROSCon 2025, exists only on `gz-physics` **main**
as of 2026-11-01. No released Gazebo (Jetty / gz-physics 9 or older) ships it.
So `simulation/gz/build_gz.sh` builds the unreleased **Gazebo Kura** collection from source
(gz-sim 11, gz-physics 10, all `main` branches). Commits are pinned in
`simulation/gz/docker/kura.repos`. gz-physics vendors and builds MuJoCo 3.11.0 itself.

## Layout

| Path | What |
|---|---|
| `simulation/gz/docker/Dockerfile` | Ubuntu 24.04 image with build/run **dependencies only** |
| `simulation/gz/docker/kura.repos`, `simulation/gz/docker/patches/` | Pinned Kura sources; optional local patches (applied once by `build_gz.sh`) |
| `simulation/gz/build_gz.sh` | Builds Gazebo into `simulation/gz/gz_ws/` on the host (mounted at `/opt/gz_ws`); incremental + ccache |
| `simulation/gz/gz_ws/` | Workspace: `src/` (editable), `build/`, `install/`, `.ccache/`. Not baked into the image |
| `simulation/panda/gen_panda_sdf.py` | Generates `simulation/models/panda` from `franka_description` (Apache-2.0). Visuals use the original meshes; collisions are primitives only (capsules/boxes) |
| `simulation/panda/can_on_plate.sdf` | Table, Panda, can lying on its side (r 3 cm, h 10 cm, 250 g), plate with a rim, GPU scene camera with video recorder |
| `simulation/panda/panda_plan.py` | Panda kinematics, IK and min-jerk Cartesian plan (no Gazebo needed) |
| `simulation/panda/pick_place_system.py` | gz-sim Python system: runs the plan inside the sim loop every 1 ms step, checks success |
| `simulation/panda/pick_place.py`, `simulation/panda/headless_test.sh` | Original minimal driver: starts the MP4 recording, unpauses, relays the controller's status (exit code = verdict) |
| `simulation/sim_test.py` | Generic PASS/FAIL driver used by `run.sh` (was `kitchen_test.py`): MP4, status relay, gz / MuJoCo log scan, `summary.{json,txt}` |
| `simulation/scene_state.py` | Save / restore / compare the whole sim state from a Python system |
| `run.sh` -> `tools/run.sh` | Launcher (every mode; run from the repo root) |
| `simulation/asset_pipeline/` | URDF / Habitat object -> Gazebo SDF model for the MuJoCo plugin (see below) |
| `assets/` | Git-ignored: downloaded third-party assets and the models generated from them |

## Run

```bash
simulation/gz/build_gz.sh        # first time ~10 min; afterwards only changed files recompile
simulation/gz/build_gz.sh --packages-select gz-physics   # extra args go to colcon
simulation/gz/build_gz.sh image  # rebuild only the dependency image (rarely needed)
./run.sh             # Gazebo GUI on your desktop, MP4 -> output/can_on_plate.mp4
./run.sh headless    # no GUI, MP4 only
./run.sh shell       # poke around inside the container
```

`./run.sh` / `./run.sh headless` print PASS/FAIL per check and write
`output/can_on_plate/summary.{json,txt}` and `gz_sim.log`; exit code 0 = PASS.

`simulation/panda/panda_plan.py` plans the motion without Gazebo. Demo code (`scripts/`,
`worlds/`, `models/`) is mounted too, so editing it needs no rebuild at all.

## Bimanual PiperX rig (`./run.sh rig`)

The BiManualRig in sim: two AgileX PiperX followers with parallel grippers and
wrist cameras, the lightbox, the arm stands and the scene camera. No objects yet.

| Path | What |
|---|---|
| `planning/robot_description/` | The sim's copy of the real rig, GENERATED by `real_rig/description/gen_rig_description.py` (see "Sim matched to the real rig" below): `urdf/bimanual_rig.urdf`, `cameras.yaml`, `rig_geometry.json`. Inputs: `rig_snapshot/` (the rig's robot_description = tf_publisher `bimanual_rig.urdf` @ 5603376, and its `/tf_static`), `measured.yaml`, `real_camera_info.yaml`. Upstream copies (read-only): `urdf/bimanual_rig.urdf.xacro`, `urdf/piper_x/piper_x_follower.xacro`, `meshes/` (AgileX agx_arm_urdf, MIT, licence alongside) |
| `real_rig/description/gen_rig_description.py` | robot_description + `/tf_static` + `measured.yaml` -> `planning/robot_description/` (`--check`, `--from-capture`, `--live`) |
| `calibration/` | Scene-camera AprilTag extrinsic calibration (+ hand-eye mode) for the real rig: `CALIBRATION.md` |
| `planning/piperx_kin.py` | URDF parser, FK, merged bodies, gravity compensation (numpy only) |
| `simulation/rig/gen_piperx_rig.py` | Generates `simulation/models/piperx_rig/` and `simulation/worlds/piperx_rig.sdf` (git-ignored) from `planning/robot_description/`. CoACD pieces are cached in `models/.piperx_collision_cache/` (first run ~80 s) |
| `simulation/rig/piperx_rig_system.py` | In-sim controller (1 kHz): joint-position servo, gripper, command topics, `/piperx/state` |
| `tools/tests/rig_test.py` | PASS/FAIL test + frame dump (used by `./run.sh rig`) |
| `tools/rig_compare.py` | Host-side (PIL) sheet: real screenshots vs sim frames |
| `simulation/bridge/piperx_bridge.py` | UDP JSON <-> gz-transport bridge for the MoveIt container (task 3, see `planning/README.md`) |
| `moveit/` | MoveIt 2 Jazzy image, config (SRDF, limits, planners) and the `piperx_moveit` Python API + test |

```bash
./run.sh rig        # headless: generate, test, frames -> output/piperx_rig/{summary.txt,frames/}
                    # SIM_METRICS_DIR / SIM_FRAMES_DIR copy summary + gz log / frames
./run.sh rig-gui    # GUI, idle at home; drive it over the topics below
```

World frame = the rig URDF's `world`: on the lightbox floor, midway between the
arm bases, x into the lightbox, y toward the left arm. Joint names are the URDF's
(`left_joint1` .. `right_joint6`, `<arm>_gripper_joint1/2`).

**Command interface** (gz transport, partition `piperx_rig` under `run.sh`):

| Topic | Type | Meaning |
|---|---|---|
| `/piperx/<arm>/joint_cmd` | `gz.msgs.Double_V` | 6 joint targets [rad], clipped to the URDF limits; setpoint slews at <= `PIPERX_MAX_JOINT_VEL` (1.5 rad/s) |
| `/piperx/<arm>/gripper_cmd` | `gz.msgs.Double` | jaw opening [m], 0 .. 0.1 (the rig's `<arm>_gripper`; each finger moves half) |
| `/piperx/joint_traj` | `gz.msgs.StringMsg` (JSON) | `{"id", "arms": {<arm>: {"t": [..], "q": [[6], ..]}}}`: trajectory for one or both arms, interpolated in-loop at 1 kHz against sim time (task 3; a `joint_cmd` cancels it). Use this instead of streaming `joint_cmd` (streamed commands arrive late) |
| `/piperx/state` | `gz.msgs.StringMsg` (JSON, 50 Hz sim) | per arm `q`, `qd`, `sp`, `target`, `grip`, `tcp`, `link6`, `base`; world pose of every camera sensor (`[x y z qw qx qy qz]`); `traj` `{id, done}` |
| `/world/piperx_rig/model/piperx_rig/joint_state` | `gz.msgs.Model` | JointStatePublisher |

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
MoveIt (`BENCH`), `pick_planner` / `table_clean_loop` / `grasp_pose` (lightbox extents, floor) read them.

```bash
python3 real_rig/description/gen_rig_description.py            # regenerate from rig_snapshot/ + measured.yaml
python3 real_rig/description/gen_rig_description.py --check    # exit 1 if the files on disk differ
python3 real_rig/description/gen_rig_description.py --from-capture <raw capture>/meta_raw.json   # /tf_static from a capture
python3 real_rig/description/gen_rig_description.py --live [--dry-run]   # refresh rig_snapshot/ from the running rig, then generate
python3 simulation/assets/gen_table_assets.py               # perception/object_models/ from measured.yaml (run in the gz image: trimesh)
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
| Layout `nominal` positions (`--poses real`, default) | plate (0.27, -0.16, -90), bowl (0.32, 0.12), bin (0.55, -0.50) | plate (0.4045, -0.0849, 180), bowl (0.6126, -0.3233), bin opening (0.581, -0.7415) | bowl_pose_final.json / bin_fit.json, minus the residual; the old placements: `--poses legacy` / `TC_POSES=legacy` |
| Start pose | arms_ll home | measured rest pose per arm (right q0 above) | data/rig_motion/cmdmode joints_cmd |
| Gripper squeeze | ~1.5 N (KP x half wall) | unchanged | real: `gripper_max_effort` 2.0 "N*m" = firmware effort 2000 x 0.001 N*m (0..5), a motor setting with no documented jaw-force conversion; GripperCommand.max_effort ignored |

Known differences left: the sim camera has no distortion; the left arm's ~3 cm residual and the
2 cm right-arm residual are not modelled; the tub mass (1.4 kg), the bench size and the 4 mm lens
offset are assumed; the plate/bowl/tub positions are one day's layout.

## Motion planning: MoveIt 2 (`./run.sh moveit-test`)

MoveIt 2 (ROS 2 Jazzy) in its own image plans for both arms (collision-aware, arm-arm
included) and executes in this sim through `simulation/bridge/piperx_bridge.py` (UDP JSON <->
gz transport). Python API, config, reachability and the test: [`planning/README.md`](planning/README.md).

```bash
./run.sh moveit-build   # once
./run.sh moveit-test    # PASS/FAIL, output/moveit_test/summary.txt
./run.sh moveit-sim     # sim + bridge; then ./run.sh moveit-shell for the API
```

## Table cleaning with ground truth (`./run.sh table-clean-gt`, task 4)

The rig plus the three real objects, and a scripted pick of the plate and the bowl into
the bin that reads object poses from the simulator (the only pipeline allowed to).

```bash
./run.sh table-clean-gt    # PASS/FAIL, output/table_clean_gt/summary.txt, MP4 output/table_clean_gt.mp4
./run.sh table-clean-gui   # the same world in the Gazebo GUI, idle
```

| Path | What |
|---|---|
| `simulation/assets/gen_table_assets.py` -> `perception/object_models/{plate,bowl,bin,cup}/` | Procedural meshes (tracked: the "known object models"): visual OBJ, one OBJ per convex collision piece, `model.json` (size, mass, COM, inertia, colour) |
| `simulation/rig/gen_piperx_rig.py --scene table_clean` | `simulation/worlds/piperx_table_clean.sdf` + `simulation/models/table_*` (generated, git-ignored); poses in `TABLE_CLEAN_POSES` (`--poses real` = measured on the rig, default; `legacy` = the T4 placements; env `TC_POSES`); `--layout cup_only` / `cup_on_plate` (task S) adds the red cup |
| `tools/tests/table_clean_gt.py` | Driver (gz image, next to `gz sim`): poses from `/world/<w>/dynamic_pose/info`, one `/piperx/joint_traj` per move, checks |
| `execution/pick_planner.py` | The planner (numpy, no sim): rim/divider grasps from the model, drop-pose search, IK waypoints, clearance checks; poses are arguments (task 7 feeds it perception) |
| `planning/piperx_ik.py` | Numeric IK (damped least squares) + straight TCP lines + trapezoid joint moves for one arm (numpy) |

- Objects (task M: measured on the real rig, `real_rig/description/measured.yaml`): plate 21 x 21 x 2.1 cm,
  70 g; bowl 22.2 cm across the lip, 7.3 cm deep, wall 18 deg, 130 g; tub 57 x 40 cm at the lip,
  opening 55 x 35.4, 31.3 cm to the rim, 1.4 kg (all dynamic). (Task 4 tuned its grasps on the older
  25 x 20 plate, 25-deg 8.5 cm bowl and 46.6 x 36.6 x 27 bin, with the arm bases 11.5 cm higher.) Collisions are exact convex pieces: thin
  walls cut into ~2 cm segments x height bands, because MuJoCo makes ONE contact per
  convex pair: a finger on a single-piece wall is a hinge and the object rolls out.
- Right arm for both objects (the left arm cannot reach the bin). Plate: vertical pinch
  on the long divider next to the T-junction (rims are 2.2 cm high and drafted 13 deg; a
  vertical pinch on the rim lets the plate roll out, a wall-parallel one lost it at lift).
  Bowl: pinch of the front wall 4 cm below the lip, hand parallel to the 25-deg wall.
- Drop: the carried object is predicted rigidly from the grasp; TCP poses (x, y, z,
  pitch, heading) with the whole object over the bin opening and 3 cm above the rim are
  tried with IK and a lift + transit (joint move or straight lines) that keeps the arm and
  the object clear of the bin, the floor and the other object (point vs box tests; no
  planner). Then open, retreat, next object, home.
- Gripper: the rig controller as is (finger PD, 10 N cap). Closing to 0 on a thin wall
  squeezes only ~1.5 N (PD on a few mm), which holds both objects; a harder squeeze made
  the fingers sink through the light plate's walls (soft, mass-scaled MuJoCo contacts) and
  jam. Friction: MuJoCo default 1.0 (SDF `<friction>` is not mapped by the plugin).
- Checks: each object's hull inside the bin footprint, its COM below the rim, settled
  (< 3 mm in 1.5 s); objects on the lightbox floor; bin not pushed; arm home; clean log
  (`[Err]`, NaN and MuJoCo `ERROR:` lines). `SIM_METRICS_DIR` / `SIM_DATA_DIR` copy the
  summary + logs / the MP4 + `initial_scene.png`.

## Segmentation: Grounded-SAM2 masks (`./run.sh seg-test`, task 5)

Text-prompted masks of the plate, bowl and bin from the sim cameras, in their own GPU image
(`perception/`, PyTorch cu128). No object poses are read; the segmentation cameras are for the scorer.

```bash
./run.sh seg-build             # autodemo-perception:latest (weights download to perception/.cache on first use)
./run.sh seg-capture [DIR]     # one synchronized RGB/depth/camera_info set per camera (simulation/bridge/capture_frames.py)
./run.sh seg-serve             # HTTP service 127.0.0.1:47200 for tasks 6/7
./run.sh seg-test              # 3 fresh captures (1 nominal + 2 jittered) -> IoU vs segmentation cameras
```
Interface, capture layout and model choice: `perception/README.md`. `gen_piperx_rig.py --wrist-seg` adds
scorer-only segmentation cameras to the wrist cams; `--jitter SEED` moves the objects (+-2 cm, +-10 deg)
and scales the lights (x0.85-1.15).

## Grasp poses from perception (`./run.sh grasp-test`, task 6)

Plate/bowl grasp poses and the bin drop point from masks + depth + camera intrinsics/poses + the known meshes
(`perception/object_models/`): fused masked point cloud -> PCA box / rim circle -> planar mesh ICP (x, y, yaw, base on the
RANSAC table plane; plate flip resolved by the best fit over yaw0 + k*90) -> task 4's grasps in the object frame.
No sim object poses in the pipeline (the test scores against `<capture>/gt/object_poses.json`).

```bash
./run.sh grasp-build                     # autodemo-perception-grasp:latest (perception image + Open3D)
./run.sh grasp-estimate CAPTURE [OUT]    # segment + estimate -> OUT/grasps.json + renders
./run.sh grasp-test                      # 3 fresh captures (nominal, jittered, jittered + plate yaw +GRASP_YAW)
```
Interface: `perception/README.md` ("Grasp poses"). `gen_piperx_rig.py --yaw-offset plate=DEG` adds a yaw change.

## Closed-loop table cleaning from perception (`./run.sh table-clean`, task 7)

Capture -> masks (task 5) -> poses / grasps / bin drop point (task 6) -> pick, carry, drop, home -> re-capture,
until no plate / bowl is detected outside the bin. No sim ground truth in the loop: the loop process runs in the
MoveIt image, which has no Gazebo bindings, and sees the world only through camera captures, joint states and the
gripper opening. Sim GT is read only by the scorer at the end of each episode.

```bash
./run.sh table-clean         # one episode (TC_JITTER=seed, TC_YAW=plate deg): output/table_clean/ep1/
./run.sh table-clean-test    # TC_RUNS (5) episodes, fresh sim each: ep1 nominal, ep2..5 jittered (+-2 cm / +-10 deg,
                             # seeds TC_SEED+k), ep TC_FLIP_EP (5) plate turned TC_YAW (180) deg -> summary.txt
```

```
 gz image (per episode)                 MoveIt image (per episode)           grasp image (whole run)
 gz sim + piperx_bridge.py   <--UDP-->  execution/table_clean_loop.py  --HTTP-->  perception server POST /perceive
   capture -> <ep>/cap<k>/              MoveItPy (planning scene from           masks, poses, grasps, in_bin
   table_clean_score.py (GT, scorer)      perception) + pick_planner.py         -> <ep>/cap<k>/perception.json
   sim_test.py (MP4, verdict)
```

| Step | How |
|---|---|
| Capture | bridge `{"cmd": "capture"}`: every rig camera (capture_frames.py layout, no `gt/`) |
| Perceive | `/perceive`: masks, `estimate_all`, `in_bin` (fused cloud inside the estimated bin footprint) |
| Choose | first of `LOOP_ORDER` (default `cup,bowl,plate`: the task list "pink bowl", "beige plate", plus task S's cup) detected outside the bin, < 3 attempts, nothing standing on it |
| Plan | task 4 `Planner.plan_object` on the estimated poses (grasp, drop pose, scripted segments; 90 s budget) |
| Scene | MoveIt: table slab at the RANSAC plane, bin = floor + 4 walls from the bin estimate, other objects as boxes |
| Execute | open; MoveIt OMPL to the pre-grasp; scripted approach line; close; scripted lift; MoveIt carry with the object attached (swing envelope box) and checked against the bin (rigid + +-10 deg swing in the jaws), joints <= 0.35 rad/s; open; retreat; MoveIt home; close |
| Failure | jaws < 2.5 mm after closing / lifting / at the drop = nothing held: back off, home, re-perceive, retry (max 2 retries per object); MoveIt failure -> task 4's scripted path (counted) |

Outputs per episode: `trace.json` (per iteration: capture, masks dir, estimates, decision, plan, every move with
planner / tries / plan + exec time, jaw openings, outcome), `loop_summary.json` (verdict, attempts, retries, timing
stats), `summary.{txt,json}` (scorer checks as task 4 + clean log + video; `gt_track` = scorer-side object positions
at 2 Hz for diagnosis), `episode.mp4`, `cap<k>/` (RGB-D, masks, overlays, `perception.json`, renders).
`tools/tests/check_no_gt.py` fails if the loop / planner / perception code mentions a sim GT API (run by the test).
`LOOP_INJECT=plate:0.04` (probe) shifts the plate estimate on its first attempt to exercise failure detection.

## Skills for a task planner (`./run.sh skill ...`, task S)

The loop above as callable skills in a registry (`skills/`): `describe_scene`, `pick_{bowl,plate,cup}_place_in_tub`,
`go_home`, each with a JSON-schema tool description (LLM tool format) and a structured result (success, failure
code, retries, timings, perception postcondition). `./run.sh skill-sim [LAYOUT]` + `./run.sh skill call NAME`,
scored episodes with `./run.sh skill-test`. See [tasks/skills/README.md](tasks/skills/README.md). The red cup
(`perception/object_models/cup/`, 9 x 9.5 cm, 120 g, rim pinch like the bowl) can stand on the plate (`--layout cup_on_plate`).

## Asset pipeline (articulated URDF -> SDF)

`asset_pipeline/urdf_to_gz.py INPUT OUT_DIR [--config cfg.yaml] [--name NAME]`
turns a URDF (or a Habitat `*.object_config.json`, wrapped in a one-link
URDF) into `OUT_DIR/<name>/` with `model.sdf`, `model.config`, `meshes/` and
`manifest.json` (links, live joints with their model-frame origin/axis/limits,
handle boxes, AABB). It runs in the image (CoACD + trimesh are in the last
Dockerfile layer). What it does:

- sanitises the URDF text (e.g. `size="0.617 0.145, 0.894"`), drops empty root links;
- joints: per-joint `mode: live|fixed` (fixed = locked, optionally at a `position`),
  limits, `damping` and `friction` (-> MuJoCo frictionloss), `effort` -1 (unlimited);
  defaults: revolute 1.0 N·m·s/rad + 0.5 N·m, prismatic 10 N·s/m + 2 N;
- collisions: URDF primitives kept; a mesh file with several parts is taken as a
  ready-made convex decomposition and split; a single non-convex mesh goes through
  CoACD; box-like pieces (hull/OBB volume >= 0.9) become box primitives; every
  remaining piece is its own `.obj` (gz-physics#1162). Extra handle boxes (with an
  optional visual) come from the config;
- inertia: a dummy (1.0) or missing URDF inertia is recomputed from the collision
  volumes with the link's mass (COM too); visuals: `.glb` copied as is, other formats
  converted to `.glb`;
- `up_axis: y` turns Y-up sources (Habitat) Z-up; the lowest collision point goes to z = 0;
  `fix_to_world` adds a fixed joint to `world`; `self_collide` is false.

Per-object settings go in a YAML config (`--config`); the primitive cup
(`asset_pipeline/primitives/cup_cylinder.urdf`, `configs/cup_cylinder.yaml`) is a
small example. `asset_pipeline/load_test.py` load-tests a generated model alone
(headless, MuJoCo). A model whose collisions are meshes can be included only once
per world (the mesh files would be shared: gz-physics#1162); generate a copy with
`--name`. The PartNet-Mobility options (`scale`, `rename`, `mesh_parts`,
`collision_rules`, `visual_mode`, ...) and the ReplicaCAD / PartNet build scripts
are described in `archive/gz_mujoco_demo/README.md`.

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
- **Noslip solver.** With the default soft contacts the can creeps through the
  fingers at ~4.5 mm/s. `simulation/gz/docker/patches/gz-physics-mujoco-solver-options.patch`
  adds env-var overrides (`GZ_MUJOCO_NOSLIP_ITERATIONS`, `GZ_MUJOCO_CONE`,
  `GZ_MUJOCO_IMPRATIO`), because SDF doesn't expose solver options yet
  ([gz-physics#1119](https://github.com/gazebosim/gz-physics/issues/1119)).
  noslip = 10 removes the creep; elliptic cones / impratio alone did not.
- **Arena size.** The plugin's default MuJoCo arena (~186 KB here) overflowed at ~330 contacts
  (cup pieces in the bin during a bowl grasp: `ERROR: mj_stackAlloc: out of memory`, the sim stops
  stepping for good). `simulation/gz/docker/patches/gz-physics-mujoco-arena-memory.patch` adds `GZ_MUJOCO_MEMORY_MB`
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
  ([gz-physics#1162](https://github.com/gazebosim/gz-physics/issues/1162)),
  so the Panda model uses primitive collisions only.
- Every world with the Panda logs `Nan, Inf or huge value in CTRL at ACTUATOR
  N ... Time = 0.0000` once at load (the can demo too): the plugin's
  `mj_forward` after a recompile (Base.cc) apparently sees stale `ctrl`; MuJoCo zeroes it and
  the plugin clears `ctrl` after every step. `run.sh` allows exactly this line
  (`sim_test.py --allow`).
- Point lights make every headless ogre2 camera image show a white
  screen-space square (the rig world uses directional lights + emissive panels).
- A camera renders only while something subscribes to it: subscribe to images
  only when needed (8 rig streams at 30 Hz cut the RTF from ~0.9 to ~0.1).
- The can lies on its side, so it is grasped across its diameter, level with
  its centre of mass. The upright can failed with the earlier (velocity-servo)
  controller and hasn't been re-tested with the current one.
