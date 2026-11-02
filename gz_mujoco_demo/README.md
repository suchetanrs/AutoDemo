# Panda can-on-plate with Gazebo + MuJoCo physics

A Franka Panda picks up a can and puts it on a plate in Gazebo Sim, with
MuJoCo as the physics engine (`gz-physics-mujoco-plugin`).

AutoDemo keeps only the Gazebo + MuJoCo base here. The kitchen, mobile Panda
and ReplicaCAD / PartNet / room tooling of the original repo
(suchetanrs/roscon_in_2026_submission @ bb9cfdb) were moved to
`../archive/gz_mujoco_demo/` (with their README sections and the full original
`run.sh`).

## Why it's built from source

The MuJoCo plugin, presented at ROSCon 2025, exists only on `gz-physics` **main**
as of 2026-11-01. No released Gazebo (Jetty / gz-physics 9 or older) ships it.
So `build_gz.sh` builds the unreleased **Gazebo Kura** collection from source
(gz-sim 11, gz-physics 10, all `main` branches). Commits are pinned in
`docker/kura.repos`. gz-physics vendors and builds MuJoCo 3.11.0 itself.

## Layout

| Path | What |
|---|---|
| `docker/Dockerfile` | Ubuntu 24.04 image with build/run **dependencies only** |
| `docker/kura.repos`, `docker/patches/` | Pinned Kura sources; optional local patches (applied once by `build_gz.sh`) |
| `build_gz.sh` | Builds Gazebo into `gz_ws/` on the host (mounted at `/opt/gz_ws`); incremental + ccache |
| `gz_ws/` | Workspace: `src/` (editable), `build/`, `install/`, `.ccache/`. Not baked into the image |
| `scripts/gen_panda_sdf.py` | Generates `models/panda` from `franka_description` (Apache-2.0). Visuals use the original meshes; collisions are primitives only (capsules/boxes) |
| `worlds/can_on_plate.sdf` | Table, Panda, can lying on its side (r 3 cm, h 10 cm, 250 g), plate with a rim, GPU scene camera with video recorder |
| `scripts/panda_plan.py` | Panda kinematics, IK and min-jerk Cartesian plan (no Gazebo needed) |
| `scripts/pick_place_system.py` | gz-sim Python system: runs the plan inside the sim loop every 1 ms step, checks success |
| `scripts/pick_place.py`, `scripts/headless_test.sh` | Original minimal driver: starts the MP4 recording, unpauses, relays the controller's status (exit code = verdict) |
| `scripts/sim_test.py` | Generic PASS/FAIL driver used by `run.sh` (was `kitchen_test.py`): MP4, status relay, gz / MuJoCo log scan, `summary.{json,txt}` |
| `scripts/scene_state.py` | Save / restore / compare the whole sim state from a Python system |
| `run.sh` | Launcher |
| `asset_pipeline/` | URDF / Habitat object -> Gazebo SDF model for the MuJoCo plugin (see below) |
| `assets/` | Git-ignored: downloaded third-party assets and the models generated from them |

## Run

```bash
./build_gz.sh        # first time ~10 min; afterwards only changed files recompile
./build_gz.sh --packages-select gz-physics   # extra args go to colcon
./build_gz.sh image  # rebuild only the dependency image (rarely needed)
./run.sh             # Gazebo GUI on your desktop, MP4 -> output/can_on_plate.mp4
./run.sh headless    # no GUI, MP4 only
./run.sh shell       # poke around inside the container
```

`./run.sh` / `./run.sh headless` print PASS/FAIL per check and write
`output/can_on_plate/summary.{json,txt}` and `gz_sim.log`; exit code 0 = PASS.

`scripts/panda_plan.py` plans the motion without Gazebo. Demo code (`scripts/`,
`worlds/`, `models/`) is mounted too, so editing it needs no rebuild at all.

## Bimanual PiperX rig (`./run.sh rig`)

The BiManualRig in sim: two AgileX PiperX followers with parallel grippers and
wrist cameras, the lightbox, the arm stands and the scene camera. No objects yet.

| Path | What |
|---|---|
| `rig_description/` | Copied read-only from the rig repo (cbot-autonomy-dev `RAA-531_BiManualRig` @ 0308a6a, tf_publisher @ 1d755a0): `urdf/bimanual_rig.urdf.xacro`, `urdf/piper_x/piper_x_follower.xacro`, `urdf/bimanual_rig.urdf` (expanded; identical to a local `xacro` run), `meshes/` (AgileX agx_arm_urdf, MIT, licence alongside). `cameras.yaml`: intrinsics + sources |
| `scripts/piperx_kin.py` | URDF parser, FK, merged bodies, gravity compensation (numpy only) |
| `scripts/gen_piperx_rig.py` | Generates `models/piperx_rig/` and `worlds/piperx_rig.sdf` (git-ignored) from `rig_description/`. CoACD pieces are cached in `models/.piperx_collision_cache/` (first run ~80 s) |
| `scripts/piperx_rig_system.py` | In-sim controller (1 kHz): joint-position servo, gripper, command topics, `/piperx/state` |
| `scripts/rig_test.py` | PASS/FAIL test + frame dump (used by `./run.sh rig`) |
| `scripts/rig_compare.py` | Host-side (PIL) sheet: real screenshots vs sim frames |
| `scripts/piperx_bridge.py` | UDP JSON <-> gz-transport bridge for the MoveIt container (task 3, see `moveit/README.md`) |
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

`<arm>` = `left` | `right`. Start: both arms at the rig's home
(`arms_ll.yaml`: `[-0.02455, 0.67188, -0.43991, -0.05667, -0.051138, 0.006405]`), gripper closed.

**Cameras** (gz topics mirror camera_hal names; `camera_info` next to each image):

| Camera | Mount | Colour | Depth |
|---|---|---|---|
| `cam_335lg` (Gemini 335Lg) | world, URDF pose (0.30 m behind, 0.90 m up, 41 deg down) | `/cam_hal/cam_335lg/color/image` 1280x720 | `/cam_hal/cam_335lg/depth/image` 848x480, 0.34-6 m |
| `cam_305g` (Gemini 305g) | left wrist (URDF mapping, unverified on hardware) | `/cam_hal/cam_305g/color/image` 848x480 | `/cam_hal/cam_305g/depth/image` 848x480, 0.04-1 m |
| `cam_305g_b` (Gemini 305g) | right wrist (URDF mapping, unverified on hardware) | `/cam_hal/cam_305g_b/color/image` 848x480 | `/cam_hal/cam_305g_b/depth/image` 848x480, 0.04-1 m |

Sensors sit on the URDF `<camera>_depth` optical frames, colour co-located with
depth (the real colour/depth baseline is not modelled). Intrinsics (`fx fy cx cy`)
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
the world). Not in the URDF, guessed from the screenshots: the bench under the
stands (top at z = 0), the front rail (visual), colours, lights, the office floor
0.75 m below.

## Motion planning: MoveIt 2 (`./run.sh moveit-test`)

MoveIt 2 (ROS 2 Jazzy) in its own image plans for both arms (collision-aware, arm-arm
included) and executes in this sim through `scripts/piperx_bridge.py` (UDP JSON <->
gz transport). Python API, config, reachability and the test: [`moveit/README.md`](moveit/README.md).

```bash
./run.sh moveit-build   # once
./run.sh moveit-test    # PASS/FAIL, output/moveit_test/summary.txt
./run.sh moveit-sim     # sim + bridge; then ./run.sh moveit-shell for the API
```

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
are described in `../archive/gz_mujoco_demo/README.md`.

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
  fingers at ~4.5 mm/s. `docker/patches/gz-physics-mujoco-solver-options.patch`
  adds env-var overrides (`GZ_MUJOCO_NOSLIP_ITERATIONS`, `GZ_MUJOCO_CONE`,
  `GZ_MUJOCO_IMPRATIO`), because SDF doesn't expose solver options yet
  ([gz-physics#1119](https://github.com/gazebosim/gz-physics/issues/1119)).
  noslip = 10 removes the creep; elliptic cones / impratio alone did not.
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
