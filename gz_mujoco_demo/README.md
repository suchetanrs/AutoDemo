# Panda can-on-plate with Gazebo + MuJoCo physics

A Franka Panda picks up a can and puts it on a plate in Gazebo Sim, with
MuJoCo as the physics engine (`gz-physics-mujoco-plugin`).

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
| `scripts/pick_place.py` | Driver: starts the MP4 recording, unpauses, relays the controller's status |
| `worlds/kitchen.sdf` | Articulated kitchen (no robot): room, ReplicaCAD fridge, kitchen_counter (1 live drawer), table, cup on a fridge shelf |
| `scripts/kitchen_test_system.py`, `scripts/kitchen_test.py` | Scripted kitchen scene test (in-loop efforts + checks) and its driver (MP4, PASS/FAIL per check) |
| `worlds/kitchen_robot.sdf` | The kitchen plus the mobile Panda at the room centre; camera sees counter, fridge and table |
| `scripts/mobile_panda.py` | Mobile Panda: constants (`MOUNT_Z` etc.), kinematics + IK with a base pose, per-step `Action`/`ActionSeq`, `Plan` builder, in-loop effort `Controller` |
| `scripts/mobile_panda_smoke_system.py` | Robot smoke test in the kitchen (drive, reach, gripper + checks) |
| `scripts/mobile_panda_skills.py` | Reusable skills (handle grasp + door arc, drawer grasp + pull, cup pick/place) as `Plan` builders, scene geometry, test scenarios (no Gazebo needed) |
| `scripts/scene_state.py` | Save / restore / compare the whole sim state from a Python system |
| `worlds/kitchen_skills.sdf`, `scripts/mobile_panda_skill_system.py` | Skill tests, reset-to-state and replay tests (`./run.sh skill ...`) |
| `run.sh` | Launcher |
| `asset_pipeline/` | URDF / Habitat object -> Gazebo SDF model for the MuJoCo plugin (see below) |
| `asset_pipeline/make_room.py` | Kitchen room model (`walls`): wall collisions + visual-only shell, decor, lights, CC0 textures (see Kitchen room visuals) |
| `assets/` | Git-ignored: downloaded third-party assets and the models generated from them |

## Run

```bash
./build_gz.sh        # first time ~10 min; afterwards only changed files recompile
./build_gz.sh --packages-select gz-physics   # extra args go to colcon
./build_gz.sh image  # rebuild only the dependency image (rarely needed)
./run.sh             # Gazebo GUI on your desktop, MP4 -> output/can_on_plate.mp4
./run.sh headless    # no GUI, MP4 only
./run.sh shell       # poke around inside the container
./run.sh kitchen     # kitchen scene test with the GUI (./run.sh kitchen headless: no GUI)
./run.sh kitchen_test   # = ./run.sh kitchen headless; exit code 0 = all checks pass
./run.sh kitchen_robot  # mobile Panda smoke test in the kitchen (GUI; add headless for none)
./run.sh kitchen_robot_test   # = ./run.sh kitchen_robot headless; exit code = verdict
./run.sh skill <fridge_handle|drawer_pull|cup_pick_place|reset_test|replay_test> [headless]
./run.sh episode <fridge|drawer> [headless]
```

Fresh-clone steps for the kitchen (ReplicaCAD download command, asset build)
and a table of every mode with its outputs, wall time and exit code: root
`README.md`, "Running the kitchen scenes".

`scripts/panda_plan.py` plans the motion without Gazebo. Demo code (`scripts/`,
`worlds/`, `models/`) is mounted too, so editing it needs no rebuild at all.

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

The ReplicaCAD kitchen (fridge, kitchen_counter with one live drawer, table_01,
cup) is built from `assets/replicacad/` (download: root `README.md`) into `assets/generated/` and each model
is load-tested alone (5 s headless, MuJoCo) with:

```bash
asset_pipeline/make_replicacad.sh              # add --snapshot for one PNG per model
```

Use the models with `GZ_SIM_RESOURCE_PATH=/demo/assets/generated` and
`<include><uri>model://fridge</uri></include>`. Per-object settings are in
`asset_pipeline/configs/`. The ReplicaCAD cup is 11 cm wide (too wide for the
Panda), so `cup` is the primitive `asset_pipeline/primitives/cup_cylinder.urdf`.
A model whose collisions are meshes can be included only once per world
(the mesh files would be shared: gz-physics#1162); generate a copy with `--name`.

Options for PartNet-Mobility-like sources (all off by default, so the
ReplicaCAD output is unchanged): `scale` (uniform: meshes, origins, prismatic
limits), `rename` (links/joints to role names), `mesh_parts: merge` (an OBJ's
`usemtl` groups are one mesh, not a convex decomposition),
`links.<n>.collision_rules` (by visual name or file glob, first match wins:
`drop`, `box` = AABB in the link frame, `hull`, `coacd`, `split`; `merge: true`
processes all matches once, e.g. one CoACD per link), `links.<n>.boxes` (extra
collision boxes), `frame: model` on handles/boxes (given in the final model
frame), and `visual_mode: copy` (OBJ visuals copied with their `.mtl` and
textures instead of converted to glb: the image has no PIL, so the glb
conversion loses textures). The PartNet-Mobility fridge (11211) and cabinet
(46452), as `fridge` and `kitchen_counter`, are built from
`assets/partnet_mobility/dataset/` into `assets/generated_partnet/` with:

```bash
asset_pipeline/make_partnet.sh                 # add --snapshot for one PNG per model
```

Configs `configs/partnet_fridge.yaml` / `partnet_cabinet.yaml`: x0.924 (1.75 m)
and x0.664 (0.90 m), front turned to +x, wire racks as one 1 cm box each (rods
dropped), handle meshes replaced by bar/standoff boxes, drawer travel limited to
0.35 m, cabinet door locked, masses set (fridge door 8 kg, drawer 3 kg). The
fridge carcass is plain box walls: CoACD of the frame bulged 27-45 mm into the
cavity. The download is treated as data (`python3 -I`, text parsing and file
copies only). Use `./run.sh <kitchen mode> --assets partnet` (see the root `README.md`).

## Kitchen room visuals

All six `worlds/kitchen*.sdf` include `model://kitchen_room_<set>` under the
model name `walls` (`assets/generated/kitchen_room_{replicacad,partnet}/`,
written by `asset_pipeline/make_room.py`, which run.sh calls before every
kitchen mode). Its single link holds the three wall collisions of the old
inline `walls` model unchanged; everything else is `<visual>` or `<light>`, which
the MuJoCo plugin never sees (it builds geoms from `<collision>` only), so
physics, episodes and recorded actions are unchanged. Contents: oak floor,
plaster walls and a 2.8 m ceiling as OBJ quads with tiled UVs (SDF has no UV
scale), subway-tile backsplash and green upper cabinets over the counter
(per asset set: ReplicaCAD 3.1 m run, PartNet one 0.78 m unit), white
baseboards, a window with an emissive pane on the north wall, a rug under the
table, and ceiling lamps with warm, unshadowed spot fill lights. The world keeps
the shadow-casting sun; ambient 0.45. Decor sits against the walls (x < -2.64
on the west wall) or flat on the floor, away from the robot's paths and the
cameras.

Render settings: ogre2, headless EGL, scene camera 1280x720 at 30 fps (sim
time) with `<anti_aliasing>2</anti_aliasing>` (SDF default 4 is about 2x the
render cost; 0 shows jagged edges). Shadows: sun only (PSSM). Not available
headless here: a custom sky cubemap (gz-sim ignores `cubemap_uri`), SSAO.
Textures: ambientCG CC0 sets pinned by ID and zip sha256 in `make_room.py`,
downloaded once to `assets/textures/` (git-ignored; only the three 1K JPG maps
are read from each zip). Offline or on a checksum mismatch: plain colours and
one warning line. `python3 asset_pipeline/make_room.py --offline` never
downloads.

## Kitchen scene test

`worlds/kitchen.sdf` loads the generated models (`assets/generated/`, built by
`asset_pipeline/make_replicacad.sh --no-test` if missing) in a 6 x 6 m room:
the counter on the west wall (drawer handle ~(-2.29, 0.29, 0.72)), the fridge on
the north wall facing south (top door handle ~(-1.19, 2.24, 1.12), door swings
west), the free table at (1.5, -0.5), and the cup on the fridge shelf at z 1.20.
About 1.5 m of floor is free in front of each. `scripts/kitchen_test_system.py`
runs in the sim loop: rest closed (1-11 s), 2 N·m on the top door hinge and 5 N
on the drawer to their upper limits (11-15 s), released (15-25 s), pushed closed
(25-29 s), rest (29-35 s). It checks limit reached/overshoot, rest drift and
peak joint speed (jitter), cup displacement and that it stays in the fridge,
peak body speed and contact penetration (contact sensors on cup and table).
`./run.sh kitchen_test` prints PASS/FAIL per check, writes
`output/kitchen/summary.{json,txt}` and `output/kitchen_test.mp4`;
set `KITCHEN_METRICS_DIR=/abs/path` to also copy the summary there.
Door/drawer never touch their own carcass: `self_collide` false makes the plugin
exclude all body pairs within a model.

## Mobile Panda in the kitchen

`gen_panda_sdf.py ... models/mobile_panda --mobile` (run by `./run.sh kitchen_robot`)
puts the same Panda + Franka Hand on a virtual holonomic base: `base_x`
(prismatic), `base_y` (prismatic), `base_yaw` (revolute) from the world, then
`base_link`, a 0.5 x 0.5 m box chassis 5 mm above the floor (the joints carry
its weight), with `panda_link0` fixed at `MOUNT_X` = 0.12 m ahead of the base
centre and `MOUNT_Z` = 0.60 m up. The model sits at the world origin, so the
base joint values are the base's world x, y, yaw. Every robot link has a contact
sensor. Base damping is in the SDF (1000 N·s/m, 150 N·m·s/rad); the controller
adds P on (x, y, yaw) plus damping feed-forward, clamped in Python.

`scripts/mobile_panda.py`: a robot command is one `Action` per 1 ms step (base
target + velocity, arm joint targets + velocities, finger opening + max force).
`Plan` builds an `ActionSeq` from moves (`drive`, `arm_joints`, `arm_pose` with
IK, `gripper`, `hold`), base then arm, never both; an `ActionSeq` saves/loads
as `.npz` and replays step by step. `Controller.apply(ecm, action)` uses the
can demo's arm and finger laws (`pick_place_system.arm_torques` / `finger_forces`).

Horizontal grasps (fridge handle, drawer bar): put the target about 45 deg to
the side of the arm's forward axis (`base_for_reach(p, heading, bearing=0.785)`).
Straight ahead, pointing the hand forward needs q6 ~ 4.5 rad (limit 3.75), and IK
only finds flipped-wrist solutions near the joint limits.

`./run.sh kitchen_robot_test`: 10 s rest, gripper close/open, drive 1 m in front
of the fridge, the counter and the table, reach near the fridge handle (z 1.15),
the drawer bar and above the table. Checks base/TCP errors, rest drift, robot
contacts, clearance to the furniture boxes, body speed and penetration; writes
`output/kitchen_robot/summary.{json,txt}`, `smoke_actions.npz` and
`output/kitchen_robot_test.mp4`.

## Mobile Panda skills, reset and replay

`./run.sh skill <name> [headless]` runs one scenario in a fresh gz process
(`worlds/kitchen_skills.sdf`, `$SKILL` selects it) and writes
`output/skill_<name>/summary.{json,txt}`, `actions.npz` (the Action applied at
every step), `initial_state.npz`, `final_state.npz` and `output/skill_<name>.mp4`
(a close-up camera: run.sh writes a copy of the world with the camera moved to
`output/skill_<name>/kitchen_skills.sdf`). Exit code = verdict.

- `fridge_handle`: pinch the top door handle at z 1.15 (fingers towards the
  door), pull the door 8 deg along its arc around the hinge (the hand turns
  with the door), hold, release. Checks finger contact, slip of the handle in
  the hand, door angle, and arm clearance to the fridge with the door open.
- `drawer_pull`: pinch the bar with the hand rolled 90 deg, pull 15 cm, release.
- `cup_pick_place`: the cup starts on the table (moved there at the first
  step), top-down pinch, lift 15 cm, hold 2 s, place 18 cm west, release;
  checks lift, tilt <= 15 deg and speed < 2 cm/s over the last 2 s.
- `reset_test`: `cup_pick_place`, saving the scene mid-carry and restoring it
  1.5 s later; compares the restored state with the saved one, and the rerun
  from it with the original run.
- `replay_test`: records a `drawer_pull` run, then replays its `actions.npz`
  in a second process from the same initial state and compares final states.

Grasps are friction grasps (12 N per finger, MuJoCo friction 1.0, noslip on);
no weld. Skills append moves to a `Plan` and return their targets, so episodes
can chain them (`mobile_panda_skills.scenario` shows how).

Reset (`scene_state.py`): gz-sim's reset only goes to t = 0, so a snapshot
(every link pose/velocity, every joint position/velocity) is restored with
`Joint.reset_position/reset_velocity` for all joints and `set_world_pose_cmd` +
link velocity commands for free models (cup, table); the controller is
stateless, so only the action index is rewound. Not restored: MuJoCo's solver
warm start and other internal `mjData`, so the rerun is close but not
bit-identical. Two plugin/gz-sim quirks are handled there: a `WorldPoseCmd` is
applied on two consecutive steps, and the plugin writes a free body's
angular-velocity command in the wrong frame.

## Kitchen episodes

`./run.sh episode <fridge|drawer> [headless]` runs one episode in a fresh gz
process (a copy of `worlds/kitchen_skills.sdf` with `mobile_panda_episode_system`
and a camera on the action, written to `output/episode_<name>/`) and saves
`output/episode_<name>.mp4`. Exit code = verdict; PASS/FAIL per check in
`output/episode_<name>/summary.txt` (`KITCHEN_METRICS_DIR` copies it).
Episodes are skill chains in `scripts/kitchen_episodes.py` (targets from the
models' manifests, so another asset with a manifest re-runs them).

- `fridge` (<= 90 s sim): drive from the room centre, pinch the top door
  handle, then turn the whole robot about the hinge with the door (the arm
  keeps the TCP on the door's arc, the base also shifts 15 cm east to clear
  the counter) to 64 deg; hold, release (friction keeps the door open);
  pinch the cup on the 1.2 m shelf from the side (horizontal hand; a top-down
  hand doesn't fit under the next shelf), lift 3 cm, pull it out, drive to
  the table, put it down 10 cm inside the west edge, release.
- `drawer` (<= 45 s sim): drive to the counter, pinch the bar, pull 19 cm,
  release, back off; the drawer must stay >= 15 cm open.

Checks: door >= 60 deg over a 1 s hold and until the cup is out, handle /
cup slip in the hand, cup outside the fridge, cup on the table upright
(tilt <= 15 deg) and still (< 2 cm/s) for 2 s with the fingers off it, drawer
>= 15 cm after the release, sim-time budget, plus the skill tests' physics
checks (peak body speed < 5 m/s, penetration < 1 cm, no robot contacts other
than the fingers on the grasped object). Friction grasps only.

## Fast mode (opt-in, episodes and skills)

`./run.sh episode fridge headless --step 0.005 --rtf 2.5` runs with a 5 ms
physics step and real-time factor 2.5 (`--rtf 0`: as fast as possible).
`--fps <n>` sets the camera and mp4 rate in sim time (default 30; the mp4
still plays at real speed). `KITCHEN_STEP`, `KITCHEN_RTF`, `KITCHEN_FPS` in the
environment do the same. Outputs get a `_step<ms>ms` suffix
(`output/episode_fridge_step5ms.mp4`). Without these options nothing changes.

What fast mode changes:
- The world copy gets `<max_step_size>` and `<real_time_factor>` from the
  options (`sed` on the copy run.sh writes; the worlds in `worlds/` are not
  touched). The step must be a multiple of 1 ms.
- Actions stay on the 1 ms grid: step n applies the action at sim time t, so
  the sequence is resampled by sim time, and every check window, hold, span and
  the end are moved to the first step at or after their 1 ms index
  (`grid()` in `scripts/mobile_panda_skill_system.py`). Contact windows are
  in sim time already.
- Fingers: the coupled-finger law's explicit centring D is unstable above
  ~3 ms (free fingers threw the cup out at 4 ms). Up to 6 ms the centring D is
  dropped (the SDF damping is implicit) and the squeeze D is cut at 6 ms; above
  6 ms an implicit centring law is used (`mp.finger_forces_dt`). It is stable
  but too soft against the held handle, so 8 and 10 ms fail.
- Gravity compensation uses `mp.gravity_torques_fast` (same torques to 1e-14,
  10x faster). The arm and base gains are unchanged.
- Rendering: the image has no NVIDIA EGL vendor file, so headless rendering
  falls back to Mesa llvmpipe on the CPU, and the mp4 is encoded with libx264.
  Together that is ~95 ms per frame, more than the physics. Fast mode adds
  `docker/egl/10_nvidia.json` (Mesa as fallback) and NVENC
  (`GZ_VIDEO_ALLOWED_ENCODERS=NVENC`). `KITCHEN_FAST_RENDER=0` turns this off.
- The noslip iterations (10) and MuJoCo solver settings are unchanged. Contacts
  stay rigid enough up to 10 ms (MuJoCo's default solref time constant is 20 ms).
- `KITCHEN_PROFILE=1` adds per-step timings and the RTF to the summary
  (`extra.profile`).

Fridge episode on a laptop (RTX 5060 Laptop GPU), RTF = sim time / wall time:
1 ms default 0.26; fast mode, `--rtf 0`: 2 ms 1.00, 4 ms 1.63, 5 ms 1.89, 6 ms 2.08
(all 13/13, door/cup/penetration numbers as at 1 ms); 8 ms 2.42 and 10 ms 2.74
fail (handle slips ~5 cm, cup knocked over). With `--fps 15`: 6 ms 2.62 (13/13);
`--rtf 2.5` gives 2.41, because gz-sim's throttle doesn't catch up after the
slow render steps. The drawer episode and `--assets partnet` fridge also pass at
6 ms / 15 fps (RTF 2.4).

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
  the plugin clears `ctrl` after every step. `kitchen_robot_test` allows exactly
  this line (`kitchen_test.py --allow`).
- The can lies on its side, so it is grasped across its diameter, level with
  its centre of mass. The upright can failed with the earlier (velocity-servo)
  controller and hasn't been re-tested with the current one.
