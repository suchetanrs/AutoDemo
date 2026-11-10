# planning/: task-agnostic motion planning for the bimanual PiperX rig (MoveIt 2 over ROS 2)

A ROS 2 node (`server/node.py`, MoveIt image `piperx-moveit-jazzy`) plans with MoveIt 2 and executes through the rig's
own ROS 2 interface (FollowJointTrajectory / GripperCommand actions, `/left|right/joint_states`; served by the sim,
`simulation/README.md`, or by the real rig: same names). Task code talks to it over ROS 2 actions / services
(`interfaces/`, package `planning_interfaces`) through `client.py` (rclpy only, no MoveIt). Nothing here knows a task
or an object class: arms, poses, jaw widths and scene object ids only. CycloneDDS with `dds_configs/cyclonedds_local.xml`
(`CYCLONEDDS_URI`) like the other containers.

| Part | What |
|---|---|
| `interfaces/` | ament_cmake rosidl package `planning_interfaces` (built into the MoveIt image at /opt/planning_ws) |
| `server/node.py` | the planning node: actions + services below |
| `server/motion.py` | MoveIt core (moveit_py): planning scene, collision-aware IK, OMPL / Pilz plans, allowed contacts, executed-path check |
| `server/rig.py` | the rig interface client: joint states (robot time = their stamps), trajectory + gripper actions |
| `server/scene.py` | perception detections -> asset collision meshes (`assets/<class>/model.json` "collision"), table box |
| `server/config.py`, `config/` | MoveIt configuration (URDF rewrite, SRDF, limits, planners, kinematics, profiles) |
| `client.py` | `PlannerClient`: the API for task code |
| `poses.py` | pose helpers (numpy): `top_down`, `tilted`, `flip`, `back`, `pose7`, `matrix`, `pose_error` |
| `grasps/` | offline grasp generation + `candidates.py` (run time: an object's grasps at its pose, filtered by a caller's rule) |
| `piperx_kin.py`, `robot_description/` | rig kinematics + description (shared with the sim and real_rig/) |

## Run

```bash
./run.sh moveit-build        # once: docker build -t piperx-moveit-jazzy -f planning/docker/Dockerfile planning
./run.sh moveit-test         # rig sim (running) + planning node + tools/tests/moveit_test.py (API client); PASS/FAIL
./run.sh planning-smoke [L]  # a sim layout + perception + node: perceive, load scene, choose a grasp, pre-grasp, grippers
                             # (the task scenes' *-sim modes of run.sh also start the planning node, idle, for task code)
./run.sh moveit-sim          # sim only (terminal 1); then ./run.sh planning (terminal 2) and ./run.sh moveit-shell
./run.sh planning            # the node alone against a running sim / the real rig (PIPERX_PROFILE=real)
```

## API (node `/planning`)

| Name | Type | Fields (request -> result) |
|---|---|---|
| `/planning/move` | action `Move` | `targets[]` (`ArmTarget`: arm left/right; `named` e.g. home, or `joints[6]`, or `pose` of `<arm>_tcp` in world; `allow_flip`; `jaw_width` m, 0 = measured), `linear` (Pilz LIN, one pose target), `speed` (profile kind), `touch_objects[]`, `plan_only`, `planning_time` -> `success`, `message`, `executed`, `plan_time`, `duration`, `final_joint_error`, `final_joints[6 per target]`, `final_poses[]`, `executed_states`, `executed_collisions`; feedback `stage`. Two targets = both arms in ONE synchronized trajectory (both_arms group) |
| `/planning/gripper` | action `Gripper` | `arm`, `width` m, `effort` N/finger (0 = rig default), `speed` m/s (0 = rig default) -> `success`, `width` (measured after settling), `reached_goal`, `stalled` |
| `/planning/choose_grasp` | srv `ChooseGrasp` | `arm`, `object_id` ("" = none), `grasps[]` (TCP poses, best first), `widths[]`, `pre_distance` (0.06), `pre_width` (width + 1 cm), `check_approach`, `timeout`, `assume_arm` + `assume_joints` (check as if that arm were there, e.g. where the other arm will meet this one; what it holds moves with it) -> `success`, `index`, `grasp`, `pre_grasp`, `grasp_joints`, `pre_grasp_joints`, `width`, `tried`. No motion |
| `/planning/load_scene` | srv `LoadScene` | `timeout`, `keep_existing` -> `object_ids`, `table_z`. Latest latched `/perception/detections` (each = its asset meshes at the pose; held objects skipped) + `/perception/scene` table height -> "table" box over the lightbox area |
| `/planning/clear_scene` | srv `std_srvs/Trigger` | every object (held ones too) removed |
| `/planning/add_box` | srv `AddBox` | `id`, `pose`, `size` |
| `/planning/attach`, `/detach`, `/remove_object`, `/get_object` | srv `ObjectOp` | `arm`, `object_id`, `touch_links[]` -> `pose`, `attached_to`. attach = fixed to `<arm>_tcp` where it is now (the hand may touch it); detach = stays in the world where it is now |

```python
from planning.client import PlannerClient           # in the MoveIt image (planning_interfaces); rclpy only
from planning.poses import top_down
from planning.grasps.candidates import candidates
pc = PlannerClient()
pc.load_scene()                                       # once, after perception ran
T = pc.object_pose("obj_1")["T"]
g = pc.choose_grasp("left", "obj_1", candidates("<objects.yaml key>", T, RULE, arm="left"))
pc.open("left", g["width"] + 0.01)
pc.move_joints("left", g["pre_grasp_joints"])         # free (OMPL) to the chosen pre-grasp
pc.move_ee("left", g["grasp"], linear=True, touch=["obj_1"])
pc.close("left", effort=2.0); pc.attach("left", "obj_1")
pc.move_ee("left", lifted_pose, linear=True, speed="lift", touch=["obj_1_support"])
pc.move_both(top_down(0.30, 0.15, 0.15), "home")      # both arms, one trajectory
pc.home()
```

Poses: `(x, y, z, qw, qx, qy, qz)` or 4x4 of `<arm>_tcp` in the world frame (lightbox floor, midway between the arm
bases; x into the lightbox, y to the left arm, z up). TCP axes: z = approach (out of the jaws), x = finger closing
direction; the fingertips are 18 mm past the TCP.

Semantics: every operation first sets the planning scene's robot state from the measured joint states (both arms,
jaws); plans start there. Pose goals are goal constraints (2 mm / 0.01 rad, + the 180-deg twin with `allow_flip`), so
MoveIt's goal sampler solves collision-aware IK; OMPL RRTConnect plans in joint space with the other arm, scene objects
and held objects as obstacles; `linear` = Pilz LIN. Time parameterisation: TOTG (OMPL) / Pilz, scaled by `speed`
(profile). `touch_objects`: the moving hands and what they hold may touch these objects (or robot links, e.g. the other
hand next to this one) during this motion only (a
grasp approach, a lift out of a holder). `jaw_width`: the fingers' opening in this plan's collision checks (plan an
approach with the jaws at the grasp width). After a move the recorded joint states are collision-checked (unpadded):
`executed_collisions`. One scene operation at a time (moves are serialized); gripper goals run in parallel. A failure
returns `success` false + `message`; nothing moves on a failed plan.

## Profiles (`config/profiles.yaml`)

Node parameter `profile` (default `$PIPERX_PROFILE`, else sim):

| | sim | real |
|---|---|---|
| joint-limit margin (MoveIt position bounds = URDF limits shrunk) | 0.10 rad | 0.10 rad |
| speed (time scale of joint + Cartesian limits) | 2.0 | 1.0 |
| joint velocity limit (joint_limits max_velocity) | 2.0 rad/s | 0.30 rad/s (user limit; the rig executor refuses faster) |
| scaling transit / carry / approach / lift / retreat (velocity) | 0.8 / 0.175 / 0.08 / 0.1 / 0.4 | 0.95 / 0.95 / 0.16 / 0.2 / 0.4 |

The margin is a MoveIt joint-limit setting (`has_position_limits` overrides in `robot_description_planning`, built by
`config.planning_limits`), so IK, goal sampling, OMPL and Pilz never get closer than 0.10 rad to a URDF limit (the real
rig's 2026-11-05 J4 problem: a goal 0.061 rad from the limit).

## Configuration (`config/`, `server/config.py`)

- URDF: `robot_description/urdf/bimanual_rig.urdf` (the rig's calibrated URDF; same file
  the sim is generated from), rewritten on load: `package://tf_publisher/` meshes ->
  `file://` paths (`piperx_kin.mesh_path`: PiperX meshes from `ThirdParty/agx_arm_urdf/`), plus the bench (arm table) under the stands (`rig_geometry.json`).
- `piperx_rig.srdf` (generated by `python3 -m planning.server.gen_srdf`, 50000 samples):
  groups `left_arm` / `right_arm` (chain `<arm>_base_link` -> `<arm>_tcp`), `both_arms`,
  `left_gripper` / `right_gripper` (joint `<arm>_gripper`, the fingers mimic it), end
  effectors `<arm>_hand`, states `home`, `open`, `closed`. Disabled collision pairs:
  Rigid (same rigid body) 41, Adjacent 16, Default 2 (closed fingers), Never 64 — Never/
  Always/Default only within one arm. Pairs between the two arms and between an arm and
  the lightbox/bench/stands are always checked (the sim does not collide the arms with
  each other, so the planner is the only guard).
- Collision geometry: the URDF meshes (exact, non-convex) for the arms; boxes for the
  lightbox (floor, side walls, back, roof), stands, bench, cameras. Planning padding 1 cm
  on every robot link (`default_robot_padding`) except the fingers and the lightbox (0, `default_robot_link_padding`:
  fingers grasp right above the table): the torque servo lags the planned path by up to ~0.05 rad while moving;
  executed paths are verified with the unpadded geometry.
- IK: pick_ik (`kinematics.yaml`, global mode, 50 ms), chosen over KDL by the benchmark below; `PIPERX_IK=kdl`
  switches back. TRAC-IK has no Jazzy package (only trac_ik_lib for Kilted / Rolling) and was not built from source.
- Planners: OMPL (RRTConnect), Pilz (LIN, PTP). Execution is not MoveIt's controller manager (the FATAL
  "moveit_controller_manager not specified" at start-up is expected): the node sends each trajectory as ONE
  FollowJointTrajectory goal per arm (both arms' goals together); MoveIt's joint-state monitor is pointed at an unused
  topic (`moveit_py.yaml`): the node sets the state itself (the sim's merged `/joint_states` would race it).
- Gripper speed: GripperCommand has no speed field; the node sets the double parameter `<arm>_gripper_speed` on the node
  `gripper_speed_node` (parameter, default `sim_rig`, the sim's) when it exists, otherwise ignores `speed`.

## IK benchmark (task B, 2026-11-06)

Fixture table scenes (GT poses), every grasp candidate of three objects and its 180-deg twin, the pre-grasp of each IK
hit, Pilz LIN pre -> grasp, and 300 place candidates per object held; one plugin call (50 ms) + planning-scene
collision check, sim profile. Logs: `~/clutterbot/AutoDemo_archive/autodemo/{scripts,metrics}/moveit_only/`.

| | grasp IK (390) | pre-grasp IK | place IK (2700) | Pilz LIN approach |
|---|---|---|---|---|
| KDL | 113 ok, 32.5 ms mean | 75/113, 19.0 ms | 1399 ok, 25.2 ms | 74/75, 35.8 ms |
| pick_ik | 112 ok, 31.2 ms mean | 73/112, 17.9 ms | 1387 ok, 22.3 ms | 73/73, 3.8 ms |

Same reliability (the reachable set decides); pick_ik ~10 % faster per call, ~9x faster inside Pilz LIN.
`choose_grasp` uses 0.15 s per IK and two seeds (pick_ik's random restarts miss collision-free branches).

## Reachability (5/6-DOF question)

The PiperX is 6-DOF, but the hand-tightened limits (J4 -81..+89 deg, J5 +-89, J6 +-163,
J3 <= 0) shrink the dexterous workspace a lot: a top-down TCP needs J4 near +90 deg, at
its limit. Measured with collision-free IK before task B (the tool, tools/reachability.py, was deleted with the custom
IK; results in `~/clutterbot/AutoDemo_archive/autodemo/metrics/regression/reachability.json`), without the 0.10 rad
margin (which shrinks the top-down band further):

Grid x 0.15..0.95, y -0.95..0.75 (0.1 m, between the lightbox side walls), per arm (`--arm both`),
arm bases at (0, +-0.355, 0.015) (task M mounts; the numbers before task M had the bases 11.5 cm higher
at z 0.13, y +-0.375). Fraction of grid points reachable per height, left / right arm:

| TCP orientation | z 0.05 | z 0.15 | z 0.30 | z 0.45 | where (right arm; left = mirror) |
|---|---|---|---|---|---|
| top-down, fingers along x (`yaw=0`) | 18 / 19 % | 12 / 13 % | 0 | 0 | x 0.15..0.45 at z 0.05, x <= 0.35 at z 0.15, y -0.75..+0.15 |
| top-down, fingers along y (`yaw=pi/2`) | 13 / 15 % | 9 / 10 % | 0 | 0 | as above, minus a gap right in front of the arm |
| tilted 45 deg toward +x | 29 / 34 % | 28 / 33 % | 17 / 19 % | 2 / 2 % | x up to 0.65 (z <= 0.15), 0.55 at z 0.30, only x 0.35 at z 0.45 |
| horizontal toward +x | 18 / 22 % | 27 / 33 % | 28 / 32 % | 25 / 28 % | x 0.25..0.75 (z <= 0.30), 0.15..0.65 at z 0.45 |

- Top-down TCPs work only in the front band x 0.15..~0.45 m at TCP z ~0.05 (x <= 0.35 at z 0.15), never at
  z >= 0.30; arbitrary yaws may hit J6; 0 and 90 deg (with the 180-deg symmetry) cover the band.
- Nothing beyond x ~0.75 m is reachable at any tested orientation; points within ~5 cm of the side walls never are.
- Behind the right arm, high (x 0.45..0.55, y -0.60..-0.75, z 0.40..0.45): only with the approach ~30-45 deg below
  horizontal, heading -60..0 deg, e.g. `tilted(0.50, -0.65, 0.40, 30, -45)`.

## Test (`./run.sh moveit-test`, `tools/tests/moveit_test.py`, part of test-quick)

A pure API client: 10 poses per arm + one synchronized two-arm move + both home, executed; final joint error < 0.05
rad, TCP within 1 cm / 3 deg (or its twin), executed states collision-free; grippers open 80 mm / close. Rejections
(plan only, nothing executed): a goal inside the table, a left goal at the right TCP, both arms to one point (each alone
feasible). A box obstacle between two poses (planned around, executed collision-free), Pilz LIN down / up, a box
attached to the hand follows it and stays where detached, `choose_grasp` skips an unreachable candidate, the real
profile's 0.30 rad/s limit.
