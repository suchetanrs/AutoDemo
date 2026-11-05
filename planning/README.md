# MoveIt 2 planning for the bimanual PiperX rig (task 3)

Collision-aware motion planning for both PiperX arms with MoveIt 2 (ROS 2 Jazzy, in
its own Docker image, like the real rig), executed in the ROS-free Gazebo + MuJoCo
sim (`../run.sh rig`) over a small UDP bridge.

```
 piperx-moveit-jazzy (ROS 2 Jazzy)           gz-kura-mujoco (no ROS)
 ┌──────────────────────────────┐   UDP     ┌────────────────────────────────────┐
 │ piperx_moveit.api            │ 47100 ──▶ │ simulation/bridge/piperx_bridge.py           │
 │  MoveItPy: OMPL / Pilz, KDL  │           │   -> /piperx/joint_traj, joint_cmd, │
 │  planning scene (URDF+SRDF)  │ ◀── 47101 │      gripper_cmd, record_video      │
 │  /joint_states (from sim)    │  state    │   <- /piperx/state (50 Hz JSON)     │
 └──────────────────────────────┘           │ piperx_rig_system.py: plays the    │
        host networking, localhost          │   trajectory in-loop (1 kHz, sim t) │
                                            └────────────────────────────────────┘
```

## Run

```bash
./run.sh moveit-build        # once: docker build -t piperx-moveit-jazzy planning/docker
./run.sh moveit-test         # headless sim + bridge + test; PASS/FAIL, exit code = verdict
                             # output/moveit_test/summary.{txt,json}; SIM_METRICS_DIR copies them;
                             # MOVEIT_VIDEO=1 also records output/moveit_test.mp4
./run.sh moveit-sim [gui]    # sim + bridge only (terminal 1), then
./run.sh moveit-shell        # terminal 2: shell in the MoveIt image, cwd = repo root (/demo)
```

In the shell (or any script run in the image from the repo root; the robot is a RobotExecutor, execution/interfaces.py):

```python
import math
from planning.piperx_moveit.api import PiperXMoveIt, top_down, tilted
from simulation.backends import make                   # sim backend (UDP bridge); real: real_rig.backends
camera, robot = make(unpause=True)                     # unpauses the sim on first use
rig = PiperXMoveIt(robot)
r = rig.plan_and_execute("left", top_down(0.30, 0.10, 0.15, yaw=0.0))
r["ok"], r["error"], r["final_joint_err"]
rig.plan_and_execute("right", tilted(0.50, -0.50, 0.42, 45, -45))   # over the bin
rig.plan_and_execute("right", joints=[0.3, 1.4, -1.2, 1.5, 0.0, -1.3])
rig.plan_and_execute("left", top_down(0.30, 0.10, 0.05), planner="lin")  # straight down
rig.plan_and_execute_both(top_down(0.30, 0.15, 0.18), top_down(0.30, -0.15, 0.18))
rig.plan_and_execute_both("home", "home")
rig.gripper("left", 0.08); rig.gripper("left", 0.0)    # jaw opening [m]; returns the reached width
rig.add_box("bin", (0.62, -0.50, 0.15), (0.35, 0.40, 0.30)); rig.remove_object("bin")
```

| Call | What |
|---|---|
| `plan(arm, goal \| joints=, planner="ompl"\|"lin")` | `(trajectory, info)`; nothing moves |
| `plan_both(left_goal, right_goal)` | one `both_arms` trajectory |
| `execute(traj)` | sends it, waits for the end + settling; `final_joint_err`, recorded `history` |
| `plan_and_execute(...)`, `plan_and_execute_both(...)` | both; result dict (`ok`, `error`, `plan_s`, `traj_duration_s`, `final_q`, `final_joint_err`, ...) |
| `ik(arm, pose)` | collision-free IK nearest to the current joints, or `None` |
| `fk(arm, q)`, `sim_state()`, `q(arm)` | TCP pose; latest `/piperx/state` dict |
| `colliding(robot_state, padded=True)`, `path_collisions(history)` | full-robot collision checks |
| `add_box`, `remove_object` | extra obstacles (planning scene only, not the sim) |
| `gripper(arm, width)`, `send_joints_raw(arm, q)` | gripper; raw joint target (no planning) |

Goals: a pose `(x, y, z, qw, qx, qy, qz)` of `<arm>_tcp` in the rig/world frame (lightbox
floor, midway between the bases; x into the lightbox, y to the left arm, z up), six
joints, or `"home"` (arms_ll.yaml home). TCP axes: z = approach (out of the jaws), x =
finger closing direction. `top_down(x, y, z, yaw)`: approach straight down, fingers
closing along world `(cos yaw, sin yaw, 0)`. `tilted(x, y, z, pitch_deg, heading_deg,
roll_deg)`: approach along `heading` pitched `pitch_deg` below horizontal.

Pose goals: collision-aware IK first (24 seeds around the current joints, nearest
solution; the pose turned 180 deg about the approach axis is the same parallel-jaw grasp
and is accepted too), then OMPL RRTConnect in joint space with the other arm, at its
current sim state, as an obstacle. `planner="lin"`: Pilz LIN (straight TCP line, for
approach / retreat). Trajectories: MoveIt time-parameterisation (TOTG; 1 rad/s, 2 rad/s²
per joint, `config/joint_limits.yaml`). Joint-space goals are planned as given.

## Configuration (`config/`, `piperx_moveit/config.py`)

- URDF: `../rig_description/urdf/bimanual_rig.urdf` (the rig's calibrated URDF; same file
  the sim is generated from), rewritten on load: `package://tf_publisher/` meshes ->
  `file://` paths, plus the bench under the stands (as in the sim world, guessed in T2),
  lightbox walls/back/roof padded 1 cm inward (the floor is not).
- `piperx_rig.srdf` (generated by `python3 -m planning.piperx_moveit.gen_srdf`, 50000 samples):
  groups `left_arm` / `right_arm` (chain `<arm>_base_link` -> `<arm>_tcp`), `both_arms`,
  `left_gripper` / `right_gripper` (joint `<arm>_gripper`, the fingers mimic it), end
  effectors `<arm>_hand`, states `home`, `open`, `closed`. Disabled collision pairs:
  Rigid (same rigid body) 41, Adjacent 16, Default 2 (closed fingers), Never 64 — Never/
  Always/Default only within one arm. Pairs between the two arms and between an arm and
  the lightbox/bench/stands are always checked (the sim does not collide the arms with
  each other, so the planner is the only guard).
- Collision geometry: the URDF meshes (exact, non-convex) for the arms; boxes for the
  lightbox (floor, side walls, back, roof), stands, bench, cameras. Planning padding 1 cm
  on every robot link (`default_robot_padding`): the torque servo lags the planned path by
  up to ~0.05 rad while moving; executed paths are verified with the unpadded geometry.
- IK: KDL (`kinematics.yaml`). pick_ik is installed and gave the same reachability.
- Planners: OMPL (RRTConnect default, RRT*), Pilz (PTP, LIN). Execution is not MoveIt's
  controller manager (the FATAL "moveit_controller_manager not specified" at start-up is
  expected): the API sends trajectories to the sim through the bridge.

## Bridge

`simulation/bridge/piperx_bridge.py` runs next to `gz sim` in the gz image (it has the Kura
gz-transport Python bindings; the Jazzy image has none, and ros_gz is not built for
Kura). JSON over UDP on 127.0.0.1 (both containers use host networking):
state 47101 (every `/piperx/state` message, forwarded as is), commands 47100 (`traj`,
`joint`, `grip`, `unpause`, `record`). A trajectory is ONE message: the controller
(`simulation/rig/piperx_rig_system.py`, topic `/piperx/joint_traj`) interpolates it in-loop
at 1 kHz against sim time and reports `traj: {id, done}` in `/piperx/state`. Streaming
50 Hz `joint_cmd` from outside did not work: commands reached the in-sim Python system
up to seconds late (GIL held almost every physics step), so moves ended short.
The API republishes the sim joints on `/joint_states` (ROS_DOMAIN_ID 73, localhost only
under run.sh) and plans from the sim state it read last.

## Reachability (5/6-DOF question)

The PiperX is 6-DOF, but the hand-tightened limits (J4 -81..+89 deg, J5 +-89, J6 +-163,
J3 <= 0) shrink the dexterous workspace a lot: a top-down TCP needs J4 near +90 deg, at
its limit. Measured with collision-free IK (`python3 -m tools.reachability --arm both`),
see `metrics/regression/reachability.json` in the session folder (before task M: `metrics/t3/`):

Grid x 0.15..0.95, y -0.95..0.75 (0.1 m, between the lightbox side walls), per arm (`--arm both`),
arm bases at (0, +-0.355, 0.015) (task M mounts; the numbers before task M had the bases 11.5 cm higher
at z 0.13, y +-0.375). Fraction of grid points reachable per height, left / right arm:

| TCP orientation | z 0.05 | z 0.15 | z 0.30 | z 0.45 | where (right arm; left = mirror) |
|---|---|---|---|---|---|
| top-down, fingers along x (`yaw=0`) | 18 / 19 % | 12 / 13 % | 0 | 0 | x 0.15..0.45 at z 0.05, x <= 0.35 at z 0.15, y -0.75..+0.15 |
| top-down, fingers along y (`yaw=pi/2`) | 13 / 15 % | 9 / 10 % | 0 | 0 | as above, minus a gap right in front of the arm |
| tilted 45 deg toward +x | 29 / 34 % | 28 / 33 % | 17 / 19 % | 2 / 2 % | x up to 0.65 (z <= 0.15), 0.55 at z 0.30, only x 0.35 at z 0.45 |
| horizontal toward +x | 18 / 22 % | 27 / 33 % | 28 / 32 % | 25 / 28 % | x 0.25..0.75 (z <= 0.30), 0.15..0.65 at z 0.45 |

- Top-down grasps work only in the front band x 0.15..~0.45 m at TCP z ~0.05 (x <= 0.35 at
  z 0.15) and never at z >= 0.30 (before task M: up to z 0.30 close in). Arbitrary yaws may hit
  J6; 0 and 90 deg (with the 180-deg symmetry) cover the band.
- The real layout's plate (0.405, -0.085) is at the edge of the top-down band (divider pinch at
  TCP z 0.033, straight lift only to z ~0.10); the bowl (0.613, -0.323) is beyond it and is
  grasped by a tilted wall pinch (approach ~18 deg from vertical, as on the real rig).
- Nothing beyond x ~0.75 m is reachable at any tested orientation.
- Over the tub (opening centre (0.581, -0.7415), rim z 0.323): no top-down pose; drop poses are
  reachable only with the approach ~30 deg (some 45) below horizontal, heading -60..0 deg, TCP
  x 0.45..0.55, y -0.60..-0.75, z 0.40..0.45, e.g. `tilted(0.50, -0.65, 0.40, 30, -45)` or
  `tilted(0.45, -0.60, 0.40, 45, -30)` (right arm; scan in the regression notes).
- Points within ~5 cm of the padded side walls are never reachable.

## Test (`./run.sh moveit-test`, `piperx_moveit/moveit_test.py`)

10 poses per arm (top-down pre-grasps over the plate area, the real rig's tilted bowl pre-grasp
and two drop poses over the tub for the right arm, a tilted pose, home) + one simultaneous two-arm move: planned and
executed; final joint error < 0.05 rad, TCP within 1 cm / 3 deg, every executed sim state
collision-free (unpadded). Grippers open/close. Rejections: a goal 3 cm inside the
table, a left goal on the right arm's TCP, both arms to the same point (each alone
valid). Avoidance: a virtual wall where the straight joint path collides and the plan
goes over it. Physics: a raw command 6 cm into the floor is stopped by contact, and the
joints lag the setpoint while moving (the arms are torque-driven).
