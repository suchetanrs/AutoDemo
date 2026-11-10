# simulation/: the rig in Gazebo Kura + MuJoCo, behind the real rig's ROS 2 interface

The sim serves the SAME ROS 2 interface as the real rig (names, types, frames), so a client (MoveIt, the pipeline, a
tool) talks to the sim or to the rig the same way. Everything runs in ONE container, image `gz-kura-mujoco:latest`
(Gazebo Kura + ROS 2 Jazzy + ros_gz, `gz/docker/Dockerfile`), over CycloneDDS.

| Part | What |
|---|---|
| `launch_sim.sh` | brings the sim up inside the container: generate model + world into a temp folder, `gz sim`, `ros_gz_bridge`, `ros/sim_rig.py`, `robot_state_publisher` (/tf); then a command or wait |
| `rig/gen_piperx_rig.py` | rig model + worlds (rig, table_clean, vials; layouts, jitter) from `planning/robot_description/` and `assets/` |
| `rig/piperx_rig_system.py` | in-sim controller (gz Python system, 1 kHz): torque servo + gravity compensation, finger force control (per-command effort cap, centring), trajectory playback against sim time |
| `ros/bridge.yaml` | ros_gz_bridge topics/services: clock, joint states, trajectory command + progress, cameras (lazy), status, world control |
| `ros/sim_rig.py` | the rig's interface on top: FollowJointTrajectory + GripperCommand per arm, `/left|right/joint_states`, compressed camera topics |
| `backends.py` | the pipeline's sim robot backend (`execution/interfaces.py`): a thin ROS 2 client of that interface (MoveIt image); no camera backend (perception reads the camera topics) |
| `ros/rvl.py` | the rig's compressedDepth RVL encoder + raw depth unit per camera (sim_rig, test fixtures) |
| `gz/build_gz.sh` | builds Kura (`ThirdParty/gazebo/ws`) and ros_gz (`ThirdParty/ros_gz/ws`) from source; `image` builds the two image stages |

## Build (once; see `gz/RUN.md`)

```bash
simulation/gz/build_gz.sh image     # gz-kura-mujoco:build (compilers) + gz-kura-mujoco:latest (runtime)
simulation/gz/build_gz.sh           # Gazebo Kura + MuJoCo plugin -> ThirdParty/gazebo/ws (mounted at /opt/gz_ws)
simulation/gz/build_gz.sh ros_gz    # ros_gz_interfaces + ros_gz_bridge against Kura -> ThirdParty/ros_gz/ws (/opt/ros_gz_ws)
```
ros_gz has no release for Kura: it is the `jazzy` branch built from source with one patch
(`ThirdParty/ros_gz/patches/`, no gz_*_vendor packages, they pin Harmonic on Jazzy).

## Bring up the sim

```bash
./run.sh moveit-sim [gui]           # rig world, headless (or GUI), idle: drive it over ROS 2 (below)
./run.sh skill-sim [LAYOUT]         # table_clean world (+ perception node); vials-sim vials1|2|3: the vials world
./run.sh rig-gui                    # rig world with the Gazebo GUI, running
./run.sh moveit-shell               # a ROS 2 shell (MoveIt image) on the same domain: ros2 action list, ...
```
Inside the container `simulation/launch_sim.sh [--gui] [--run] [--no-ros] --scene rig|table_clean|vials [gen args]
[-- CMD]` does the bring-up; the world starts PAUSED (unpause: `ros2 service call /world/<world>/control
ros_gz_interfaces/srv/ControlWorld "{world_control: {pause: false}}"`, or `simulation/backends.py` does it).
ROS settings (`tools/run.sh`): `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_DOMAIN_ID=73`,
host network, CycloneDDS config `dds_configs/cyclonedds_local.xml` (`CYCLONEDDS_URI`: loopback only, big
receive buffer + 64 KB fragments for camera frames; `ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT`, the XML decides). The MoveIt image has no CycloneDDS / control_msgs:
`run.sh` copies them once from the sim image (`~/.cache/autodemo/ros_extras_<image>`) and mounts them.

Generated models + worlds live in `$SIM_GEN_DIR` (`/tmp/autodemo_sim` in the container): nothing generated goes into
the repo tree, and it is gone with the container. `SIM_KEEP_GENERATED=1 ./run.sh ...` copies them to
`output/sim_generated/<world>/` for debugging. CoACD collision pieces of the rig links are cached on the host
(`~/.cache/autodemo/sim_collision`, mounted; the first launch takes ~80 s longer).

## ROS 2 interface: sim vs real rig

`<arm>` = left | right, `<cam>` = cam_335lg (scene) | cam_305g (left wrist) | cam_305g_b (right wrist).

| Name | Type | Sim | Real rig |
|---|---|---|---|
| `/<arm>/arm_controller/follow_joint_trajectory` | control_msgs/action/FollowJointTrajectory | joints `<arm>_joint1..6`; played in-loop against sim time; header stamp 0 = start now; cancel / newer goal = hold | same (arms_ll JTC) |
| `/<arm>/arm_controller/gripper_cmd` | control_msgs/action/GripperCommand | position = jaw opening [m] 0..0.1; max_effort = squeeze per finger [N] (0 = 10 N); result reached_goal / stalled (on an object: SUCCEEDED, stalled) | same; max_effort ignored |
| `/<arm>/joint_states` | sensor_msgs/JointState | `<arm>_joint1..6`, `<arm>_gripper` (jaw opening m), 50 Hz, sim-time stamps | same names |
| `/cam_hal/<cam>/color/compressed` | sensor_msgs/CompressedImage | JPEG, "bgr8; jpeg compressed bgr8", frame `<cam>_color`; encoded only while subscribed | same |
| `/cam_hal/<cam>/depth/compressedDepth` | sensor_msgs/CompressedImage | "16UC1; compressedDepth rvl", raw unit cam_335lg 1 mm, cam_305g* 0.1 mm, frame `<cam>_depth` | same |
| `/cam_hal/<cam>/{color,depth}/camera_info` | sensor_msgs/CameraInfo | intrinsics of `planning/robot_description/cameras.yaml` (= the rig's), no distortion | same (+ distortion) |
| `/cam_hal/<cam>/{color,depth}/image_raw` | sensor_msgs/Image | sim internal: rgb8 / 32FC1 [m] from the bridge, rendered only while subscribed (sim_rig compresses them) | not used |
| `/clock` | rosgraph_msgs/Clock | sim extra | none |
| `/world/<world>/control` | ros_gz_interfaces/srv/ControlWorld | sim extra: pause / unpause / step | none |
| `/sim_rig` parameters `left_gripper_speed`, `right_gripper_speed` | double [m/s] | sim extra: jaw speed of the next GripperCommand goals (0 = at once); GripperCommand has no speed field | fixed speed |
| `/table_clean/status` | std_msgs/String | sim extra: progress lines to the gz-side scorer / sim_test | none |
| `/tf`, `/tf_static` | tf2_msgs/TFMessage | robot_state_publisher on the rig URDF (`planning/robot_description/urdf/bimanual_rig.urdf`, root `world`), fed by `/joint_states`, sim-time stamps: arm links, gripper, camera frames `<cam>_link`, `<cam>_depth`, `<cam>_color` (= the camera_info frame ids) | same tree (the rig's tf_publisher URDF; its scene camera pose is the uncalibrated one) |
| `/joint_states` | sensor_msgs/JointState | both arms in one message (names as above), robot_state_publisher's input | - |

Internal (sim only, not part of the rig interface): `/sim/joint_states` (all gz joints), `/piperx/joint_trajectory`
(trajectory_msgs/JointTrajectory -> the controller), `/piperx/<arm>/trajectory_done` (std_msgs/Int32).
gz side only (never bridged, scorers / tests): `/piperx/state` (JSON, ECM truth), `/world/<world>/dynamic_pose/info`,
segmentation cameras, `/<cam>/record_video` (MP4 of the scene camera, `system_tests/sim_test.py`).

Example (MoveIt image, `./run.sh moveit-shell`, sim up):
```bash
ros2 action list -t
ros2 topic echo --once /left/joint_states
ros2 action send_goal /left/arm_controller/gripper_cmd control_msgs/action/GripperCommand "{command: {position: 0.06}}"
```
