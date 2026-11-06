# real_rig: real backends, link check, rig description sources, calibration

Ported from `suchetan/real_rig_laptop_exec@a5592ca` (R1, laptop-driven bowl -> tub): only the capture, the link check
and the FollowJointTrajectory executor. Its custom motion code (min-jerk / IK / J4 roll-back / clearance searches) was
not ported: MoveIt (planning/) replaces it.

| File | What |
|---|---|
| `backends.py` | `RealCamera` (CameraSource) and `RealRobot` (RobotExecutor) of `execution/interfaces.py`; `tools/entry.py --backend real` |
| `dds_capture.py` | read-only snapshot of the scene camera + joint states + /tf_static over DDS (subscriptions only) |
| `rig_capture.py` | the same, run in a throwaway `--rm` container ON the rig, copied back over ssh (`R1_CAPTURE=ssh`, default: images do not cross Wi-Fi as DDS) |
| `convert.py` | raw snapshot -> perception capture format (URDF FK at the recorded joints, real K, `T_color_depth`) |
| `executor.py` | one arm's FollowJointTrajectory / GripperCommand player with the R1 checks (CLI: right arm); dry run by default |
| `link_check.py` | read-only laptop <-> rig check: domain probe, joint_states rate/gaps, action servers, camera rates |
| `rr.py`, `cyclone_lan.xml` | settings (`R1_ROS_DOMAIN_ID` 27, `R1_IFACE`, `R1_PEER`, `R1_CAPTURE`, `R1_ROS_IMAGE`, `R1_SSH_OPTS`) and the ROS container helper |
| `tests/` | `test_executor.py` (failure paths vs `fake_rig.py`), `test_backends.py` (RealRobot vs the fake arm); both `--net none` (test_backends: two fake arms) |
| `description/` | rig snapshot (robot_description, /tf_static), `measured.yaml`, `real_camera_info.yaml` and `gen_rig_description.py` -> `planning/robot_description/` |
| `calibration/` | scene-camera calibration from AprilTags (`CALIBRATION.md`) |

RealRobot: BOTH arms, one `executor.Executor` per arm on one node in its own rclpy context (MoveIt's rclpy may sit on
another domain in the same process): `/left|right/arm_controller/{follow_joint_trajectory,gripper_cmd}` and
`/left|right/joint_states` (names checked live on the rig, 2026-11-07). A both_arms MoveIt trajectory = the two arms'
goals sent together from two threads (header stamp 0 each, so they start on arrival: a few ms apart over Wi-Fi); a
failure of either cancels both. Every trajectory is MoveIt's, planned with the `real` profile (0.30 rad/s cap, 0.10 rad
margin), sent unchanged after the checks (fresh joints <= 0.3 s, start within 0.05 rad, peak <= 0.30 rad/s, URDF limits,
tracking <= 0.15 rad, result + |q - goal| <= 0.045 rad); any failure cancels the goals (the JTCs hold), raises and refuses
every later command; `hold_on_failure` tells the task not to home or open a gripper. Dry run unless `R1_EXECUTE=1`.
RealCamera: one ssh snapshot of the scene camera, pitch/roll 50.8 / 0.3 deg, minus `rr.CAM_OFFSET` (+2, -2, -0.25 cm).

Vials on the real rig (2026-11-07): the MoveIt image has no CycloneDDS, control_msgs or Pillow; the run mounts them
(`AutoDemo_archive/autodemo/scripts/vials_real/vials_real.sh`: rmw_cyclonedds_cpp + libddsc + iceoryx + control_msgs copied
from `suchetan-ros2-mock:jazzy`, a Pillow wheel; `R1_SSH_OPTS` for ssh from the container; `VIAL_ZOOM=1`).

```
python3 real_rig/tests/test_executor.py OUT        # executor failure paths vs the fake arm (no rig)
python3 real_rig/tests/test_backends.py OUT        # RealRobot adapter vs the fake arm (no rig)
docker run ... rr.ros_docker(...) python3 /rr/link_check.py /work/link.json --domain 27 [--no-cams]
python3 real_rig/description/gen_rig_description.py --check
```

Open: the LEFT arm lands ~4-5 cm off its FK at the cap grasp (scene image, 2026-11-07 run): left-arm / scene-camera
calibration (AprilTags, calibration/) is needed before the cap pick can work.
