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
| `executor.py` | right-arm FollowJointTrajectory / GripperCommand player with the R1 checks; dry run by default |
| `link_check.py` | read-only laptop <-> rig check: domain probe, joint_states rate/gaps, action servers, camera rates |
| `rr.py`, `cyclone_lan.xml` | settings (`R1_ROS_DOMAIN_ID` 27, `R1_IFACE`, `R1_PEER`, `R1_CAPTURE`, `R1_ROS_IMAGE`) and the ROS container helper |
| `tests/` | `test_executor.py` (failure paths vs `fake_rig.py`), `test_backends.py` (RealRobot vs the fake arm); both `--net none` |
| `description/` | rig snapshot (robot_description, /tf_static), `measured.yaml`, `real_camera_info.yaml` and `gen_rig_description.py` -> `planning/robot_description/` |
| `calibration/` | scene-camera calibration from AprilTags (`CALIBRATION.md`) |

RealRobot: right arm only (left read, never commanded); every trajectory is MoveIt's, planned with the `real` profile
(planning/config/profiles.yaml: 0.30 rad/s joint cap, 0.10 rad joint-limit margin; tools/entry.py --backend real selects
it), and is sent unchanged (positions, MoveIt's velocities, times) after the checks (joint feedback
fresh <= 0.3 s, start within 0.05 rad, peak speed <= 0.30 rad/s, URDF limits, tracking <= 0.15 rad, result + settle); any
failure cancels the goal (the JTC holds), raises, and every later command is refused. Dry run unless `R1_EXECUTE=1` /
`RealRobot(execute=True)`. It never republishes joint states. Gripper speed is not settable (GripperCommand).
Not validated on the robot since task B (2026-11-06, user: sim only); the fake-arm tests run. RealCamera: one snapshot per capture, scene camera only,
pitch/roll override 50.8 / 0.3 deg (R1 refitted them to the table per run; not done here), the camera-to-arm residual
`rr.CAM_OFFSET` is not applied.

```
python3 real_rig/tests/test_executor.py OUT        # executor failure paths vs the fake arm (no rig)
python3 real_rig/tests/test_backends.py OUT        # RealRobot adapter vs the fake arm (no rig)
docker run ... rr.ros_docker(...) python3 /rr/link_check.py /work/link.json --domain 27 [--no-cams]
python3 real_rig/description/gen_rig_description.py --check
```

Open for the real-rig run (not done in the re-architecture): the entry process needs rclpy + control_msgs + CycloneDDS on the
LAN (the MoveIt image has no CycloneDDS; R1 ran ROS in `suchetan-ros2-mock:jazzy` and MoveIt in separate `--net none`
containers), and RealCamera needs ssh + PIL (host side).
