# calibration/ (real rig, desk AprilTags only)

Calibrates, from tag36h11 tags lying on the desk (tags.yaml: ids 10-45 on BOARD_A/B/C, 50-53 large, vernier-measured sizes):
head cam `cam_335lg` pose, left arm base pose, joint zero offsets J2-J5 of both arms, both wrist cams on their grippers
(`cam_305g` left, `cam_305g_b` right) and the J3/J4 gravity sag. World = the right arm base at its URDF mount.

| file | where | what |
|---|---|---|
| tags.yaml | | family, measured sizes, sheet layout (make_tags.py), measured sheet placement |
| plan.py -> poses.yaml | laptop | ~28 wrist-cam views per arm, collision-checked (desk, walls, head-cam stand, other arm at HOME, self; joint-linear segments), HOME -> ... -> HOME |
| capture.py | rig run container | `head`: images, no motion. `arm left/right`: slow FollowJointTrajectory per pose, settle, joints + wrist images. Stop-and-hold on any error |
| fit.py | laptop | detection + joint least squares -> calib_result.yaml + URDF diffs |
| synth.py | laptop | renders a fake capture with known errors, runs fit.py, prints fit - truth |
| hover.py | laptop | `plan RESULT --arm A`: TCP hovers over tag corners with the calibrated model (fingertips h above the corner, IK + collision + visibility checked); `eval RESULT CAPTURE`: head-cam gripper silhouette vs tag corner (mm), wrist-cam tag check, joints |
| hover_rig.py | rig run container | drives one arm through a hover plan (slow, stop-and-hold, one encoder correction), head + wrist images per hover |
| model.py | laptop | shared: chains from our URDF (planning/piperx_kin.py), tags, detection, capture format |

Laptop python: OpenCV >= 4.7 is needed (system 4.6's aruco finds 30 of 40 tags in the real head-cam frame; 4.7+: 40).
`CALPY=suchetan_claude_management/autodemo/scripts/apriltag/.venv/bin/python` (cv2 5.0, scipy, yaml).

Gauge: right J1 offset = 0 defines world yaw; left J1 offset is part of the left base yaw; J6 offsets are part of the wrist-cam
roll (so the TCP jaw roll error is NOT observable from desk tags). Not modelled: link lengths, intrinsics (camera_info is used).

## Run on the rig (CAL2)
```bash
# laptop, repo root: the rig mirror follows the laptop checkout
git checkout suchetan/calibration && mutagen sync flush autodemo-rig
ssh clutterbot@100.103.65.90
# rig: stack up if not running (domain 27 from ~/.bashrc inside tmux; no tee: stop with C-c to make or `docker stop ros2-ws-run-1`)
tmux new -d -s autodemo_rig 'cd ~/Bi-Manual-Rig-PiperX/cbot-autonomy-dev && make run FOLLOWER_ONLY=1'
docker exec ros2-ws-run-1 bash -c 'echo $ROS_DOMAIN_ID'                 # 27; both arms at HOME after start-up
R=~/suchetan_ws/AutoDemo/autodemo/calibration; X="docker exec -it ros2-ws-run-1 bash -c"
docker exec ros2-ws-run-1 mkdir -p /tmp/calib && docker cp $R/capture.py ros2-ws-run-1:/tmp/calib/ && docker cp $R/poses.yaml ros2-ws-run-1:/tmp/calib/
$X 'source /opt/ros/jazzy/setup.bash; python3 /tmp/calib/capture.py /tmp/calib/cap head'                  # no motion
$X 'source /opt/ros/jazzy/setup.bash; python3 /tmp/calib/capture.py /tmp/calib/cap arm right --dry-run'   # no motion
$X 'source /opt/ros/jazzy/setup.bash; python3 /tmp/calib/capture.py /tmp/calib/cap arm right'             # ~5 min, moves
$X 'source /opt/ros/jazzy/setup.bash; python3 /tmp/calib/capture.py /tmp/calib/cap arm left'              # ~5 min, moves
$X 'source /opt/ros/jazzy/setup.bash; python3 /tmp/calib/capture.py /tmp/calib/cap head'                  # again: nothing moved?
docker cp ros2-ws-run-1:/tmp/calib/cap ~/suchetan_ws/AutoDemo/calib_cap1
# laptop
scp -r clutterbot@100.103.65.90:suchetan_ws/AutoDemo/calib_cap1 suchetan_claude_management/autodemo/data/calibration/
$CALPY calibration/fit.py suchetan_claude_management/autodemo/data/calibration/calib_cap1 --patch-dir suchetan_claude_management/autodemo/patches
```
Run the capture lines in a terminal (`-it`) so Ctrl-C reaches capture.py: Ctrl-C cancels the goal and the arm holds.
Optional re-plan from the placed tags: `$CALPY calibration/plan.py --tags-from <capture with head views>` (then copy poses.yaml again).

## Hover check + refinement (CAL3)
```bash
$CALPY calibration/hover.py plan RESULT.yaml --arm left --out plan_left.json        # then docker cp hover_rig.py + plan into the run container
python3 /tmp/hover/hover_rig.py /tmp/hover/h1 /tmp/hover/plan_left.json --heights 30   # (rig container) 3 cm first, then --heights 15
$CALPY calibration/hover.py eval RESULT.yaml CAPTURE                                   # -> CAPTURE/eval/hover_table.md
$CALPY calibration/fit.py CAP --head-tips CAPTURE/eval ... --tool-xy --tool-arms left  # head-cam fingertips as extra residuals + tcp xy offset
```
