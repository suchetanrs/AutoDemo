# Scene-camera calibration (real rig)

`scene_cam_calib.py` measures where the scene camera (`cam_335lg`) is, from AprilTags lying on the table at
known positions. It is read-only on the rig: it reads a capture, or grabs one through a throwaway container
that only subscribes. It never moves an arm and never edits `planning/robot_description/`. It prints the values for
`real_rig/description/measured.yaml`. Then `real_rig/description/gen_rig_description.py` rebuilds the sim's rig from them.

Why: the camera pose in use (pitch 50.8 deg, roll 0.3 deg, height from a tape measurement plus an assumed
4 mm lens offset) comes from table-plane fits. The scene cloud is still (+2.0, -2.0, -0.25) cm off the right
arm's FK and about 3 cm off the left arm's. Tags at known positions pin down x, y and yaw too.

## You need
- 4 to 6 AprilTags, family tag36h11, ids 0 to 5, printed flat on stiff card with a white border at least 1/4 of the
  tag. Black square about 8 cm (`size` in the yaml = the black square's edge, measured on the print).
- A tape measure or a square, and the arm base centres (`left_world` (0, +0.355), `right_world` (0, -0.355)).
- The cameras running. The arms can stay off, or idle in whatever mode they are in. Nothing is commanded.

## Procedure (static tags = extrinsic)
1. Put the tags face up on the bowl table (the lightbox floor), spread over the camera view: two near the front
   (x ~0.25), two in the middle (x ~0.5), two at the back (x ~0.75), left and right. Keep them flat and away
   from the arms' shadows. Avoid the tub.
2. Measure each tag centre in the rig frame:
   - x: forward from the line through both arm-base centres. The lightbox front edge is x = 0.10.
   - y: to the left from the midpoint between the two bases.
   - yaw: the direction the printed tag's left-to-right edge points (0 = straight away from the camera).
   Write the values into a copy of `tags_example.yaml`. Aim for 2 mm; that error goes straight into the result.
3. Capture and solve, either from the laptop (read-only grab over ssh) or from an existing capture:
   ```bash
   cd AutoDemo   # repo root
   python3 calibration/scene_cam_calib.py extrinsic --tags my_tags.yaml --live          # grabs one frame
   python3 calibration/scene_cam_calib.py extrinsic --tags my_tags.yaml --capture RAW/cap1 RAW/cap2
   ```
   (RAW = a capture dir of `real_rig_grab.py` / `rig_grasp/grab.py`: `meta_raw.json` + `cam_335lg_color.jpg`.)
4. Check the output (`output/calibration/extrinsic.json`, `extrinsic_check.png`):
   - `reproj_rms_px` should be below ~1 px. If it is above 2 px, a tag position is wrong or a tag is not flat.
   - `vs_rig_description` gives the change from the current sim/rig pose.
   - Move one tag, re-measure, re-run: the result should move by less than about 3 mm or 0.2 deg.
5. Apply: copy `suggested_measured_yaml` (pitch, roll) into `real_rig/description/measured.yaml` `scene_camera`, then run
   `python3 real_rig/description/gen_rig_description.py` and `./run.sh rig` (sim poses = new description, 0 cm / 0 deg).
   If x, y or yaw differ from `/tf_static` by more than ~1 cm or 0.5 deg, the rig URDF's camera mount
   (tf_publisher `scene_camera_behind`) is wrong. Report that to the rig owner rather than patching the sim
   silently. The generator takes x, y and yaw from `/tf_static`.
6. Re-check the residual: capture with the arms at home and run `real_rig/rig_grasp/fk_grid.py` (branch
   `suchetan/real_rig_pipeline`). Once the camera is right, any remaining offset is in the arm (joint zeros) or
   the mount, not the camera. Update `scene_camera.residual_cam_minus_arm` in `measured.yaml`.

## Hand-eye (optional, later; needs someone to move an arm by teleop or by hand)
This measures the camera in each arm's own base frame directly. That is the camera-to-arm residual, and it also
covers the unexplained ~3 cm on the left arm.
- Eye-to-hand (scene camera): fix one tag rigidly to a gripper (flat on the jaw housing, facing the camera). Take
  8 or more captures with the arm at clearly different poses (rotate the wrist by at least 30 deg between views).
  Joint states come from the capture.
  ```bash
  python3 calibration/scene_cam_calib.py handeye --arm right --tag-id 7 --tag-size 0.06 --capture RAW/cap1 ... RAW/cap8
  ```
  Compare `T_world_color_via_arm` with the extrinsic mode's camera: the difference is the residual.
- Eye-in-hand (wrist camera): keep a tag fixed on the table and move the arm. Run with
  `--camera cam_305g_b --arm right`. The result is link6 -> colour optical frame; compare it with the URDF chain.
- The script only reads captures. Moving the arm is the user's job (teleop / leader arm). Never script it from here.

## Not done / limits
- Not run on the hardware yet (the arms were off). `selftest` (synthetic tags) recovers a known pose within
  1-2 mm and 0.1 deg. The hand-eye path has not been run on data.
- Colour distortion comes from the capture's camera_info and is used in the solve (plumb_bob on the 335Lg).
- ChArUco is not implemented (AprilTags at measured positions are enough for one fixed camera).
