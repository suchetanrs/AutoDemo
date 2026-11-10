# system_tests
Regression test drivers (top-level, user decision 2026-11-10). For now:
- `sim_test.py`: the generic PASS/FAIL driver of a scripted sim run (MP4, status relay, gz / MuJoCo log scan), started by
  `tools/run.sh`.
- `capture_frames.py`: gz-side capture WITH scorer-only ground truth (`--gt`: label maps, object poses) for the scorer GT
  fixtures (`./run.sh seg-capture` / `pose-capture`, via `simulation/launch_sim.sh --no-ros -- ...`); its `call` helper is
  shared by `sim_test.py` and `tools/tests/rig_test.py` (+ the PNG / false-colour helpers rig_test uses). It writes the
  rig's TOPIC form (`DIR/raw/`: JPEG + RVL payloads + meta_raw.json with camera_info / joint states, = real_rig/dds_capture.py)
  + `DIR/gt/`; `--convert OLD_DIR` turned the old capture dirs into that form once.
- `fixture_pub.py`: plays a fixture's `raw/` on the rig's camera + joint-state topics (perception tests go through the ROS
  grab: tools/tests/ros_harness.py).

`tools/tests/*` and the scorers move here later.
