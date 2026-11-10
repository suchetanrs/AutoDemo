# system_tests
Regression test drivers (top-level, user decision 2026-11-10). For now:
- `sim_test.py`: the generic PASS/FAIL driver of a scripted sim run (MP4, status relay, gz / MuJoCo log scan), started by
  `tools/run.sh`.
- `capture_frames.py`: gz-side capture WITH scorer-only ground truth (`--gt`: label maps, object poses) for the scorer GT
  fixtures (`./run.sh seg-capture` / `pose-capture`, via `simulation/launch_sim.sh --no-ros -- ...`); its `call` helper is
  shared by `sim_test.py` and `tools/tests/rig_test.py`. The capture format itself is `simulation/capture_format.py`.

`tools/tests/*` and the scorers move here later.
