# tools

Run tooling: `run.sh` (all modes; `./run.sh` at the repo root delegates here), `entry.py` (backend + command entry
point), `tests/`, `reports/`, `table_clean_score.py` (the only sim ground-truth reader), `fixtures/` (saved captures).

## Regression

| Tier | Command | Wall | Contents |
|---|---|---|---|
| quick | `./run.sh test-quick` | ~4 min | static checks (`check_layers`, `check_moveit_only`, `check_vial_assets`, `check_generic_pose`, `check_no_gt`, `check_assets` = regenerate assets/ in the gz image and compare + grasp mesh hashes), mock planner + skill registry, real_rig fake-arm tests (`--net none`), perception offline on `fixtures/` in the pose image (T5 masks + 6D pose vs sim GT, GT-free sanity of the real bowl and vials captures; one segmenter load), T2 `rig`, T3 `moveit-test`. No episodes. Needs the pose image (tokyo04). |
| e2e | `./run.sh test-e2e` | ~4.7 min | one scored cup_on_plate episode: `execution/table_clean_loop.py` (perception + planning nodes) -> scorer; report `reports/loop_report.py` (scorer pass, loop clean, cup before the plate under it). `E2E_SEED` (default 601). |
| full | `./run.sh test-full` | ~40 min | nightly: test-quick, then 8 scored table-clean episodes (nominal x3, plate +180 deg, cup_only, cup_on_plate nominal + 2 jittered) on fresh seeds (`FULL_SEED`, default from the date, kept on resume). Resumable (`FULL_FRESH=1` wipes), writes `output/test_full/{summary.txt,DONE}`. |

Each prints one PASS/FAIL line and exits 0 on PASS; details in `output/test_{quick,e2e,full}/`.
Episodes record no video (`SIM_VIDEO=1` turns the MP4 back on); `<episode>/frames/` keeps the perception overlays
of every perception call as key frames, and `SIM_METRICS_DIR` gets them for failed episodes.
The sim motion profile runs at 2x (`planning/config/profiles.yaml` `speed`; approach, lift and carry stay at the 1x
speeds because the plate's divider pinch slipped at 2x); the real profile is unchanged (0.30 rad/s cap).
Task D (vials, not part of the tiers): `./run.sh test-vials` = scored planner episodes in the vials world
(`VIALS_EPISODES="name|vials1|seed|;..."`, scorer `vials_score.py`), resumable, `output/test_vials/`; dev:
`./run.sh vials-sim LAYOUT` + `./run.sh vials-task [--plan-only] --out DIR`.
Single tests are still available: `rig`, `moveit-test`, `seg-test` (fixtures, or `SEG_LIVE=1` for fresh sim captures),
`pose-test` (6D pose vs sim GT on the fixtures), `table-clean` (one loop episode), `python3 -m tools.tests.perception_offline`.

## Perceive only + 3D view (`./run.sh planner-perceive`, batch GP)

Step 1 of the cycle, started by the mock planner (`planner --perceive-only`: describe_scene is its only tool; no skills, no
motion), with the step-1 estimator (pose image, tokyo04 only):
- on tokyo04, in tmux from `~/autodemo`: `PATH=~/autodemo_venv/bin:$PATH ./run.sh planner-perceive nominal </dev/null` (table; or
  `cup_on_plate`, `vials3`, `vials_lying`, ...). Result: `output/planner_perceive/<layout>/` (summary.txt, planner.log, transcript),
  the 3D view `planner/skills/01_describe_scene/cap/perceive.rrd` (world frame: posed meshes + names/scores, clouds, cameras with images and masks, table plane).
- laptop: `rsync -a tokyo04:autodemo/output/planner_perceive/ ~/clutterbot/AutoDemo_archive/autodemo/data/generic_pose/rrd/`, then open it with the
  SAME Rerun version: `~/clutterbot/AutoDemo_archive/autodemo/rerun_venv/bin/rerun <file>.rrd` (venv = `pip install rerun-sdk==0.24.1`).
- re-create a recording from an earlier perceive (pose image): `python -m perception.pose.rerun_view CAPTURE_DIR`.
