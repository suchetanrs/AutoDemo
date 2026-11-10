#!/usr/bin/env bash
# AutoDemo modes (Gazebo Kura + MuJoCo sim, MoveIt, perception), each in Docker. Run from the repo root.
#   ./run.sh shell      interactive shell in the gz container
#   ./run.sh rig        bimanual PiperX rig (simulation/worlds/piperx_rig.sdf, generated): headless
#                       PASS/FAIL test (tools/tests/rig_test.py) + camera frames in
#                       output/piperx_rig/frames/; SIM_FRAMES_DIR=/abs/path copies them
#   ./run.sh rig-gui    the rig with the Gazebo GUI, idle (drive it over
#                       /piperx/<arm>/joint_cmd, /piperx/<arm>/gripper_cmd)
#   ./run.sh moveit-build  build the MoveIt 2 Jazzy image (planning/docker/Dockerfile)
#   ./run.sh moveit-test   rig sim + UDP bridge (headless) + MoveIt test
#                          (tools/tests/moveit_test.py): PASS/FAIL in
#                          output/moveit_test/summary.txt; SIM_METRICS_DIR copies it;
#                          MOVEIT_VIDEO=1 records output/moveit_test.mp4 (scene camera)
#   ./run.sh moveit-sim [gui]  rig sim + bridge only (headless, or with the GUI); then use
#   ./run.sh moveit-shell      a shell in the MoveIt container (python3 -m planning.piperx_moveit...)
#   ./run.sh seg-build  build the task 5 perception image (perception/docker/Dockerfile)
#   ./run.sh seg-capture [DIR]  table_clean sim (headless) -> one synchronized RGB/depth/
#                       camera_info set per camera in DIR (default output/seg_capture),
#                       scorer-only label maps in DIR/gt/ (simulation/bridge/capture_frames.py).
#                       SEG_JITTER=<seed> perturbs object poses (+-2 cm, +-10 deg) and lights
#   ./run.sh seg-serve  perception HTTP service on 127.0.0.1:47200 (perception/README.md)
#   ./run.sh seg-test   task 5 test: Grounded-SAM2 masks on saved captures (default tools/fixtures/sim/seg_cap*,
#                       SEG_CAPTURES="DIR ..." others) scored against their sim segmentation labels (gt/):
#                       PASS/FAIL in output/seg_test/summary.txt; SEG_LIVE=1: SEG_RUNS (3) fresh sim captures
#                       instead (run 1 nominal, the others jittered); SEG_MODELS=a,b,..
#                       benchmarks more models (first = under test); SIM_METRICS_DIR /
#                       SIM_DATA_DIR copy metrics / overlays
#   ./run.sh pose-build  build the generic pose image (perception/docker/Dockerfile.pose: + FoundationPose, sm_86/89 only:
#                       tokyo04 / rig GPUs, NOT the laptop); weights in perception/.cache/foundationpose (README "EC2")
#   ./run.sh pose-capture OUT [table_clean|vials] [LAYOUT] [JITTER]  one capture with scorer-only gt/ (object_poses.json
#                       incl. static models) of any layout (vials_lying: + a tube lying in a dish)
#   ./run.sh pose-test   pose-GT test (tools/tests/pose_gt_test.py) on tools/fixtures/sim/{grasp,pose}_cap* (POSE_CAPTURES=
#                       "DIR ..."), legacy vs generic estimator (POSE_BACKENDS, default legacy,foundationpose) -> output/pose_test
#   ./run.sh grasp-build  build the task 6 image (perception/docker/Dockerfile.grasp: + Open3D)
#   ./run.sh grasp-estimate CAPTURE [OUT]  task 6 CLI on a capture dir (seg-capture output):
#                       segment + grasp poses (plate, bowl) + bin drop point -> OUT/grasps.json
#                       and renders (default CAPTURE/t6); GRASP_MASKS=dir reuses masks
#   ./run.sh grasp-test   task 6 test on saved captures (default tools/fixtures/sim/grasp_cap*, GRASP_CAPTURES=
#                       "DIR ..." others); GRASP_LIVE=1: GRASP_RUNS (3) fresh captures (cap1 nominal, cap2 jittered,
#                       cap3 jittered + plate yaw + GRASP_YAW deg, default 180); segmentation,
#                       estimation, scoring vs sim GT poses (scorer only): output/grasp_test/
#                       summary.txt; SIM_METRICS_DIR / SIM_DATA_DIR copy metrics / renders;
#                       GRASP_DEPTH_NOISE=0.002 adds depth noise (m at 0.8 m, ~z^2) as a probe
#   ./run.sh table-clean  task 7: closed loop from perception only (no sim GT in the loop): sim +
#                       bridge + scorer (gz image), perception service (grasp image), loop
#                       (execution/table_clean_loop.py, MoveIt image). One episode in output/table_clean/ep1:
#                       summary.{txt,json} (scorer checks), loop_summary.json, trace.json, cap<k>/
#                       (captures, masks, renders), episode.mp4. TC_JITTER=<seed>, TC_YAW=<plate deg>,
#                       TC_BIN_GAP=<m> min bin-object gap for jittered scenes (default 0.01, 0 = off)
#   ./run.sh skill-sim [LAYOUT]  task S: table_clean sim + bridge (headless) + perception service, idle, for
#                       skill calls from another terminal. LAYOUT: nominal (default) | cup_only | cup_on_plate;
#                       SKILL_JITTER=<seed> jitters it. The first skill call unpauses the world. Ctrl-C stops all.
#   ./run.sh skill ARGS  task S skill CLI (tasks/skills/cli.py, MoveIt image) against a running skill-sim:
#                       skill list | specs | tools | call NAME ['{"max_attempts": 2}'] (tasks/skills/README.md)
#   ./run.sh planner ARGS  task P planner episode (tasks/planner/run.py, MoveIt image) against a running skill-sim:
#                       planner [--backend mock|claude] [--out output/planner] [--perceive-only] (tasks/planner/README.md)
#   ./run.sh planner-perceive [LAYOUT] [JITTER]  step 1 only, self-contained: sim (LAYOUT nominal (default) | cup_only |
#                       cup_on_plate | vials1|2|3 | vials_lying: vials* = the vials scene) + perception service + the mock
#                       planner with --perceive-only (capture -> describe_scene -> stop; no skills, no motion) ->
#                       output/planner_perceive/<LAYOUT>/: planner.log, planner/{transcript,planner_summary}.json and
#                       planner/skills/01_describe_scene/cap/{perception.json,perceive.rrd,overlay_<cam>.png}
# Task D, vials (left arm picks a tube from the rack, hands it to the right arm, which stands it in a free dish):
#   ./run.sh vials-sim [LAYOUT]  vials world (vials1 | vials2 | vials3; SKILL_JITTER=<seed>) + bridge + perception service,
#                       idle, for `./run.sh skill ...` (describe_scene / pick_vial_place_in_dish) or `./run.sh vials-task`
#   ./run.sh vials-task ARGS  one tube with execution/vial_task.py against a running vials-sim (--out DIR --vial --dish)
#   ./run.sh test-vials  scored planner episodes ("place every tube into a free dish"; mock planner -> skills -> scorer
#                       tools/vials_score.py): VIALS_EPISODES="name|layout|seed|gen;..." (default one vials1 nominal),
#                       output/test_vials/<name>/ (summary, frames/), resumable like test-full
# Regression tiers (tools/README.md "Regression"): no video (SIM_VIDEO=1 records the episodes; + SIM_CLOSEUP=1: a video-only close-up camera at the vials handover), sim profile at 2x speed
#   ./run.sh test-quick  ~3.5 min, no episodes: static checks (layers, MoveIt-only, vial assets, GT-free), mock planner + skill registry,
#                       real_rig fake-arm tests, perception offline on tools/fixtures (T5 + T6 vs sim GT, real/vials
#                       sanity), T2 rig, T3 moveit-test -> output/test_quick/summary.txt
#   ./run.sh test-e2e    one scored cup_on_plate planner episode (E2E_SEED, default 601; mock planner -> skills -> MoveIt
#                       loop -> scorer) -> output/test_e2e/; scene-camera key frames in <ep>/frames/
#   ./run.sh test-full   nightly: test-quick, then FULL_EPISODES (default: nominal x3 + plate 180 + cup_only + cup_on_plate
#                       nominal + 2 jittered, seeds FULL_SEED+k, FULL_SEED fixed per output dir) with one warm perception
#                       service; resumable (episodes with result.json are skipped; FULL_FRESH=1 wipes);
#                       output/test_full/{summary.txt,DONE}; SIM_METRICS_DIR gets each episode as it ends
# Pose backend of the perception service (start_perception): AUTODEMO_POSE_BACKEND, default foundationpose (generic
# estimator, pose image autodemo-perception-pose, tokyo04 only); legacy = the hand fits in the grasp image (one cycle).
# Gazebo itself comes from simulation/gz/gz_ws (built by simulation/gz/build_gz.sh), mounted at /opt/gz_ws.
set -euo pipefail
SELF=$(realpath "$0")
cd "$(dirname "$0")/.."   # repo root: every path below is relative to it, mounted at /demo
[[ -f simulation/gz/gz_ws/install/setup.bash ]] || { echo "Build Gazebo first: simulation/gz/build_gz.sh"; exit 1; }
MODE="${1:-}"
[[ -n "$MODE" ]] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2; }
SCENE=piperx_rig
[[ "$MODE" == table-clean* || "$MODE" == seg-* || "$MODE" == skill* || "$MODE" == planner* || "$MODE" == test-e2e || "$MODE" == test-full ]] && SCENE=piperx_table_clean
[[ "$MODE" == vials* || "$MODE" == test-vials ]] && SCENE=piperx_vials
[[ "$MODE" == pose-capture ]] && SCENE=piperx_${3:-table_clean}
[[ "$MODE" == planner-perceive && "${2:-}" == vials* ]] && SCENE=piperx_vials
export AUTODEMO_POSE_BACKEND=${AUTODEMO_POSE_BACKEND:-foundationpose}   # GP2: the generic estimator is the default
IMAGE=gz-kura-mujoco:latest

# Allow the container to talk to the (X)Wayland display
if [[ "$MODE" == rig-gui || ( "$MODE" == moveit-sim && "${2:-}" == gui ) || ( "$MODE" == vials-sim && "${3:-}" == gui ) ]]; then
  xhost +SI:localuser:"$(id -un)" >/dev/null
fi

TTY=(); [[ -t 0 ]] && TTY=(-it)
DOCKER_ARGS=(
  --rm "${TTY[@]}" --gpus all --net host --ipc host
  -e DISPLAY="${DISPLAY:-:0}"
  -e QT_QPA_PLATFORM=xcb
  # Hybrid-graphics laptop: render on the RTX GPU, not the Intel iGPU
  -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia
  -e GZ_SIM_RESOURCE_PATH=/demo/simulation/models
  -e GZ_PARTITION=$SCENE
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw
  -e GZ_SIM_SYSTEM_PLUGIN_PATH=/demo/simulation/rig
  -e PYTHONPATH=/demo:/opt/gz_ws/install/lib/python
  # MuJoCo noslip pass removes soft-contact friction creep (simulation/gz/docker/patches/)
  -e GZ_MUJOCO_NOSLIP_ITERATIONS="${GZ_MUJOCO_NOSLIP_ITERATIONS:-10}"
  # Bigger MuJoCo arena: ~330 contacts (cup pieces in the bin + a grasp) overflowed the default one
  -e GZ_MUJOCO_MEMORY_MB="${GZ_MUJOCO_MEMORY_MB:-64}"
  # MP4 on the GPU encoder: software x264 ("slow" preset) runs in the render thread
  # and cuts the RTF. NONE = software. NVENC has no fallback if a session can't open.
  -e GZ_VIDEO_ALLOWED_ENCODERS="${GZ_VIDEO_ALLOWED_ENCODERS:-NVENC}"
  -v "$PWD/simulation/gz/gz_ws":/opt/gz_ws
  -v "$PWD":/demo
  -w /demo
)

if [[ "$MODE" == shell ]]; then
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash
fi

# ---- Task 3: MoveIt 2 (ROS 2 Jazzy container) + UDP bridge to the ROS-free sim ----
MOVEIT_IMAGE=piperx-moveit-jazzy:latest
MOVEIT_ARGS=(
  --rm --net host -u "$(id -u):$(id -g)" -e HOME=/tmp
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  -v "$PWD":/demo -w /demo -e PYTHONPATH=/demo
)
if [[ "$MODE" == moveit-build ]]; then
  exec docker build -t $MOVEIT_IMAGE planning/docker
fi
if [[ "$MODE" == moveit-shell ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c "source /opt/ros/jazzy/setup.bash; exec bash"
fi
# sim + bridge in the gz image; gz starts paused, the MoveIt side unpauses via the bridge
SIM_CMD="set +u; source /opt/gz_ws/install/setup.bash; set -u
  python3 simulation/rig/gen_piperx_rig.py
  mkdir -p output/$SCENE-moveit && cd output/$SCENE-moveit && rm -f MUJOCO_LOG.TXT
  python3 /demo/simulation/bridge/piperx_bridge.py > bridge.log 2>&1 &"
if [[ "$MODE" == moveit-sim ]]; then
  GZ="gz sim -s --headless-rendering -v 3"; [[ "${2:-}" == gui ]] && GZ="gz sim -v 3"
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "$SIM_CMD
    exec $GZ /demo/simulation/worlds/$SCENE.sdf"
fi
if [[ "$MODE" == moveit-test ]]; then
  OUT=output/moveit_test
  mkdir -p $OUT output/$SCENE-moveit
  SIM_NAME=piperx_sim_$$
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  docker run -d --name $SIM_NAME "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "$SIM_CMD
    exec gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1" >/dev/null
  trap 'docker logs $SIM_NAME > output/$SCENE-moveit/container.log 2>&1; docker rm -f $SIM_NAME >/dev/null 2>&1' EXIT
  RC=0
  timeout "${MOVEIT_TEST_TIMEOUT:-1500}" docker run "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c \
    "source /opt/ros/jazzy/setup.bash; python3 -m tools.tests.moveit_test --out /demo/$OUT \
     ${MOVEIT_VIDEO:+--video /demo/output/moveit_test.mp4}" || RC=$?
  # the gz log must be clean too (same allow-list as ./run.sh rig)
  if grep -E '\[Err\]|Nan, Inf or huge' output/$SCENE-moveit/gz_sim.log \
      | grep -vE 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'; then
    echo "FAIL  gz log has errors (output/$SCENE-moveit/gz_sim.log)"; RC=1
  fi
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt output/$SCENE-moveit/{gz_sim,bridge}.log "$SIM_METRICS_DIR"/
  fi
  exit $RC
fi

if [[ "$MODE" == rig || "$MODE" == rig-gui ]]; then
  OUT=output/$SCENE
  mkdir -p $OUT
  RC=0
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 simulation/rig/gen_piperx_rig.py
    cd $OUT && rm -f MUJOCO_LOG.TXT
    if [[ '$MODE' == rig-gui ]]; then exec gz sim -r -v 3 /demo/simulation/worlds/$SCENE.sdf; fi
    rm -rf frames
    gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    python3 /demo/tools/tests/rig_test.py --out /demo/$OUT --frames /demo/$OUT/frames --log gz_sim.log \
      --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000' || RC=\$?
    kill \$GZ_PID; wait \$GZ_PID 2>/dev/null
    exit \$RC
  " || RC=$?
  if [[ "$MODE" == rig && -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt $OUT/gz_sim.log "$SIM_METRICS_DIR"/
  fi
  if [[ "$MODE" == rig && -n "${SIM_FRAMES_DIR:-}" ]]; then
    mkdir -p "$SIM_FRAMES_DIR" && cp $OUT/frames/*.png "$SIM_FRAMES_DIR"/
  fi
  exit $RC
fi

# ---- Task 5: text-prompted segmentation (perception image, own container) ----
SEG_IMAGE=autodemo-perception:latest
SEG_MODEL_DEFAULT=gdino-base+sam2.1-large+siglip
[[ "$MODE" == seg-* || "$MODE" == grasp-* || "$MODE" == table-clean* || "$MODE" == skill* || "$MODE" == planner* || "$MODE" == test-* || "$MODE" == vials* ]] && mkdir -p perception/.cache
SEG_ARGS=(--rm --gpus all --net host --ipc host -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/cache
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$PWD/perception/.cache":/cache -v "$PWD":/demo -w /demo -e PYTHONPATH=/demo)
saved_captures() {   # saved_captures "DIR DIR ..." -> CAPS + read-only mounts RO (offline seg-test / grasp-test, no sim)
  local k=0 c; CAPS=(); RO=()
  for c in $1; do k=$((k + 1)); RO+=(-v "$(realpath "$c")":/captures/cap$k:ro); CAPS+=(/captures/cap$k); done
}
seg_capture() {   # seg_capture <out dir under the repo root> [jitter seed] [extra gen_piperx_rig args]
  local out=$1 jit=${2:-} gen=${3:-}
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 simulation/rig/gen_piperx_rig.py --scene table_clean --wrist-seg ${jit:+--jitter $jit} $gen
    rm -rf $out && mkdir -p $out && cd $out
    gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    timeout 300 python3 /demo/simulation/bridge/capture_frames.py --out /demo/$out --world $SCENE --gt || RC=\$?
    kill \$GZ_PID; wait \$GZ_PID 2>/dev/null
    exit \$RC"
}
if [[ "$MODE" == seg-build ]]; then
  exec docker build -t $SEG_IMAGE perception/docker
fi
if [[ "$MODE" == seg-capture ]]; then
  SCENE=piperx_table_clean
  seg_capture "${2:-output/seg_capture}" "${SEG_JITTER:-}"
  exit $?
fi
if [[ "$MODE" == seg-serve ]]; then
  exec docker run "${TTY[@]}" "${SEG_ARGS[@]}" $SEG_IMAGE \
    python -m perception.service.server --model "${SEG_MODEL:-$SEG_MODEL_DEFAULT}" --port "${SEG_PORT:-47200}"
fi
if [[ "$MODE" == seg-test ]]; then
  SCENE=piperx_table_clean
  OUT=output/seg_test
  rm -rf $OUT && mkdir -p $OUT
  CAPS=(); RO=()
  # offline on saved captures (with gt/), default tools/fixtures/sim/seg_cap*; SEG_LIVE=1 = fresh sim captures
  [[ "${SEG_LIVE:-0}" == 1 ]] || SEG_CAPTURES=${SEG_CAPTURES:-$(echo tools/fixtures/sim/seg_cap*)}
  [[ -n "${SEG_CAPTURES:-}" ]] && saved_captures "$SEG_CAPTURES"
  for i in $(seq 1 "${SEG_RUNS:-3}"); do
    [[ -n "${SEG_CAPTURES:-}" ]] && break
    J=""; [[ $i -gt 1 ]] && J=$((i + ${SEG_SEED:-0}))
    echo "== capture cap$i (jitter seed: ${J:-none})"
    seg_capture $OUT/captures/cap$i "$J" > $OUT/capture_cap$i.log 2>&1 || { cat $OUT/capture_cap$i.log; echo "FAIL capture cap$i"; exit 1; }
    tail -n 5 $OUT/capture_cap$i.log
    CAPS+=(/demo/$OUT/captures/cap$i)
  done
  RC=0
  timeout "${SEG_TEST_TIMEOUT:-3600}" docker run "${SEG_ARGS[@]}" "${RO[@]}" $SEG_IMAGE \
    python -m tools.tests.seg_test --captures "${CAPS[@]}" --out /demo/$OUT/eval \
    --models "${SEG_MODELS:-$SEG_MODEL_DEFAULT}" || RC=$?
  cp $OUT/eval/summary.txt $OUT/eval/results.json $OUT/ 2>/dev/null || true
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/results.json $OUT/capture_cap*.log "$SIM_METRICS_DIR"/
  fi
  if [[ -n "${SIM_DATA_DIR:-}" ]]; then
    M="${SEG_MODELS:-$SEG_MODEL_DEFAULT}"; M=${M%%,*}
    for d in $OUT/eval/$M/cap*/*/; do
      r=$(basename "$(dirname "$d")"); c=$(basename "$d"); mkdir -p "$SIM_DATA_DIR/$r"
      cp "$d/scored.png" "$SIM_DATA_DIR/$r/${c}_scored.png" 2>/dev/null || cp "$d/overlay.png" "$SIM_DATA_DIR/$r/${c}_overlay.png"
    done
  fi
  exit $RC
fi

# ---- Generic pose (FoundationPose) image, captures with GT of any layout, pose-GT test ----
POSE_IMAGE=autodemo-perception-pose:latest
POSE_ARGS=("${SEG_ARGS[@]}" -v "$PWD/perception/.cache/foundationpose":/opt/FoundationPose/weights:ro)
if [[ "$MODE" == pose-build ]]; then
  exec docker build -t $POSE_IMAGE -f perception/docker/Dockerfile.pose perception/docker
fi
if [[ "$MODE" == pose-capture ]]; then
  out=${2:?usage: ./run.sh pose-capture OUT [table_clean|vials] [LAYOUT] [JITTER]}; GS=${3:-table_clean}; L=${4:-}; J=${5:-}
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 simulation/rig/gen_piperx_rig.py --scene $GS ${L:+--layout $L} ${J:+--jitter $J}
    rm -rf $out && mkdir -p $out && cd $out
    gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    timeout 300 python3 /demo/simulation/bridge/capture_frames.py --out /demo/$out --world $SCENE --gt || RC=\$?
    kill \$GZ_PID; wait \$GZ_PID 2>/dev/null
    exit \$RC"
fi
if [[ "$MODE" == pose-test ]]; then
  OUT=output/pose_test
  rm -rf $OUT && mkdir -p $OUT
  CAPS=(); RO=()
  saved_captures "${POSE_CAPTURES:-$(echo tools/fixtures/sim/grasp_cap* tools/fixtures/sim/pose_cap*)}"
  RC=0
  timeout "${POSE_TEST_TIMEOUT:-3600}" docker run "${POSE_ARGS[@]}" "${RO[@]}" $POSE_IMAGE \
    python -m tools.tests.pose_gt_test --captures "${CAPS[@]}" --names $(for c in ${POSE_CAPTURES:-$(echo tools/fixtures/sim/grasp_cap* tools/fixtures/sim/pose_cap*)}; do basename $c; done) \
    --out /demo/$OUT --backends "${POSE_BACKENDS:-legacy,foundationpose}" ${POSE_ARGS_EXTRA:-} || RC=$?
  exit $RC
fi

# ---- Task 6: grasp poses from perception (perception image + Open3D layer) ----
GRASP_IMAGE=autodemo-perception-grasp:latest
if [[ "$MODE" == grasp-build ]]; then
  exec docker build -t $GRASP_IMAGE -f perception/docker/Dockerfile.grasp perception/docker
fi
if [[ "$MODE" == grasp-estimate ]]; then
  CAP=${2:?usage: ./run.sh grasp-estimate CAPTURE_DIR [OUT_DIR] (paths under the repo root)}
  GOUT=${3:-$CAP/t6}
  exec docker run "${SEG_ARGS[@]}" $GRASP_IMAGE python -m perception.pose.grasp_pose \
    --capture /demo/$CAP --out /demo/$GOUT ${GRASP_MASKS:+--masks /demo/$GRASP_MASKS}
fi
if [[ "$MODE" == grasp-test ]]; then
  SCENE=piperx_table_clean
  OUT=output/grasp_test
  rm -rf $OUT && mkdir -p $OUT
  CAPS=(); RO=()
  # offline on saved captures (with gt/), default tools/fixtures/sim/grasp_cap*; GRASP_LIVE=1 = fresh sim captures
  [[ "${GRASP_LIVE:-0}" == 1 ]] || GRASP_CAPTURES=${GRASP_CAPTURES:-$(echo tools/fixtures/sim/grasp_cap*)}
  [[ -n "${GRASP_CAPTURES:-}" ]] && saved_captures "$GRASP_CAPTURES"
  for i in $(seq 1 "${GRASP_RUNS:-3}"); do
    [[ -n "${GRASP_CAPTURES:-}" ]] && break
    J=""; G=""
    [[ $i -gt 1 ]] && J=$((i + ${GRASP_SEED:-100}))
    [[ $i -eq 3 ]] && G="--yaw-offset plate=${GRASP_YAW:-180}"
    echo "== capture cap$i (jitter seed: ${J:-none}${G:+, $G})"
    seg_capture $OUT/captures/cap$i "$J" "$G" > $OUT/capture_cap$i.log 2>&1 || { cat $OUT/capture_cap$i.log; echo "FAIL capture cap$i"; exit 1; }
    grep -E "jitter|yaw offset|captured" $OUT/capture_cap$i.log || true
    CAPS+=(/demo/$OUT/captures/cap$i)
  done
  RC=0
  timeout "${GRASP_TEST_TIMEOUT:-1800}" docker run "${SEG_ARGS[@]}" "${RO[@]}" $GRASP_IMAGE \
    python -m tools.tests.grasp_test --captures "${CAPS[@]}" --out /demo/$OUT/eval \
    --depth-noise "${GRASP_DEPTH_NOISE:-0}" || RC=$?
  cp $OUT/eval/summary.txt $OUT/eval/results.json $OUT/ 2>/dev/null || true
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/results.json $OUT/capture_cap*.log "$SIM_METRICS_DIR"/
    for d in $OUT/eval/cap*/; do cp "$d/grasps.json" "$SIM_METRICS_DIR/$(basename "$d")_grasps.json"; done
  fi
  if [[ -n "${SIM_DATA_DIR:-}" ]]; then
    for d in $OUT/eval/cap*/; do
      c=$(basename "$d"); mkdir -p "$SIM_DATA_DIR/$c" && cp "$d"/*.png "$SIM_DATA_DIR/$c/"
    done
  fi
  exit $RC
fi

# ---- Regression, quick tier: no episodes ----
if [[ "$MODE" == test-quick ]]; then
  set +e
  OUT=output/test_quick
  rm -rf $OUT && mkdir -p $OUT
  T0=$(date +%s)
  step() {   # step NAME CMD... : log $OUT/NAME.log, one result line in $OUT/NAME.res
    local n=$1 t=$(date +%s) rc; shift
    "$@" > $OUT/$n.log 2>&1; rc=$?
    printf '%s  %-12s %4d s  %s\n' "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$n" $(( $(date +%s) - t )) \
      "$(grep -E 'PASS|FAIL' $OUT/$n.log | tail -n 1 | cut -c1-150)" > $OUT/$n.res
    cat $OUT/$n.res
  }
  GT_FILES=(execution/{interfaces,table_clean_loop,pick_planner,vial_task}.py tasks/skills/{__init__,registry,library,context,cli}.py
    perception/{pose/grasp_pose,pose/vial_pose,pose/estimator,pose/relations,pose/rerun_view,service/server,service/client,capture_io,segmentation/segmenter}.py
    tasks/planner/{__init__,agent,mock_model,claude_model,prompts,run}.py)
  host() {   # CPU-only checks, concurrent with the GPU perception step
    step static bash -c "python3 tools/tests/check_layers.py && python3 tools/tests/check_moveit_only.py && python3 tools/tests/check_vial_assets.py && python3 tools/tests/check_generic_pose.py && python3 tools/tests/check_no_gt.py ${GT_FILES[*]}"
    step mock bash -c "python3 -m tools.tests.test_mock && python3 -m tools.tests.test_registry"
    step real_rig bash -c "python3 real_rig/tests/test_backends.py $OUT/real_backends && python3 real_rig/tests/test_executor.py $OUT/real_executor"
  }
  host &
  HOST_PID=$!
  step perception timeout 900 docker run "${SEG_ARGS[@]}" $GRASP_IMAGE python -m tools.tests.perception_offline --out /demo/$OUT/perception
  wait $HOST_PID
  step rig env SIM_METRICS_DIR= "$SELF" rig
  step moveit timeout 900 env SIM_METRICS_DIR= "$SELF" moveit-test
  N=$(cat $OUT/*.res | wc -l); NP=$(grep -c '^PASS' <(cat $OUT/*.res))
  { cat $OUT/{static,mock,real_rig,perception,rig,moveit}.res
    echo "TEST_QUICK $([[ $N == 6 && $NP == 6 ]] && echo PASS || echo FAIL) ($NP/6 steps, $(( $(date +%s) - T0 )) s wall)"; } > $OUT/summary.txt
  tail -n 1 $OUT/summary.txt
  [[ -n "${SIM_METRICS_DIR:-}" ]] && mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/*.log $OUT/perception/summary.txt "$SIM_METRICS_DIR"/ 2>/dev/null
  grep -q '^TEST_QUICK PASS' $OUT/summary.txt
  exit $?
fi

# ---- Task 7: closed loop (sim+bridge+scorer | perception service | MoveIt loop), no GT in the loop ----
# ---- Task S: skill CLI against a running sim (skill-sim) ----
if [[ "$MODE" == skill ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e SKILL_OUT -e LOOP_PROBE_CAPTURE -e LOOP_INJECT -e AUTODEMO_SCENE \
    -e VIAL_DIRECT $MOVEIT_IMAGE bash -c 'source /opt/ros/jazzy/setup.bash; exec python3 -m tools.entry --backend sim skill "$@"' skill "${@:2}"
fi
if [[ "$MODE" == vials-task ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e VIAL_DIRECT -e VIAL_PROBE_CAPTURE -e VIAL_GRASP_FRAMES -e VIAL_IK_S -e VIAL_PLAN_BUDGET_S $MOVEIT_IMAGE bash -c \
    'source /opt/ros/jazzy/setup.bash; exec python3 -m tools.entry --backend sim vials "$@"' vials "${@:2}"
fi
if [[ "$MODE" == planner ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND -e ANTHROPIC_API_KEY -e AUTODEMO_SCENE $MOVEIT_IMAGE bash -c \
    'source /opt/ros/jazzy/setup.bash; exec python3 -m tools.entry --backend sim planner "$@"' planner "${@:2}"
fi
if [[ "$MODE" == table-clean || "$MODE" == skill-sim || "$MODE" == test-e2e || "$MODE" == test-full || "$MODE" == vials-sim || "$MODE" == test-vials || "$MODE" == planner-perceive ]]; then
  set +e   # every step's status is collected below
  GEN_SCENE=table_clean; SCORER=tools/table_clean_score.py
  if [[ "$SCENE" == piperx_vials ]]; then GEN_SCENE=vials; SCORER=tools/vials_score.py; export AUTODEMO_SCENE=vials; fi
  TAG=$$
  PERC=tc_perception_$TAG
  ALLOW='huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'
  # GT-free loop code (tools/tests/check_no_gt.py): execution, skills, perception
  GT_FILES=(execution/{interfaces,table_clean_loop,pick_planner,vial_task}.py tasks/skills/{__init__,registry,library,context,cli}.py
    perception/{pose/grasp_pose,pose/vial_pose,pose/estimator,pose/relations,pose/rerun_view,service/server,service/client,capture_io,segmentation/segmenter}.py)
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  PARGS=(); for a in "${SEG_ARGS[@]}"; do [[ "$a" == --rm ]] || PARGS+=("$a"); done
  cleanup() { docker rm -f $PERC "tc_sim_$TAG" "tc_loop_$TAG" >/dev/null 2>&1 || true; [[ -n "${GPU_PID:-}" ]] && kill $GPU_PID 2>/dev/null || true; }
  trap cleanup EXIT
  start_perception() {   # AUTODEMO_POSE_BACKEND=foundationpose (default) | cpu: generic estimator (pose image); legacy: hand fits
    docker rm -f $PERC >/dev/null 2>&1 || true
    local IMG=$GRASP_IMAGE PA=("${PARGS[@]}" -e AUTODEMO_POSE_BACKEND -e AUTODEMO_RERUN -e POSE_CAMS)
    if [[ "$AUTODEMO_POSE_BACKEND" != legacy ]]; then
      IMG=$POSE_IMAGE; PA+=(-v "$PWD/perception/.cache/foundationpose":/opt/FoundationPose/weights:ro)
    fi
    docker image inspect $IMG >/dev/null 2>&1 || { echo "no image $IMG (pose backend $AUTODEMO_POSE_BACKEND): ./run.sh pose-build" \
      "on tokyo04, or AUTODEMO_POSE_BACKEND=legacy"; return 1; }
    docker run -d --name $PERC "${PA[@]}" $IMG \
      python -m perception.service.server --model "${SEG_MODEL:-$SEG_MODEL_DEFAULT}" --port 47200 >/dev/null
    for _ in $(seq 1 120); do
      curl -sf http://127.0.0.1:47200/health >/dev/null 2>&1 && return 0
      docker ps -q -f name=$PERC | grep -q . || { docker logs $PERC | tail -20; return 1; }
      sleep 2
    done
    return 1
  }
  loop_driver() {   # the task 7 loop: MoveIt image, talks only to the bridge (UDP) and the perception service (HTTP)
    local out=$1
    timeout "${TC_TIMEOUT:-2400}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -e LOOP_ORDER -e LOOP_MAX_ATTEMPTS \
      -e LOOP_INJECT -e LOOP_PROBE_CAPTURE $MOVEIT_IMAGE bash -c \
      "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim loop --no-unpause --out /demo/$out" > $out/loop.log 2>&1 || true
  }
  planner_driver() {  # task P: one planner process (one MoveIt, one bridge client) calls every skill, then LOOP_END
    local out=$1
    timeout "${PLANNER_TIMEOUT:-3600}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND \
      -e LOOP_INJECT -e LOOP_PROBE_CAPTURE -e AUTODEMO_SCENE -e VIAL_DIRECT -e VIAL_GRASP_FRAMES $MOVEIT_IMAGE bash -c \
      "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim planner --no-unpause --out /demo/$out/planner" > $out/planner.log 2>&1 || true
    tail -n 1 $out/planner.log | cut -c1-300
  }
  episode() {   # episode <out dir under the repo root> [jitter seed] [extra gen_piperx_rig args] [driver]
    local out=$1 jit=${2:-} gen=${3:-} driver=${4:-loop_driver} rc=0 VIDEO_ARG=""
    [[ "${SIM_VIDEO:-1}" == 1 ]] && VIDEO_ARG="--video /demo/$out/episode.mp4"   # SIM_VIDEO=0: no MP4 (faster)
    local CAMS=cam_335lg   # SIM_CLOSEUP=1 (with SIM_VIDEO=1): + a video-only close-up camera -> episode_closeup_cam.mp4
    [[ "${SIM_VIDEO:-1}" == 1 && "${SIM_CLOSEUP:-0}" == 1 ]] && { CAMS=cam_335lg,closeup_cam; gen="$gen --closeup-cam"; }
    rm -rf $out && mkdir -p $out
    docker rm -f tc_sim_$TAG tc_loop_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 simulation/rig/gen_piperx_rig.py --scene $GEN_SCENE ${jit:+--jitter $jit} ${TC_BIN_GAP:+--bin-gap $TC_BIN_GAP} $gen > $out/gen.log 2>&1
      cd $out && rm -f MUJOCO_LOG.TXT
      gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
      python3 /demo/simulation/bridge/piperx_bridge.py --world $SCENE > bridge.log 2>&1 &
      python3 /demo/$SCORER --out /demo/$out --world $SCENE --timeout ${TC_TIMEOUT:-2400} > score.log 2>&1 &
      python3 /demo/simulation/sim_test.py --out /demo/$out --log gz_sim.log --world $SCENE --camera $CAMS \
        --status /table_clean/status --label TABLE_CLEAN ${VIDEO_ARG} \
        --timeout $(( ${TC_TIMEOUT:-2400} + 120 )) --allow '$ALLOW' > sim_test.log 2>&1
    " >/dev/null
    $driver $out
    docker rm -f tc_loop_$TAG >/dev/null 2>&1 || true
    rc=$(timeout 600 docker wait tc_sim_$TAG 2>/dev/null || echo 124)
    docker logs tc_sim_$TAG > $out/container.log 2>&1 || true
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    tail -n 20 $out/sim_test.log 2>/dev/null | grep -E "PASS|FAIL" || true
    return $rc
  }
  if [[ "$MODE" == skill-sim || "$MODE" == vials-sim ]]; then
    trap 'cleanup; exit 0' INT TERM
    start_perception || { echo "perception service did not start"; exit 1; }
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    mkdir -p output/skill_sim
    L=${2:-}; [[ -n "$L" ]] || { [[ $GEN_SCENE == vials ]] && L=vials1 || L=nominal; }
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 simulation/rig/gen_piperx_rig.py --scene $GEN_SCENE --layout $L ${SKILL_JITTER:+--jitter $SKILL_JITTER}
      cd output/skill_sim && rm -f MUJOCO_LOG.TXT
      python3 /demo/simulation/bridge/piperx_bridge.py --world $SCENE > bridge.log 2>&1 &
      exec $( [[ "${3:-}" == gui ]] && echo "gz sim -v 3" || echo "gz sim -s --headless-rendering -v 3" ) /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1" >/dev/null
    echo "$MODE ready (layout $L): ./run.sh skill list | ./run.sh skill call describe_scene"
    docker wait tc_sim_$TAG >/dev/null &
    wait $!
    exit 0
  fi
  if [[ "$MODE" == planner-perceive ]]; then   # step 1 only: sim + perception + mock planner --perceive-only, then stop
    L=${2:-}; [[ -n "$L" ]] || L=nominal
    OUT=output/planner_perceive/$L${3:+_j$3}
    rm -rf $OUT && mkdir -p $OUT
    echo "== planner-perceive $L (scene $GEN_SCENE, pose backend $AUTODEMO_POSE_BACKEND) $(date +%T)"
    T0=$(date +%s)
    start_perception || { echo "perception service did not start"; exit 1; }
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 simulation/rig/gen_piperx_rig.py --scene $GEN_SCENE --layout $L ${3:+--jitter $3} > $OUT/gen.log 2>&1
      cd $OUT && rm -f MUJOCO_LOG.TXT
      python3 /demo/simulation/bridge/piperx_bridge.py --world $SCENE > bridge.log 2>&1 &
      exec gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1" >/dev/null
    timeout "${PLANNER_TIMEOUT:-900}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND -e AUTODEMO_SCENE \
      $MOVEIT_IMAGE bash -c "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim planner --perceive-only --out /demo/$OUT/planner" \
      > $OUT/planner.log 2>&1
    RC=$?
    docker logs $PERC > $OUT/perception.log 2>&1 || true
    grep -E '\[planner\]|^\{' $OUT/planner.log | cut -c1-400
    echo "PLANNER_PERCEIVE $([[ $RC == 0 ]] && echo PASS || echo FAIL) ($L, rc $RC, $(( $(date +%s) - T0 )) s wall)" | tee $OUT/summary.txt
    find $OUT -name '*.rrd' -exec ls -l {} \; | tee -a $OUT/summary.txt
    exit $RC
  fi
  episodes() {   # episodes OUT "name|layout|seed|gen;..." : scored planner episodes, resumable; summary via planner_report
    local OUT=$1 EPS=$2 NAMES="" STARTED=0 name layout seed gen spec t0 RC
    mkdir -p $OUT
    export TC_TIMEOUT=${TC_TIMEOUT:-1800} PLANNER_TIMEOUT=${PLANNER_TIMEOUT:-1800}
    python3 tools/tests/check_no_gt.py tasks/planner/{__init__,agent,mock_model,claude_model,prompts,run}.py \
      "${GT_FILES[@]}" > $OUT/gt_check.txt 2>&1
    local GT_RC=$?
    tail -n 1 $OUT/gt_check.txt
    IFS=';' read -ra EPL <<< "$EPS"
    for spec in "${EPL[@]}"; do
      IFS='|' read -r name layout seed gen <<< "$spec"
      NAMES="${NAMES:+$NAMES,}$name"
      if [[ -f $OUT/$name/result.json ]]; then echo "== $name: done before, skipped ($(cat $OUT/$name/result.json))"; continue; fi
      [[ $STARTED == 1 ]] || { start_perception || { echo "perception service did not start"; return 1; }; STARTED=1; }
      echo "== episode $name (layout $layout, jitter seed: ${seed:-none}${gen:+, $gen}) $(date +%T)"
      t0=$(date +%s)
      RC=0; episode $OUT/$name "$seed" "--layout $layout $gen" planner_driver || RC=$?
      # key frames instead of a video: the scene camera at every perception capture (skill order)
      mkdir -p $OUT/$name/frames
      for c in $OUT/$name/planner/skills/*/cap*/; do
        [[ -f $c/cam_335lg/color.png ]] && cp $c/cam_335lg/color.png "$OUT/$name/frames/$(basename "$(dirname "$c")")_$(basename "$c").png"
      done
      printf '{"name": "%s", "layout": "%s", "seed": "%s", "gen": "%s"}\n' "$name" "$layout" "$seed" "$gen" > $OUT/$name/spec.json
      echo "{\"rc\": $RC, \"wall_s\": $(( $(date +%s) - t0 ))}" > $OUT/$name/result.json
      if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
        m="$SIM_METRICS_DIR/$name"; mkdir -p "$m"
        cp $OUT/$name/{summary.json,summary.txt,score.log,sim_test.log,bridge.log,gz_sim.log,gen.log,planner.log,spec.json,result.json} "$m"/ 2>/dev/null || true
        cp $OUT/$name/planner/{transcript.json,planner_summary.json} "$m"/ 2>/dev/null || true
        [[ $RC == 0 ]] || cp -r $OUT/$name/frames "$m"/ 2>/dev/null || true
      fi
    done
    python3 tools/reports/planner_report.py $OUT $GT_RC "$NAMES" | tee $OUT/summary.txt
    RC=${PIPESTATUS[0]}
    [[ -n "${SIM_METRICS_DIR:-}" ]] && cp $OUT/summary.txt $OUT/summary.json $OUT/gt_check.txt "$SIM_METRICS_DIR"/ 2>/dev/null
    return $RC
  }
  if [[ "$MODE" == test-e2e ]]; then
    export SIM_VIDEO=${SIM_VIDEO:-0}
    OUT=output/test_e2e
    rm -rf $OUT
    S=${E2E_SEED:-601}
    episodes $OUT "cop$S|cup_on_plate|$S|"
    exit $?
  fi
  if [[ "$MODE" == test-vials ]]; then
    export SIM_VIDEO=${SIM_VIDEO:-0}
    OUT=output/test_vials
    [[ "${VIALS_FRESH:-0}" == 1 ]] && rm -rf $OUT
    mkdir -p $OUT && rm -f $OUT/DONE
    episodes $OUT "${VIALS_EPISODES:-v1_nominal|vials1||}"
    RC=$?
    touch $OUT/DONE
    exit $RC
  fi
  if [[ "$MODE" == test-full ]]; then
    export SIM_VIDEO=${SIM_VIDEO:-0}
    OUT=output/test_full
    [[ "${FULL_FRESH:-0}" == 1 ]] && rm -rf $OUT
    mkdir -p $OUT && rm -f $OUT/DONE
    [[ -f $OUT/seed ]] || echo "${FULL_SEED:-$(( 1000 + 10#$(date +%j) * 10 ))}" > $OUT/seed   # fresh seeds per night, fixed on resume
    B=$(cat $OUT/seed)
    QRC=0
    if [[ -f $OUT/quick.rc ]]; then QRC=$(cat $OUT/quick.rc); echo "== test-quick: done before (rc $QRC)"
    else "$SELF" test-quick > $OUT/quick.log 2>&1 || QRC=$?; echo $QRC > $OUT/quick.rc; cp output/test_quick/summary.txt $OUT/quick_summary.txt; tail -n 1 $OUT/quick_summary.txt; fi
    EPS=${FULL_EPISODES:-"tc$((B+1))|nominal|$((B+1))|;tc$((B+2))|nominal|$((B+2))|;tc$((B+3))|nominal|$((B+3))|;tc$((B+4))_flip|nominal|$((B+4))|--yaw-offset plate=180;cup$((B+5))|cup_only|$((B+5))|;cop_nominal|cup_on_plate||;cop$((B+6))|cup_on_plate|$((B+6))|;cop$((B+7))|cup_on_plate|$((B+7))|"}
    ERC=0; episodes $OUT/episodes "$EPS" || ERC=$?
    { cat $OUT/quick_summary.txt 2>/dev/null; cat $OUT/episodes/summary.txt
      echo "TEST_FULL $([[ $QRC == 0 && $ERC == 0 ]] && echo PASS || echo FAIL) (quick rc $QRC, episodes rc $ERC, seeds from $B)"; } > $OUT/summary.txt
    tail -n 1 $OUT/summary.txt
    touch $OUT/DONE
    [[ $QRC == 0 && $ERC == 0 ]]
    exit $?
  fi
  if [[ "$MODE" == table-clean ]]; then
    OUT=output/table_clean/ep1
    start_perception || { echo "perception service did not start"; exit 1; }
    G=""; [[ -n "${TC_YAW:-}" ]] && G="--yaw-offset plate=$TC_YAW"
    RC=0; episode $OUT "${TC_JITTER:-}" "$G" || RC=$?
    if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
      mkdir -p "$SIM_METRICS_DIR" && cp $OUT/{summary.json,summary.txt,loop_summary.json,loop.log,score.log,sim_test.log,bridge.log,gz_sim.log,gen.log,trace.json} "$SIM_METRICS_DIR"/ 2>/dev/null || true
    fi
    if [[ -n "${SIM_DATA_DIR:-}" ]]; then
      mkdir -p "$SIM_DATA_DIR" && cp $OUT/episode.mp4 $OUT/trace.json $OUT/loop_summary.json "$SIM_DATA_DIR"/ 2>/dev/null || true
    fi
    exit $RC
  fi
fi

echo "unknown mode: $MODE (./run.sh without arguments lists the modes)"; exit 2
