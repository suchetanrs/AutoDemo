#!/usr/bin/env bash
# AutoDemo modes (Gazebo Kura + MuJoCo sim, MoveIt, perception), each in Docker. Run from the repo root.
#   ./run.sh shell      interactive shell in the gz container
# Every sim mode runs ONE sim container (gz-kura-mujoco: Gazebo Kura + ROS 2 Jazzy + ros_gz) started with
# simulation/launch_sim.sh: models + worlds generated into a temp folder of the container (SIM_KEEP_GENERATED=1 copies
# them to output/sim_generated/), gz sim, ros_gz_bridge and the rig's ROS 2 interface (simulation/README.md); the
# pipeline (MoveIt image) talks to it over ROS 2 (CycloneDDS, ROS_DOMAIN_ID 73, localhost) like to the real rig.
#   ./run.sh rig        bimanual PiperX rig world, headless: PASS/FAIL test (tools/tests/rig_test.py) + camera
#                       frames in output/piperx_rig/frames/; SIM_FRAMES_DIR=/abs/path copies them
#   ./run.sh rig-gui    the rig with the Gazebo GUI, running, + its ROS 2 interface (drive it with the rig's actions)
#   ./run.sh moveit-build  build the MoveIt 2 Jazzy image (planning/docker/Dockerfile, context planning/: + planning_interfaces)
#   ./run.sh moveit-test   rig sim (headless, running) + planning node + T3 test of its API
#                          (tools/tests/moveit_test.py): PASS/FAIL in
#                          output/moveit_test/summary.txt; SIM_METRICS_DIR copies it
#   ./run.sh moveit-sim [gui]  rig sim only (headless, or with the GUI), running; then use
#   ./run.sh planning          the planning node (planning/server/node.py: /planning/* actions + services) against a
#                              running sim / rig (PIPERX_PROFILE=sim|real)
#   ./run.sh moveit-shell      a shell in the MoveIt container (python3 -c 'from planning.client import PlannerClient ...')
#   ./run.sh planning-smoke [LAYOUT]  vials world (default vials3) + perception + planning node: perceive, load the scene,
#                       choose a grasp (committed grasps, candidates.py), pre-grasp and back, grippers both arms
#                       (tools/tests/planning_smoke.py) -> output/planning_smoke/summary.txt
#   ./run.sh seg-capture [DIR]  table_clean sim (headless) -> one synchronized RGB/depth/
#                       camera_info set per camera in DIR (default output/seg_capture),
#                       scorer-only label maps in DIR/gt/ (system_tests/capture_frames.py, gz side).
#                       SEG_JITTER=<seed> perturbs object poses (+-2 cm, +-10 deg) and lights
#   ./run.sh perception  the perception ROS 2 node (perception/node.py, pose image): /perception/perceive/<scene>
#                       (std_srvs/Trigger) -> /perception/detections (vision_msgs/Detection3DArray) + /perception/scene
#   ./run.sh perceive-sim [LAYOUT] [JITTER]  step 1 over ROS 2 only, NO MoveIt: sim (LAYOUT nominal | cup_only |
#                       cup_on_plate | vials1|2|3 | vials_lying) + perception node + one /perception/perceive/<scene>
#                       call -> output/perceive_sim/<LAYOUT>/perception/{perception.json,perceive.rrd,overlay_<cam>.png}
#   ./run.sh seg-test   task 5 test (pose image): Grounded-SAM2 masks (objects.yaml prompts) on fixtures played on the camera
#                       topics and grabbed over ROS 2 (default tools/fixtures/sim/seg_cap*, SEG_CAPTURES="DIR ..." others)
#                       scored against their sim segmentation labels (gt/):
#                       PASS/FAIL in output/seg_test/summary.txt; SEG_LIVE=1: SEG_RUNS (3) fresh sim captures
#                       instead (run 1 nominal, the others jittered); SIM_METRICS_DIR /
#                       SIM_DATA_DIR copy metrics / overlays
#   ./run.sh pose-build  build THE perception image autodemo-perception-pose (perception/docker/Dockerfile.pose: segmenter +
#                       FoundationPose from ThirdParty/fetch.sh clones, sm_86/89 only: tokyo04 / rig GPUs, NOT the laptop); weights in
#                       perception/.cache/foundationpose (README "EC2")
#   ./run.sh pose-capture OUT [table_clean|vials] [LAYOUT] [JITTER]  one capture with scorer-only gt/ (object_poses.json
#                       incl. static models) of any layout (vials_lying: + a tube lying in a dish)
#   ./run.sh pose-test   pose-GT test (tools/tests/pose_gt_test.py; fixtures played on the topics, perception called over
#                       ROS 2) on tools/fixtures/sim/{grasp,pose}_cap* (POSE_CAPTURES="DIR ...") -> output/pose_test
#   ./run.sh table-clean  closed loop from perception only (no sim GT in the loop): sim + scorer (sim image),
#                       perception node (pose image), planning node + execution/table_clean_loop.py (MoveIt image).
#                       One episode in output/table_clean/ep1: summary.{txt,json} (scorer checks), loop.log,
#                       loop/{loop_summary.json,perceive_<k>/}, planning.log, episode.mp4. TC_JITTER=<seed>, TC_YAW=<plate deg>,
#                       TC_BIN_GAP=<m> min bin-object gap for jittered scenes (default 0.01, 0 = off)
#   ./run.sh skill-sim [LAYOUT]  task S: table_clean sim (headless) + perception node, idle, for
#                       skill calls from another terminal. LAYOUT: nominal (default) | cup_only | cup_on_plate;
#                       SKILL_JITTER=<seed> jitters it. The first skill call unpauses the world. Ctrl-C stops all.
#   ./run.sh skill ARGS  task S skill CLI (tasks/skills/cli.py, MoveIt image) against a running skill-sim:
#                       skill list | specs | tools | call NAME ['{"max_attempts": 2}'] (tasks/skills/README.md)
#   ./run.sh planner ARGS  task P planner episode (tasks/planner/run.py, MoveIt image) against a running skill-sim:
#                       planner [--backend mock|claude] [--out output/planner] [--perceive-only] (tasks/planner/README.md)
#   ./run.sh planner-perceive [LAYOUT] [JITTER]  step 1 only, self-contained: sim (LAYOUT nominal (default) | cup_only |
#                       cup_on_plate | vials1|2|3 | vials_lying: vials* = the vials scene) + perception node + the mock
#                       planner with --perceive-only (capture -> describe_scene -> stop; no skills, no motion) ->
#                       output/planner_perceive/<LAYOUT>/: planner.log, planner/{transcript,planner_summary}.json and
#                       planner/skills/01_describe_scene/cap/{perception.json,perceive.rrd,overlay_<cam>.png}
# Vials (left arm picks each tube from the rack, hands it to the right arm, which lays it in a free dish):
#   ./run.sh vials-sim [LAYOUT]  vials world (vials1 | vials2 | vials3; SKILL_JITTER=<seed>) + perception node + planning node,
#                       running, idle, for `./run.sh vials-task`
#   ./run.sh vials-task ARGS  execution/vial_task.py (ROS 2 client of the perception + planning nodes) against a running
#                       vials-sim: --out /demo/DIR [--max-tubes N] [--plan-only]
#   ./run.sh test-vials  scored vial task episodes (sim + scorer tools/vials_score.py, perception node, a fresh planning node
#                       + execution/vial_task.py per episode): VIALS_EPISODES="name|layout|seed|gen;..." (default one vials1
#                       nominal), output/test_vials/<name>/ (summary, vials/vial_summary.json, frames/), resumable like
#                       test-full (VIALS_FRESH=1 wipes); VIALS_TIMEOUT (1800 s) per task run
# Regression tiers (tools/README.md "Regression"): no video (SIM_VIDEO=1 records the episodes; + SIM_CLOSEUP=1: a video-only close-up camera at the vials handover), sim profile at 2x speed
#   ./run.sh test-quick  ~4 min, no episodes: static checks (layers, MoveIt-only, vial assets, generic pose, GT-free, assets regen in the gz image), mock planner +
#                       skill registry, real_rig fake-arm tests, perception offline on tools/fixtures (pose image: T5 masks +
#                       pose-GT vs sim GT, real/vials sanity), T2 rig, T3 moveit-test -> output/test_quick/summary.txt
#   ./run.sh test-e2e    one scored cup_on_plate table-clean episode (E2E_SEED, default 601; execution/table_clean_loop.py
#                       -> scorer; report tools/reports/loop_report.py) -> output/test_e2e/; perception overlays in <ep>/frames/
#   ./run.sh test-full   nightly: test-quick, then FULL_EPISODES (default: nominal x3 + plate 180 + cup_only + cup_on_plate
#                       nominal + 2 jittered, seeds FULL_SEED+k, FULL_SEED fixed per output dir) with one warm perception
#                       service; resumable (episodes with result.json are skipped; FULL_FRESH=1 wipes);
#                       output/test_full/{summary.txt,DONE}; SIM_METRICS_DIR gets each episode as it ends
# Perception (step 1) always runs in the pose image autodemo-perception-pose (tokyo04 / an sm_86/89 GPU, not the laptop).
# Gazebo comes from ThirdParty/gazebo/ws, ros_gz from ThirdParty/ros_gz/ws (simulation/gz/build_gz.sh [ros_gz]), mounted at
# /opt/gz_ws, /opt/ros_gz_ws.
set -euo pipefail
SELF=$(realpath "$0")
cd "$(dirname "$0")/.."   # repo root: every path below is relative to it, mounted at /demo
[[ -f ThirdParty/gazebo/ws/install/setup.bash ]] || { echo "Build Gazebo first: simulation/gz/build_gz.sh"; exit 1; }
[[ -f ThirdParty/ros_gz/ws/install/setup.bash ]] || { echo "Build ros_gz first: simulation/gz/build_gz.sh ros_gz"; exit 1; }
MODE="${1:-}"
[[ -n "$MODE" ]] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2; }
SCENE=piperx_rig
[[ "$MODE" == table-clean* || "$MODE" == seg-* || "$MODE" == skill* || "$MODE" == planner* || "$MODE" == test-e2e || "$MODE" == test-full ]] && SCENE=piperx_table_clean
[[ "$MODE" == vials* || "$MODE" == test-vials || "$MODE" == planning-smoke ]] && SCENE=piperx_vials
[[ "$MODE" == pose-capture ]] && SCENE=piperx_${3:-table_clean}
[[ "$MODE" == planner-perceive && "${2:-}" == vials* ]] && SCENE=piperx_vials
[[ "$MODE" == perceive-sim ]] && { SCENE=piperx_table_clean; [[ "${2:-}" == vials* ]] && SCENE=piperx_vials; }
IMAGE=gz-kura-mujoco:latest

# Allow the container to talk to the (X)Wayland display
if [[ "$MODE" == rig-gui || ( "$MODE" == moveit-sim && "${2:-}" == gui ) || ( "$MODE" == vials-sim && "${3:-}" == gui ) ]]; then
  xhost +SI:localuser:"$(id -un)" >/dev/null
fi

TTY=(); [[ -t 0 ]] && TTY=(-it)
SIM_CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/autodemo/sim_collision   # CoACD pieces of the rig links (first launch ~80 s)
mkdir -p "$SIM_CACHE"
# DDS: one loopback CycloneDDS config for sim + perception (+ MoveIt), dds_configs/cyclonedds_local.xml (repo at /demo);
# SYSTEM_DEFAULT = the rmw adds no discovery settings of its own, the XML decides
ROS_ENV=(-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  -e CYCLONEDDS_URI=file:///demo/dds_configs/cyclonedds_local.xml)
DOCKER_ARGS=(
  --rm "${TTY[@]}" --gpus all --net host --ipc host
  -e DISPLAY="${DISPLAY:-:0}"
  -e QT_QPA_PLATFORM=xcb
  # Hybrid-graphics laptop: render on the RTX GPU, not the Intel iGPU
  -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia
  -e GZ_PARTITION=$SCENE "${ROS_ENV[@]}"
  -v "$SIM_CACHE":/sim_cache -e SIM_CACHE_DIR=/sim_cache
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw
  -e GZ_SIM_SYSTEM_PLUGIN_PATH=/demo/simulation/rig
  -e PYTHONPATH=/demo:/opt/gz_ws/install/lib/python
  # MuJoCo noslip pass removes soft-contact friction creep (ThirdParty/gazebo/patches/)
  -e GZ_MUJOCO_NOSLIP_ITERATIONS="${GZ_MUJOCO_NOSLIP_ITERATIONS:-10}"
  # Bigger MuJoCo arena: ~330 contacts (cup pieces in the bin + a grasp) overflowed the default one
  -e GZ_MUJOCO_MEMORY_MB="${GZ_MUJOCO_MEMORY_MB:-64}"
  # MP4 on the GPU encoder: software x264 ("slow" preset) runs in the render thread
  # and cuts the RTF. NONE = software. NVENC has no fallback if a session can't open.
  -e GZ_VIDEO_ALLOWED_ENCODERS="${GZ_VIDEO_ALLOWED_ENCODERS:-NVENC}"
  -v "$PWD/ThirdParty/gazebo/ws":/opt/gz_ws -v "$PWD/ThirdParty/ros_gz/ws":/opt/ros_gz_ws
  -v "$PWD":/demo
  -w /demo
)

if [[ "$MODE" == shell ]]; then
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash
fi

# ---- Planning: the MoveIt 2 planning node (ROS 2 Jazzy image), a ROS 2 client of the rig's interface (sim or real) ----
MOVEIT_IMAGE=piperx-moveit-jazzy:latest
MOVEIT_ARGS=(
  --rm --net host -u "$(id -u):$(id -g)" -e HOME=/tmp "${ROS_ENV[@]}" -e PIPERX_PROFILE
  -v "$PWD":/demo -w /demo -e PYTHONPATH=/demo -v "$PWD/ThirdParty/ros_gz/ws":/opt/ros_gz_ws:ro
)
# ROS 2 environment in the MoveIt container: Jazzy + planning_interfaces (in the image) + ros_gz_interfaces (sim world
# control service, mounted)
ROS_SRC='source /opt/ros/jazzy/setup.bash; source /opt/planning_ws/install/local_setup.bash
  source /opt/ros_gz_ws/install/local_setup.bash'
planning_node() {   # planning_node NAME LOG: the planning node (planning/server/node.py), detached; up = its actions answer
  local name=$1 log=$2 a args=()
  for a in "${MOVEIT_ARGS[@]}"; do [[ "$a" == --rm ]] || args+=("$a"); done
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run -d --name "$name" "${args[@]}" $MOVEIT_IMAGE bash -c "$ROS_SRC; exec python3 -m planning.server.node" >/dev/null
  for a in 1 2 3; do   # the check client itself sometimes dies at start-up (core dump): try it again, same node
    if docker exec "$name" bash -c "$ROS_SRC; timeout 180 python3 -c 'from planning.client import PlannerClient; PlannerClient(wait=170)'" >> "${log%.log}_check.log" 2>&1; then
      return 0
    fi
    docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -q true || break
  done
  docker logs "$name" > "$log" 2>&1; tail -20 "$log"
  return 1
}
if [[ "$MODE" == moveit-build ]]; then
  exec docker build -t $MOVEIT_IMAGE -f planning/docker/Dockerfile planning
fi
if [[ "$MODE" == moveit-shell ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c "$ROS_SRC; exec bash"
fi
if [[ "$MODE" == planning ]]; then   # the planning node alone, against whatever serves the rig interface (sim or rig)
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c "$ROS_SRC; exec python3 -m planning.server.node"
fi
# sim container: generated world + gz sim + ros_gz_bridge + the rig's ROS 2 interface (+ /tf)
if [[ "$MODE" == moveit-sim ]]; then
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    mkdir -p output/$SCENE-moveit && cd output/$SCENE-moveit && exec /demo/simulation/launch_sim.sh --run $( [[ "${2:-}" == gui ]] && echo --gui )"
fi
if [[ "$MODE" == moveit-test ]]; then
  OUT=output/moveit_test
  mkdir -p $OUT output/$SCENE-moveit
  SIM_NAME=piperx_sim_$$ PLAN_NAME=planning_$$
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  docker run -d --name $SIM_NAME "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    cd output/$SCENE-moveit && exec /demo/simulation/launch_sim.sh --run" >/dev/null
  trap 'docker logs $SIM_NAME > output/$SCENE-moveit/container.log 2>&1; docker logs $PLAN_NAME > $OUT/planning.log 2>&1
    docker rm -f $SIM_NAME $PLAN_NAME >/dev/null 2>&1' EXIT
  RC=0
  planning_node $PLAN_NAME $OUT/planning.log || { echo "FAIL  planning node did not come up"; exit 1; }
  timeout "${MOVEIT_TEST_TIMEOUT:-1500}" docker run "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c \
    "$ROS_SRC; python3 -m tools.tests.moveit_test --out /demo/$OUT" || RC=$?
  # the gz log must be clean too (same allow-list as ./run.sh rig)
  if grep -E '\[Err\]|Nan, Inf or huge' output/$SCENE-moveit/gz_sim.log \
      | grep -vE 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'; then
    echo "FAIL  gz log has errors (output/$SCENE-moveit/gz_sim.log)"; RC=1
  fi
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt output/$SCENE-moveit/{gz_sim,bridge,sim_rig}.log "$SIM_METRICS_DIR"/
  fi
  exit $RC
fi

if [[ "$MODE" == rig || "$MODE" == rig-gui ]]; then
  OUT=output/$SCENE
  mkdir -p $OUT
  RC=0
  if [[ "$MODE" == rig-gui ]]; then
    exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd $OUT && exec /demo/simulation/launch_sim.sh --gui --run"
  fi
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    cd $OUT && rm -rf frames && exec /demo/simulation/launch_sim.sh --no-ros -- \
      python3 /demo/tools/tests/rig_test.py --out /demo/$OUT --frames /demo/$OUT/frames --log gz_sim.log \
      --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'
  " || RC=$?
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt $OUT/gz_sim.log "$SIM_METRICS_DIR"/
  fi
  if [[ -n "${SIM_FRAMES_DIR:-}" ]]; then
    mkdir -p "$SIM_FRAMES_DIR" && cp $OUT/frames/*.png "$SIM_FRAMES_DIR"/
  fi
  exit $RC
fi

# ---- Perception (step 1): ONE image, autodemo-perception-pose (segmenter + FoundationPose), own container ----
POSE_IMAGE=autodemo-perception-pose:latest
[[ "$MODE" == seg-* || "$MODE" == pose-* || "$MODE" == perce* || "$MODE" == table-clean* || "$MODE" == skill* || "$MODE" == planner* || "$MODE" == test-* || "$MODE" == vials* ]] && mkdir -p perception/.cache
SEG_ARGS=(--rm --gpus all --net host --ipc host -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/cache
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$PWD/perception/.cache":/cache -v "$PWD":/demo -w /demo -e PYTHONPATH=/demo "${ROS_ENV[@]}"
  -v "$PWD/perception/.cache/foundationpose":/opt/FoundationPose/weights:ro)
saved_captures() {   # saved_captures "DIR DIR ..." -> CAPS + read-only mounts RO (offline seg-test / pose-test, no sim)
  local k=0 c; CAPS=(); RO=()
  for c in $1; do k=$((k + 1)); RO+=(-v "$(realpath "$c")":/captures/cap$k:ro); CAPS+=(/captures/cap$k); done
}
seg_capture() {   # seg_capture <out dir under the repo root> [jitter seed] [extra gen_piperx_rig args]
  local out=$1 jit=${2:-} gen=${3:-}
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    rm -rf $out && mkdir -p $out && cd $out
    exec /demo/simulation/launch_sim.sh --no-ros --scene table_clean --wrist-seg ${jit:+--jitter $jit} $gen -- \
      timeout 300 python3 /demo/system_tests/capture_frames.py --out /demo/$out --world $SCENE --gt"
}
if [[ "$MODE" == seg-capture ]]; then
  SCENE=piperx_table_clean
  seg_capture "${2:-output/seg_capture}" "${SEG_JITTER:-}"
  exit $?
fi
if [[ "$MODE" == perception ]]; then
  exec docker run "${TTY[@]}" "${SEG_ARGS[@]}" -e AUTODEMO_RERUN -e POSE_CAMS $POSE_IMAGE python -m perception.node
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
  timeout "${SEG_TEST_TIMEOUT:-3600}" docker run "${SEG_ARGS[@]}" "${RO[@]}" $POSE_IMAGE \
    python -m tools.tests.seg_test --captures "${CAPS[@]}" --out /demo/$OUT/eval || RC=$?
  cp $OUT/eval/summary.txt $OUT/eval/results.json $OUT/ 2>/dev/null || true
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/results.json $OUT/capture_cap*.log "$SIM_METRICS_DIR"/
  fi
  if [[ -n "${SIM_DATA_DIR:-}" ]]; then
    for d in $OUT/eval/cap*/*/; do
      r=$(basename "$(dirname "$d")"); c=$(basename "$d"); mkdir -p "$SIM_DATA_DIR/$r"
      cp "$d/scored.png" "$SIM_DATA_DIR/$r/${c}_scored.png" 2>/dev/null || cp "$d/overlay.png" "$SIM_DATA_DIR/$r/${c}_overlay.png"
    done
  fi
  exit $RC
fi

# ---- Pose image build, captures with GT of any layout, pose-GT test ----
if [[ "$MODE" == pose-build ]]; then
  # pinned sources (+ our patches) into ThirdParty/<module>/src, then build from the repo root (Dockerfile.pose.dockerignore)
  ThirdParty/fetch.sh foundationpose nvdiffrast pytorch3d
  DOCKER_BUILDKIT=1 exec docker build -t $POSE_IMAGE -f perception/docker/Dockerfile.pose .
fi
if [[ "$MODE" == pose-capture ]]; then
  out=${2:?usage: ./run.sh pose-capture OUT [table_clean|vials] [LAYOUT] [JITTER]}; GS=${3:-table_clean}; L=${4:-}; J=${5:-}
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    rm -rf $out && mkdir -p $out && cd $out
    exec /demo/simulation/launch_sim.sh --no-ros --scene $GS ${L:+--layout $L} ${J:+--jitter $J} -- \
      timeout 300 python3 /demo/system_tests/capture_frames.py --out /demo/$out --world $SCENE --gt"
fi
if [[ "$MODE" == pose-test ]]; then
  OUT=output/pose_test
  rm -rf $OUT && mkdir -p $OUT
  CAPS=(); RO=()
  saved_captures "${POSE_CAPTURES:-$(echo tools/fixtures/sim/grasp_cap* tools/fixtures/sim/pose_cap*)}"
  RC=0
  timeout "${POSE_TEST_TIMEOUT:-3600}" docker run "${SEG_ARGS[@]}" "${RO[@]}" $POSE_IMAGE \
    python -m tools.tests.pose_gt_test --captures "${CAPS[@]}" --names $(for c in ${POSE_CAPTURES:-$(echo tools/fixtures/sim/grasp_cap* tools/fixtures/sim/pose_cap*)}; do basename $c; done) \
    --out /demo/$OUT ${POSE_ARGS_EXTRA:-} || RC=$?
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
  GT_FILES=(execution/{interfaces,table_clean_loop,vial_task}.py tasks/skills/{__init__,registry,library,context,cli}.py
    perception/{pose/rgbd,pose/estimator,pose/relations,pose/overlay,pose/rerun_view,node,ros_capture,capture_io,segmentation/segmenter}.py
    tasks/planner/{__init__,agent,mock_model,claude_model,prompts,run}.py)
  host() {   # CPU-only checks, concurrent with the GPU perception step
    step static bash -c "python3 tools/tests/check_layers.py && python3 tools/tests/check_moveit_only.py && python3 tools/tests/check_vial_assets.py && python3 tools/tests/check_generic_pose.py && python3 tools/tests/check_no_gt.py ${GT_FILES[*]} \
      && docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/demo:ro -w /demo -e PYTHONPATH=/demo $IMAGE python3 tools/tests/check_assets.py"
    step mock bash -c "python3 -m tools.tests.test_mock && python3 -m tools.tests.test_registry"
    step real_rig bash -c "python3 real_rig/tests/test_backends.py $OUT/real_backends && python3 real_rig/tests/test_executor.py $OUT/real_executor"
  }
  host &
  HOST_PID=$!
  step perception timeout 900 docker run "${SEG_ARGS[@]}" $POSE_IMAGE python -m tools.tests.perception_offline --out /demo/$OUT/perception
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

# ---- Task 7: closed loop (sim+scorer | perception node | MoveIt loop), no GT in the loop ----
# ---- Task S: skill CLI against a running sim (skill-sim) ----
if [[ "$MODE" == skill ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e SKILL_OUT -e LOOP_PROBE_CAPTURE -e LOOP_INJECT -e AUTODEMO_SCENE \
    -e VIAL_DIRECT $MOVEIT_IMAGE bash -c "$ROS_SRC"'; exec python3 -m tools.entry --backend sim skill "$@"' skill "${@:2}"
fi
if [[ "$MODE" == vials-task ]]; then   # ROS 2 client of the perception + planning nodes (vials-sim, or the rig)
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c "$ROS_SRC"'; exec python3 -m execution.vial_task "$@"' \
    vial_task "${@:2}"
fi
if [[ "$MODE" == planner ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND -e ANTHROPIC_API_KEY -e AUTODEMO_SCENE $MOVEIT_IMAGE bash -c \
    "$ROS_SRC"'; exec python3 -m tools.entry --backend sim planner "$@"' planner "${@:2}"
fi
if [[ "$MODE" == table-clean || "$MODE" == skill-sim || "$MODE" == test-e2e || "$MODE" == test-full || "$MODE" == vials-sim || "$MODE" == test-vials || "$MODE" == planner-perceive || "$MODE" == perceive-sim || "$MODE" == planning-smoke ]]; then
  set +e   # every step's status is collected below
  GEN_SCENE=table_clean; SCORER=tools/table_clean_score.py
  if [[ "$SCENE" == piperx_vials ]]; then GEN_SCENE=vials; SCORER=tools/vials_score.py; export AUTODEMO_SCENE=vials; fi
  TAG=$$
  PERC=tc_perception_$TAG PLAN=tc_planning_$TAG
  ALLOW='huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'
  # GT-free loop code (tools/tests/check_no_gt.py): execution, skills, perception
  GT_FILES=(execution/{interfaces,table_clean_loop,vial_task}.py tasks/skills/{__init__,registry,library,context,cli}.py
    perception/{pose/rgbd,pose/estimator,pose/relations,pose/overlay,pose/rerun_view,node,ros_capture,capture_io,segmentation/segmenter}.py)
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  PARGS=(); for a in "${SEG_ARGS[@]}"; do [[ "$a" == --rm ]] || PARGS+=("$a"); done
  cleanup() { docker rm -f $PERC $PLAN "tc_sim_$TAG" "tc_loop_$TAG" >/dev/null 2>&1 || true; [[ -n "${GPU_PID:-}" ]] && kill $GPU_PID 2>/dev/null || true; }
  trap cleanup EXIT
  start_perception() {   # the perception ROS 2 node in the pose image
    docker rm -f $PERC >/dev/null 2>&1 || true
    docker image inspect $POSE_IMAGE >/dev/null 2>&1 || { echo "no image $POSE_IMAGE: ./run.sh pose-build (tokyo04)"; return 1; }
    docker run -d --name $PERC "${PARGS[@]}" -e AUTODEMO_RERUN -e POSE_CAMS $POSE_IMAGE python -m perception.node >/dev/null
    # up = its services answer discovery (a ROS 2 client in the same container)
    docker exec $PERC python -m perception.node wait --timeout 300 >/dev/null 2>&1 && return 0
    docker logs $PERC 2>&1 | tail -20
    return 1
  }
  task_nodes() {   # per sim episode: perception restarted after the first one (a new sim starts its clock at 0: the node's
    # tf buffer from the last episode would be in the future), a fresh planning node
    local out=$1
    if [[ -n "${EPISODE_DONE:-}" ]]; then start_perception || { echo "perception node did not restart"; docker rm -f tc_sim_$TAG >/dev/null 2>&1; return 1; }; fi
    EPISODE_DONE=1
    planning_node $PLAN $out/planning.log || planning_node $PLAN $out/planning.log \
      || { echo "planning node did not start"; docker rm -f tc_sim_$TAG >/dev/null 2>&1; return 1; }
  }
  loop_driver() {   # table clean: execution/table_clean_loop.py (MoveIt image); ROS 2 only (perception + planning nodes)
    local out=$1
    task_nodes $out || return 1
    timeout "${TC_TIMEOUT:-2400}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -e LOOP_ORDER -e LOOP_MAX_ATTEMPTS \
      $MOVEIT_IMAGE bash -c "$ROS_SRC; python3 -m execution.table_clean_loop --out /demo/$out/loop" > $out/loop.log 2>&1 || true
    docker logs $PLAN > $out/planning.log 2>&1 || true
    docker rm -f $PLAN >/dev/null 2>&1 || true
    tail -n 1 $out/loop.log | cut -c1-300
  }
  planner_driver() {  # task P: one planner process (one MoveIt, one sim ROS 2 client) calls every skill, then LOOP_END
    local out=$1
    timeout "${PLANNER_TIMEOUT:-3600}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND \
      -e LOOP_INJECT -e LOOP_PROBE_CAPTURE -e AUTODEMO_SCENE -e VIAL_DIRECT -e VIAL_GRASP_FRAMES $MOVEIT_IMAGE bash -c \
      "$ROS_SRC; python3 -m tools.entry --backend sim planner --no-unpause --out /demo/$out/planner" > $out/planner.log 2>&1 || true
    tail -n 1 $out/planner.log | cut -c1-300
  }
  vial_driver() {   # vial task: a fresh planning node + execution/vial_task.py (MoveIt image); ROS 2 only, like on the rig
    local out=$1
    task_nodes $out || return 1
    timeout "${VIALS_TIMEOUT:-1800}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c \
      "$ROS_SRC; python3 -m execution.vial_task --out /demo/$out/vials" > $out/vials.log 2>&1 || true
    docker logs $PLAN > $out/planning.log 2>&1 || true
    docker rm -f $PLAN >/dev/null 2>&1 || true
    tail -n 1 $out/vials.log | cut -c1-300
  }
  episode() {   # episode <out dir under the repo root> [jitter seed] [extra gen_piperx_rig args] [driver]
    local out=$1 jit=${2:-} gen=${3:-} driver=${4:-loop_driver} rc=0 VIDEO_ARG=""
    [[ "${SIM_VIDEO:-1}" == 1 ]] && VIDEO_ARG="--video /demo/$out/episode.mp4"   # SIM_VIDEO=0: no MP4 (faster)
    local CAMS=cam_335lg   # SIM_CLOSEUP=1 (with SIM_VIDEO=1): + a video-only close-up camera -> episode_closeup_cam.mp4
    [[ "${SIM_VIDEO:-1}" == 1 && "${SIM_CLOSEUP:-0}" == 1 ]] && { CAMS=cam_335lg,closeup_cam; gen="$gen --closeup-cam"; }
    rm -rf $out && mkdir -p $out
    docker rm -f tc_sim_$TAG tc_loop_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd $out && exec /demo/simulation/launch_sim.sh --scene $GEN_SCENE ${jit:+--jitter $jit} ${TC_BIN_GAP:+--bin-gap $TC_BIN_GAP} $gen -- bash -c '
        python3 /demo/$SCORER --out /demo/$out --world $SCENE --timeout ${TC_TIMEOUT:-2400} > score.log 2>&1 &
        python3 /demo/system_tests/sim_test.py --out /demo/$out --log gz_sim.log --world $SCENE --camera $CAMS \
          --status /table_clean/status --label TABLE_CLEAN ${VIDEO_ARG} \
          --timeout $(( ${TC_TIMEOUT:-2400} + 120 )) --allow \"$ALLOW\" > sim_test.log 2>&1'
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
    start_perception || { echo "perception node did not start"; exit 1; }
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    mkdir -p output/skill_sim
    L=${2:-}; [[ -n "$L" ]] || { [[ $GEN_SCENE == vials ]] && L=vials1 || L=nominal; }
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd output/skill_sim && exec /demo/simulation/launch_sim.sh --run $( [[ "${3:-}" == gui ]] && echo --gui ) --scene $GEN_SCENE \
        --layout $L ${SKILL_JITTER:+--jitter $SKILL_JITTER}" >/dev/null
    planning_node $PLAN output/skill_sim/planning.log || { echo "planning node did not start"; exit 1; }
    echo "$MODE ready (layout $L, sim running, perception + planning nodes up): ./run.sh skill list | ./run.sh skill call describe_scene"
    docker wait tc_sim_$TAG >/dev/null &
    wait $!
    exit 0
  fi
  if [[ "$MODE" == perceive-sim ]]; then   # step 1 over ROS 2 only (no MoveIt): sim + perception node + one perceive call
    L=${2:-}; [[ -n "$L" ]] || L=nominal
    PSCENE=table; [[ $GEN_SCENE == vials ]] && PSCENE=vials
    OUT=output/perceive_sim/$L${3:+_j$3}
    rm -rf $OUT && mkdir -p $OUT
    echo "== perceive-sim $L (sim scene $GEN_SCENE, perception scene $PSCENE) $(date +%T)"
    T0=$(date +%s)
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd $OUT && exec /demo/simulation/launch_sim.sh --run --scene $GEN_SCENE --layout $L ${3:+--jitter $3}" >/dev/null
    start_perception || { echo "perception node did not start"; docker logs tc_sim_$TAG > $OUT/container.log 2>&1; exit 1; }
    sleep "${PERCEIVE_SETTLE_S:-5}"     # objects settle after the world starts running
    timeout "${PERCEIVE_TIMEOUT:-900}" docker exec $PERC python -m perception.node call $PSCENE --out-dir /demo/$OUT/perception \
      --param dump_frames=true > $OUT/call.log 2>&1
    RC=$?
    docker logs $PERC > $OUT/perception.log 2>&1 || true
    docker logs tc_sim_$TAG > $OUT/container.log 2>&1 || true
    cat $OUT/call.log | cut -c1-400
    echo "PERCEIVE_SIM $([[ $RC == 0 ]] && echo PASS || echo FAIL) ($L, rc $RC, $(( $(date +%s) - T0 )) s wall)" | tee $OUT/summary.txt
    find $OUT -name '*.rrd' -exec ls -l {} \; | tee -a $OUT/summary.txt
    exit $RC
  fi
  if [[ "$MODE" == planning-smoke ]]; then   # sim (running) + perception + planning node + tools/tests/planning_smoke.py
    L=${2:-vials3}
    OUT=output/planning_smoke/$L
    rm -rf $OUT && mkdir -p $OUT
    echo "== planning-smoke $L $(date +%T)"
    T0=$(date +%s)
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd $OUT && exec /demo/simulation/launch_sim.sh --run --scene $GEN_SCENE --layout $L" >/dev/null
    start_perception || { echo "perception node did not start"; exit 1; }
    planning_node $PLAN $OUT/planning.log || { echo "planning node did not start"; exit 1; }
    sleep "${PERCEIVE_SETTLE_S:-5}"
    timeout "${PERCEIVE_TIMEOUT:-900}" docker exec $PERC python -m perception.node call vials --out-dir /demo/$OUT/perception \
      > $OUT/call.log 2>&1 || { cat $OUT/call.log | cut -c1-400; echo "perceive failed"; exit 1; }
    timeout "${PLANNING_SMOKE_TIMEOUT:-1200}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c \
      "$ROS_SRC; python3 -m tools.tests.planning_smoke --out /demo/$OUT" 2>&1 | tee $OUT/smoke.log
    RC=${PIPESTATUS[0]}
    docker logs $PERC > $OUT/perception.log 2>&1 || true
    docker logs $PLAN > $OUT/planning.log 2>&1 || true
    docker logs tc_sim_$TAG > $OUT/container.log 2>&1 || true
    echo "PLANNING_SMOKE $([[ $RC == 0 ]] && echo PASS || echo FAIL) ($L, rc $RC, $(( $(date +%s) - T0 )) s wall)" | tee $OUT/summary.txt
    exit $RC
  fi
  if [[ "$MODE" == planner-perceive ]]; then   # step 1 only: sim + perception + mock planner --perceive-only, then stop
    L=${2:-}; [[ -n "$L" ]] || L=nominal
    OUT=output/planner_perceive/$L${3:+_j$3}
    rm -rf $OUT && mkdir -p $OUT
    echo "== planner-perceive $L (scene $GEN_SCENE) $(date +%T)"
    T0=$(date +%s)
    start_perception || { echo "perception node did not start"; exit 1; }
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      cd $OUT && exec /demo/simulation/launch_sim.sh --scene $GEN_SCENE --layout $L ${3:+--jitter $3}" >/dev/null
    timeout "${PLANNER_TIMEOUT:-900}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND -e AUTODEMO_SCENE \
      $MOVEIT_IMAGE bash -c "$ROS_SRC; python3 -m tools.entry --backend sim planner --perceive-only --out /demo/$OUT/planner" \
      > $OUT/planner.log 2>&1
    RC=$?
    docker logs $PERC > $OUT/perception.log 2>&1 || true
    grep -E '\[planner\]|^\{' $OUT/planner.log | cut -c1-400
    echo "PLANNER_PERCEIVE $([[ $RC == 0 ]] && echo PASS || echo FAIL) ($L, rc $RC, $(( $(date +%s) - T0 )) s wall)" | tee $OUT/summary.txt
    find $OUT -name '*.rrd' -exec ls -l {} \; | tee -a $OUT/summary.txt
    exit $RC
  fi
  vials_report() {   # vials_report OUT GT_RC NAMES: per episode the scorer (sim GT) + the vial task's own summary
    python3 - "$@" <<'PY'
import json, os, sys
out, gt_rc, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}
n = 0
for name in names:
    sm, vs = load(f"{out}/{name}/summary.json"), load(f"{out}/{name}/vials/vial_summary.json")
    ok = bool(sm.get("pass_all"))
    n += ok
    failed = [c["name"] for c in sm.get("checks", []) if not c["pass"]]
    print(f"{'PASS' if ok else 'FAIL'}  {name}: scorer {len(sm.get('checks', [])) - len(failed)}/{len(sm.get('checks', []))}, "
          f"episode {sm.get('wall_s')} s, task {vs.get('wall_s')} s: {vs.get('outcome')}, verified {vs.get('verified')}"
          + (f"\n      FAILED checks: {failed}" if failed else ""))
    for t in vs.get("tubes", []):
        print(f"      {t['vial']} -> {t.get('dish')}: {t['outcome'][:120]} ({t.get('wall_s')} s, planning {t.get('plan_s')} s, "
              f"fit {t.get('fit')}, jaws {t.get('jaws')})")
print(f"{'PASS' if gt_rc == 0 else 'FAIL'}  task code free of sim GT APIs (gt_check.txt)")
allok = n == len(names) and gt_rc == 0
print(f"VIALS_TEST {'PASS' if allok else 'FAIL'} ({n}/{len(names)} episodes)")
sys.exit(0 if allok else 1)
PY
  }
  episodes() {   # episodes OUT "name|layout|seed|gen;..." : scored episodes (EP_DRIVER, default loop_driver), resumable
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
      [[ $STARTED == 1 ]] || { start_perception || { echo "perception node did not start"; return 1; }; STARTED=1; }
      echo "== episode $name (layout $layout, jitter seed: ${seed:-none}${gen:+, $gen}) $(date +%T)"
      t0=$(date +%s)
      RC=0; episode $OUT/$name "$seed" "--layout $layout $gen" ${EP_DRIVER:-loop_driver} || RC=$?
      # key frames instead of a video: the scene camera at every perception capture (skill order / vial task calls)
      mkdir -p $OUT/$name/frames
      for c in $OUT/$name/planner/skills/*/cap*/; do
        [[ -f $c/cam_335lg/color.png ]] && cp $c/cam_335lg/color.png "$OUT/$name/frames/$(basename "$(dirname "$c")")_$(basename "$c").png"
      done
      for c in $OUT/$name/{vials,loop}/*/; do
        for f in $c/overlay_*.png; do [[ -f $f ]] && cp $f "$OUT/$name/frames/$(basename "$c")_$(basename "$f")"; done
      done
      printf '{"name": "%s", "layout": "%s", "seed": "%s", "gen": "%s"}\n' "$name" "$layout" "$seed" "$gen" > $OUT/$name/spec.json
      echo "{\"rc\": $RC, \"wall_s\": $(( $(date +%s) - t0 ))}" > $OUT/$name/result.json
      if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
        m="$SIM_METRICS_DIR/$name"; mkdir -p "$m"
        cp $OUT/$name/{summary.json,summary.txt,score.log,sim_test.log,bridge.log,sim_rig.log,gz_sim.log,gen.log,planner.log,loop.log,spec.json,result.json} "$m"/ 2>/dev/null || true
        cp $OUT/$name/planner/{transcript.json,planner_summary.json} "$m"/ 2>/dev/null || true
        [[ $RC == 0 ]] || cp -r $OUT/$name/frames "$m"/ 2>/dev/null || true
      fi
    done
    if [[ "${EP_DRIVER:-}" == vial_driver ]]; then vials_report $OUT $GT_RC "$NAMES" | tee $OUT/summary.txt
    elif [[ "${EP_DRIVER:-}" == planner_driver ]]; then python3 tools/reports/planner_report.py $OUT $GT_RC "$NAMES" | tee $OUT/summary.txt
    else python3 tools/reports/loop_report.py $OUT $GT_RC "$NAMES" | tee $OUT/summary.txt; fi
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
    EP_DRIVER=vial_driver episodes $OUT "${VIALS_EPISODES:-v1_nominal|vials1||}"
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
    start_perception || { echo "perception node did not start"; exit 1; }
    G=""; [[ -n "${TC_YAW:-}" ]] && G="--yaw-offset plate=$TC_YAW"
    RC=0; episode $OUT "${TC_JITTER:-}" "$G" || RC=$?
    if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
      mkdir -p "$SIM_METRICS_DIR" && cp $OUT/{summary.json,summary.txt,loop/loop_summary.json,loop.log,planning.log,score.log,sim_test.log,bridge.log,sim_rig.log,gz_sim.log,gen.log} "$SIM_METRICS_DIR"/ 2>/dev/null || true
    fi
    if [[ -n "${SIM_DATA_DIR:-}" ]]; then
      mkdir -p "$SIM_DATA_DIR" && cp $OUT/episode.mp4 $OUT/loop/loop_summary.json "$SIM_DATA_DIR"/ 2>/dev/null || true
    fi
    exit $RC
  fi
fi

echo "unknown mode: $MODE (./run.sh without arguments lists the modes)"; exit 2
