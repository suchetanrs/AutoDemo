#!/usr/bin/env bash
# Run the Panda can-on-plate demo (Gazebo Kura + MuJoCo physics) in Docker.
#   ./run.sh            GUI on your desktop + MP4 in output/
#   ./run.sh headless   server only (GPU EGL rendering) + MP4 in output/
#   ./run.sh shell      interactive shell in the container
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
#   ./run.sh table-clean-gt    task 4: rig + plate/bowl/bin (simulation/worlds/piperx_table_clean.sdf,
#                       generated), scripted ground-truth pick of plate and bowl into the bin
#                       (tools/tests/table_clean_gt.py) driven by sim_test.py: PASS/FAIL in
#                       output/table_clean_gt/summary.{txt,json}, MP4 output/table_clean_gt.mp4,
#                       initial scene frame output/table_clean_gt/initial_scene.png.
#                       SIM_METRICS_DIR copies summary + logs, SIM_DATA_DIR the MP4 + frame
#   ./run.sh table-clean-gui   the same world with the Gazebo GUI, idle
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
#   ./run.sh table-clean-test  TC_RUNS (5) episodes, fresh sim each (ep1 nominal, the others jittered
#                       +-2 cm/+-10 deg with seeds TC_SEED+k, episode TC_FLIP_EP (5) also turns the plate
#                       by TC_YAW (180) deg; TC_NOMINAL=0: ep1 jittered too, seed TC_SEED+1), one perception
#                       service for all; GT-free check of the loop
#                       code; output/table_clean_test/summary.{txt,json}; SIM_METRICS_DIR / SIM_DATA_DIR copy
#                       metrics+logs / MP4s+traces+renders
#   ./run.sh skill-sim [LAYOUT]  task S: table_clean sim + bridge (headless) + perception service, idle, for
#                       skill calls from another terminal. LAYOUT: nominal (default) | cup_only | cup_on_plate;
#                       SKILL_JITTER=<seed> jitters it. The first skill call unpauses the world. Ctrl-C stops all.
#   ./run.sh skill ARGS  task S skill CLI (tasks/skills/cli.py, MoveIt image) against a running skill-sim:
#                       skill list | specs | tools | call NAME ['{"max_attempts": 2}'] (tasks/skills/README.md)
#   ./run.sh skill-test  task S: SKILL_RUNS (1) episodes, fresh sim each, layout SKILL_LAYOUT (nominal), seeds
#                       SKILL_JITTER+k-1 if set; each skill of SKILL_SEQ (pick_bowl_place_in_tub,pick_plate_place_in_tub)
#                       is a separate `skills.cli call` process, then the task 7 scorer checks every object is in
#                       the bin: output/skill_test/summary.{txt,json}; SIM_METRICS_DIR / SIM_DATA_DIR copy them
#   ./run.sh planner ARGS  task P planner episode (tasks/planner/run.py, MoveIt image) against a running skill-sim:
#                       planner [--backend mock|claude] [--out output/planner] (tasks/planner/README.md)
#   ./run.sh planner-test  task P: the mock LLM planner clears each scene of PLANNER_EPISODES (default: T7b's
#                       nominal seeds 401-405 with 405 plate +180, cup_on_plate nominal + seeds 601, 602), fresh
#                       sim each, one planner process per episode, then the task 7 scorer. Resumable: episodes
#                       with output/planner_test/<name>/result.json are skipped (PLANNER_FRESH=1 wipes);
#                       SIM_METRICS_DIR / SIM_DATA_DIR get each episode as soon as it ends
# The demo is driven by simulation/sim_test.py: PASS/FAIL per check in
# output/can_on_plate/summary.{json,txt}; exit code 0 = PASS.
# SIM_METRICS_DIR=/abs/path also copies the summary there.
# Kitchen / mobile Panda modes are archived: archive/gz_mujoco_demo/run.sh.
# Gazebo itself comes from simulation/gz/gz_ws (built by simulation/gz/build_gz.sh), mounted at /opt/gz_ws.
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root: every path below is relative to it, mounted at /demo
[[ -f simulation/gz/gz_ws/install/setup.bash ]] || { echo "Build Gazebo first: simulation/gz/build_gz.sh"; exit 1; }
MODE="${1:-gui}"
SCENE=can_on_plate
[[ "$MODE" == rig* || "$MODE" == moveit* ]] && SCENE=piperx_rig
[[ "$MODE" == table-clean* || "$MODE" == seg-* || "$MODE" == skill* || "$MODE" == planner* ]] && SCENE=piperx_table_clean
IMAGE=gz-kura-mujoco:latest

# Allow the container to talk to the (X)Wayland display
if [[ "$MODE" == gui || "$MODE" == rig-gui || "$MODE" == table-clean-gui || ( "$MODE" == moveit-sim && "${2:-}" == gui ) ]]; then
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
  -e GZ_SIM_SYSTEM_PLUGIN_PATH=/demo/simulation/rig:/demo/simulation/panda
  -e PYTHONPATH=/demo:/opt/gz_ws/install/lib/python
  # MuJoCo noslip pass removes soft-contact friction creep (simulation/gz/docker/patches/)
  -e GZ_MUJOCO_NOSLIP_ITERATIONS="${GZ_MUJOCO_NOSLIP_ITERATIONS:-10}"
  # Bigger MuJoCo arena: ~330 contacts (cup pieces in the bin + a grasp) overflowed the default one
  -e GZ_MUJOCO_MEMORY_MB="${GZ_MUJOCO_MEMORY_MB:-64}"
  # MP4 on the GPU encoder: software x264 ("slow" preset) runs in the render thread
  # and cuts the RTF. NONE = software. NVENC has no fallback if a session can't open.
  -e GZ_VIDEO_ALLOWED_ENCODERS="${GZ_VIDEO_ALLOWED_ENCODERS:-NVENC}"
  # table_clean object placements: real (measured on the rig) | legacy (T4 sim-reach placements)
  -e TC_POSES="${TC_POSES:-real}"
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

# ---- Task 4: table cleaning with sim ground truth (the only task allowed to use it) ----
if [[ "$MODE" == table-clean-gt || "$MODE" == table-clean-gui ]]; then
  OUT=output/table_clean_gt
  VIDEO=output/table_clean_gt.mp4
  mkdir -p $OUT
  RC=0
  # world starts paused; sim_test.py starts the MP4 and unpauses; the driver waits for state
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 simulation/rig/gen_piperx_rig.py --scene table_clean
    cd $OUT && rm -f MUJOCO_LOG.TXT result.json initial_scene.png
    if [[ '$MODE' == table-clean-gui ]]; then exec gz sim -r -v 3 /demo/simulation/worlds/$SCENE.sdf; fi
    gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    python3 /demo/tools/tests/table_clean_gt.py --out /demo/$OUT --world $SCENE \
      --frame /demo/$OUT/initial_scene.png > driver.log 2>&1 &
    DRV_PID=\$!
    RC=0
    python3 /demo/simulation/sim_test.py --out /demo/$OUT --log gz_sim.log \
      --world $SCENE --camera cam_335lg --status /table_clean/status --label TABLE_CLEAN_GT \
      --video /demo/$VIDEO --timeout ${T4_TIMEOUT:-1200} \
      --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000' || RC=\$?
    kill \$DRV_PID 2>/dev/null; wait \$DRV_PID 2>/dev/null
    kill \$GZ_PID; wait \$GZ_PID 2>/dev/null
    exit \$RC
  " || RC=$?
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt $OUT/gz_sim.log $OUT/driver.log "$SIM_METRICS_DIR"/
  fi
  if [[ -n "${SIM_DATA_DIR:-}" ]]; then
    mkdir -p "$SIM_DATA_DIR" && cp $VIDEO $OUT/initial_scene.png "$SIM_DATA_DIR"/ 2>/dev/null || true
  fi
  exit $RC
fi

# ---- Task 5: text-prompted segmentation (perception image, own container) ----
SEG_IMAGE=autodemo-perception:latest
SEG_MODEL_DEFAULT=gdino-base+sam2.1-large+siglip
[[ "$MODE" == seg-* || "$MODE" == grasp-* || "$MODE" == table-clean* || "$MODE" == skill* || "$MODE" == planner* ]] && mkdir -p perception/.cache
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

# ---- Task 7: closed loop (sim+bridge+scorer | perception service | MoveIt loop), no GT in the loop ----
# ---- Task S: skill CLI against a running sim (skill-sim) ----
if [[ "$MODE" == skill ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e SKILL_OUT $MOVEIT_IMAGE bash -c \
    'source /opt/ros/jazzy/setup.bash; exec python3 -m tools.entry --backend sim skill "$@"' skill "${@:2}"
fi
if [[ "$MODE" == planner ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND -e ANTHROPIC_API_KEY $MOVEIT_IMAGE bash -c \
    'source /opt/ros/jazzy/setup.bash; exec python3 -m tools.entry --backend sim planner "$@"' planner "${@:2}"
fi
if [[ "$MODE" == table-clean || "$MODE" == table-clean-test || "$MODE" == skill-test || "$MODE" == skill-sim || "$MODE" == planner-test ]]; then
  set +e   # every step's status is collected below
  SCENE=piperx_table_clean
  TAG=$$
  PERC=tc_perception_$TAG
  ALLOW='huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'
  # GT-free loop code (tools/tests/check_no_gt.py): execution, skills, perception
  GT_FILES=(execution/{interfaces,table_clean_loop,pick_planner}.py tasks/skills/{__init__,registry,library,context,cli}.py
    perception/{pose/grasp_pose,service/server,service/client,capture_io,segmentation/segmenter}.py)
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  PARGS=(); for a in "${SEG_ARGS[@]}"; do [[ "$a" == --rm ]] || PARGS+=("$a"); done
  cleanup() { docker rm -f $PERC "tc_sim_$TAG" "tc_loop_$TAG" >/dev/null 2>&1 || true; [[ -n "${GPU_PID:-}" ]] && kill $GPU_PID 2>/dev/null || true; }
  trap cleanup EXIT
  start_perception() {
    docker rm -f $PERC >/dev/null 2>&1 || true
    docker run -d --name $PERC "${PARGS[@]}" $GRASP_IMAGE \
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
      -e LOOP_CARRY_SLOW -e LOOP_CARRY_VMAX -e LOOP_SWING_DEG -e LOOP_SWING_CLEAR -e LOOP_INJECT -e LOOP_PROBE_CAPTURE $MOVEIT_IMAGE bash -c \
      "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim loop --no-unpause --out /demo/$out" > $out/loop.log 2>&1 || true
  }
  skill_driver() {  # task S: one `skills.cli call` process per skill of SKILL_SEQ, then release the scorer
    local out=$1 k=0 name
    for name in ${SKILL_SEQ//,/ }; do
      k=$((k + 1))
      timeout "${SKILL_TIMEOUT:-1500}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e SKILL_ARGS -e LOOP_INJECT -e LOOP_PROBE_CAPTURE -e LOOP_CARRY_SLOW -e LOOP_CARRY_VMAX $MOVEIT_IMAGE bash -c \
        "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim skill call $name --no-unpause --out /demo/$out/skills \
         --result /demo/$out/skill_${k}_$name.json" > $out/skill_${k}_$name.log 2>&1 || true
      docker rm -f tc_loop_$TAG >/dev/null 2>&1 || true
      tail -n 1 $out/skill_${k}_$name.log | cut -c1-400
    done
    timeout 300 docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e SKILL_ARGS -e LOOP_INJECT -e LOOP_PROBE_CAPTURE -e LOOP_CARRY_SLOW -e LOOP_CARRY_VMAX $MOVEIT_IMAGE bash -c \
      "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim skill end --no-unpause" > $out/skill_end.log 2>&1 || true
  }
  planner_driver() {  # task P: one planner process (one MoveIt, one bridge client) calls every skill, then LOOP_END
    local out=$1
    timeout "${PLANNER_TIMEOUT:-3600}" docker run --name tc_loop_$TAG "${MOVEIT_ARGS[@]}" -w /demo -e PLANNER_BACKEND \
      -e LOOP_INJECT -e LOOP_PROBE_CAPTURE -e LOOP_CARRY_SLOW -e LOOP_CARRY_VMAX $MOVEIT_IMAGE bash -c \
      "source /opt/ros/jazzy/setup.bash; python3 -m tools.entry --backend sim planner --no-unpause --out /demo/$out/planner" > $out/planner.log 2>&1 || true
    tail -n 1 $out/planner.log | cut -c1-300
  }
  episode() {   # episode <out dir under the repo root> [jitter seed] [extra gen_piperx_rig args] [driver]
    local out=$1 jit=${2:-} gen=${3:-} driver=${4:-loop_driver} rc=0
    rm -rf $out && mkdir -p $out
    docker rm -f tc_sim_$TAG tc_loop_$TAG >/dev/null 2>&1 || true
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 simulation/rig/gen_piperx_rig.py --scene table_clean ${jit:+--jitter $jit} ${TC_BIN_GAP:+--bin-gap $TC_BIN_GAP} $gen > $out/gen.log 2>&1
      cd $out && rm -f MUJOCO_LOG.TXT
      gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
      python3 /demo/simulation/bridge/piperx_bridge.py --world $SCENE > bridge.log 2>&1 &
      python3 /demo/tools/table_clean_score.py --out /demo/$out --world $SCENE --timeout ${TC_TIMEOUT:-2400} > score.log 2>&1 &
      python3 /demo/simulation/sim_test.py --out /demo/$out --log gz_sim.log --world $SCENE --camera cam_335lg \
        --status /table_clean/status --label TABLE_CLEAN --video /demo/$out/episode.mp4 \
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
  if [[ "$MODE" == skill-sim ]]; then
    trap 'cleanup; exit 0' INT TERM
    start_perception || { echo "perception service did not start"; exit 1; }
    docker rm -f tc_sim_$TAG >/dev/null 2>&1 || true
    mkdir -p output/skill_sim
    docker run -d --name tc_sim_$TAG "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 simulation/rig/gen_piperx_rig.py --scene table_clean --layout ${2:-nominal} ${SKILL_JITTER:+--jitter $SKILL_JITTER}
      cd output/skill_sim && rm -f MUJOCO_LOG.TXT
      python3 /demo/simulation/bridge/piperx_bridge.py --world $SCENE > bridge.log 2>&1 &
      exec gz sim -s --headless-rendering -v 3 /demo/simulation/worlds/$SCENE.sdf > gz_sim.log 2>&1" >/dev/null
    echo "skill-sim ready (layout ${2:-nominal}): ./run.sh skill list | ./run.sh skill call describe_scene"
    docker wait tc_sim_$TAG >/dev/null &
    wait $!
    exit 0
  fi
  if [[ "$MODE" == skill-test ]]; then
    OUT=output/skill_test
    rm -rf $OUT && mkdir -p $OUT
    SKILL_SEQ=${SKILL_SEQ:-pick_bowl_place_in_tub,pick_plate_place_in_tub}
    python3 tools/tests/check_no_gt.py "${GT_FILES[@]}" > $OUT/gt_check.txt 2>&1
    GT_RC=$?
    tail -n 1 $OUT/gt_check.txt
    start_perception || { echo "perception service did not start"; exit 1; }
    for i in $(seq 1 "${SKILL_RUNS:-1}"); do
      J=""; [[ -n "${SKILL_JITTER:-}" ]] && J=$((SKILL_JITTER + i - 1))
      echo "== episode ep$i (layout ${SKILL_LAYOUT:-nominal}, jitter seed: ${J:-none}, skills $SKILL_SEQ)"
      RC=0; episode $OUT/ep$i "$J" "--layout ${SKILL_LAYOUT:-nominal}" skill_driver || RC=$?
      echo "$RC" > $OUT/ep$i/exit_code
    done
    python3 tools/reports/skills_report.py $OUT ${SKILL_RUNS:-1} $GT_RC "$SKILL_SEQ" | tee $OUT/summary.txt
    RC=${PIPESTATUS[0]}
    if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
      mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/summary.json $OUT/gt_check.txt "$SIM_METRICS_DIR"/ 2>/dev/null
      for d in $OUT/ep*/; do e=$(basename $d); mkdir -p "$SIM_METRICS_DIR/$e"
        cp $d/{summary.json,summary.txt,score.log,sim_test.log,bridge.log,gz_sim.log,gen.log,skill_end.log} $d/skill_*.json $d/skill_*.log "$SIM_METRICS_DIR/$e"/ 2>/dev/null || true; done
    fi
    if [[ -n "${SIM_DATA_DIR:-}" ]]; then
      for d in $OUT/ep*/; do e=$(basename $d); mkdir -p "$SIM_DATA_DIR/$e"
        cp $d/episode.mp4 "$SIM_DATA_DIR/$e"/ 2>/dev/null || true
        for c in $d/skills/*/; do k=$(basename $c); mkdir -p "$SIM_DATA_DIR/$e/$k"
          cp $c/trace.json $c/loop_summary.json $c/skill_result.json "$SIM_DATA_DIR/$e/$k"/ 2>/dev/null || true
          for cp_ in $c/cap*/; do [[ -d $cp_ ]] || continue; mkdir -p "$SIM_DATA_DIR/$e/$k/$(basename $cp_)"
            cp $cp_/*.png $cp_/perception.json "$SIM_DATA_DIR/$e/$k/$(basename $cp_)"/ 2>/dev/null || true; done
        done; done
    fi
    exit $RC
  fi
  if [[ "$MODE" == planner-test ]]; then
    OUT=output/planner_test
    [[ "${PLANNER_FRESH:-0}" == 1 ]] && rm -rf $OUT
    mkdir -p $OUT
    export TC_TIMEOUT=${TC_TIMEOUT:-3600}
    # name|layout|jitter seed|extra gen_piperx_rig args ; ...
    EPS=${PLANNER_EPISODES:-"tc401|nominal|401|;tc402|nominal|402|;tc403|nominal|403|;tc404|nominal|404|;tc405|nominal|405|--yaw-offset plate=180;cop_nominal|cup_on_plate||;cop601|cup_on_plate|601|;cop602|cup_on_plate|602|"}
    python3 tools/tests/check_no_gt.py tasks/planner/{__init__,agent,mock_model,claude_model,prompts,run}.py \
      "${GT_FILES[@]}" > $OUT/gt_check.txt 2>&1
    GT_RC=$?
    tail -n 1 $OUT/gt_check.txt
    NAMES=""; STARTED=0
    IFS=';' read -ra EPL <<< "$EPS"
    for spec in "${EPL[@]}"; do
      IFS='|' read -r name layout seed gen <<< "$spec"
      NAMES="${NAMES:+$NAMES,}$name"
      if [[ -f $OUT/$name/result.json ]]; then echo "== $name: done before, skipped ($(cat $OUT/$name/result.json))"; continue; fi
      [[ $STARTED == 1 ]] || { start_perception || { echo "perception service did not start"; exit 1; }; STARTED=1; }
      echo "== episode $name (layout $layout, jitter seed: ${seed:-none}${gen:+, $gen}) $(date +%T)"
      t0=$(date +%s)
      RC=0; episode $OUT/$name "$seed" "--layout $layout $gen" planner_driver || RC=$?
      printf '{"name": "%s", "layout": "%s", "seed": "%s", "gen": "%s"}\n' "$name" "$layout" "$seed" "$gen" > $OUT/$name/spec.json
      echo "{\"rc\": $RC, \"wall_s\": $(( $(date +%s) - t0 ))}" > $OUT/$name/result.json
      if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
        m="$SIM_METRICS_DIR/$name"; mkdir -p "$m"
        cp $OUT/$name/{summary.json,summary.txt,score.log,sim_test.log,bridge.log,gz_sim.log,gen.log,planner.log,spec.json,result.json} "$m"/ 2>/dev/null || true
        cp $OUT/$name/planner/{transcript.json,planner_summary.json} "$m"/ 2>/dev/null || true
      fi
      if [[ -n "${SIM_DATA_DIR:-}" ]]; then
        dd="$SIM_DATA_DIR/$name"; mkdir -p "$dd"
        cp $OUT/$name/episode.mp4 $OUT/$name/planner/transcript.json "$dd"/ 2>/dev/null || true
        for c in $OUT/$name/planner/skills/*/; do k=$(basename $c); mkdir -p "$dd/$k"
          cp $c/trace.json $c/loop_summary.json $c/skill_result.json "$dd/$k"/ 2>/dev/null || true
          for cp_ in $c/cap*/; do [[ -d $cp_ ]] || continue; mkdir -p "$dd/$k/$(basename $cp_)"
            cp $cp_/*.png $cp_/perception.json "$dd/$k/$(basename $cp_)"/ 2>/dev/null || true; done
        done
      fi
    done
    python3 tools/reports/planner_report.py $OUT $GT_RC "$NAMES" | tee $OUT/summary.txt
    RC=${PIPESTATUS[0]}
    if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
      cp $OUT/summary.txt $OUT/summary.json $OUT/gt_check.txt "$SIM_METRICS_DIR"/ 2>/dev/null || true
    fi
    exit $RC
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
  OUT=output/table_clean_test
  rm -rf $OUT && mkdir -p $OUT
  # GT-free loop: the loop code may not mention any sim ground-truth API (docstrings excluded)
  python3 tools/tests/check_no_gt.py "${GT_FILES[@]}" > $OUT/gt_check.txt 2>&1
  GT_RC=$?
  cat $OUT/gt_check.txt
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 2 > $OUT/gpu_mem.csv 2>/dev/null &
  GPU_PID=$!
  start_perception || { echo "perception service did not start"; exit 1; }
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $OUT/gpu_apps_idle.csv 2>/dev/null || true
  for i in $(seq 1 "${TC_RUNS:-5}"); do
    J=""; G=""
    [[ $i -gt 1 || "${TC_NOMINAL:-1}" == 0 ]] && J=$((i + ${TC_SEED:-200}))
    [[ $i -eq ${TC_FLIP_EP:-5} ]] && G="--yaw-offset plate=${TC_YAW:-180}"
    echo "== episode ep$i (jitter seed: ${J:-none}${G:+, $G})"
    RC=0; episode $OUT/ep$i "$J" "$G" || RC=$?
    echo "$RC" > $OUT/ep$i/exit_code
  done
  kill $GPU_PID 2>/dev/null || true; GPU_PID=""
  python3 tools/reports/table_clean_report.py $OUT ${TC_RUNS:-5} $GT_RC | tee $OUT/summary.txt
  RC=${PIPESTATUS[0]}
  if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
    mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.txt $OUT/summary.json $OUT/gt_check.txt $OUT/gpu_mem.csv "$SIM_METRICS_DIR"/ 2>/dev/null
    for d in $OUT/ep*/; do e=$(basename $d); mkdir -p "$SIM_METRICS_DIR/$e"
      cp $d/{summary.json,summary.txt,loop_summary.json,loop.log,score.log,sim_test.log,bridge.log,gz_sim.log,gen.log} "$SIM_METRICS_DIR/$e"/ 2>/dev/null || true; done
  fi
  if [[ -n "${SIM_DATA_DIR:-}" ]]; then
    for d in $OUT/ep*/; do e=$(basename $d); mkdir -p "$SIM_DATA_DIR/$e"
      cp $d/episode.mp4 $d/trace.json $d/loop_summary.json "$SIM_DATA_DIR/$e"/ 2>/dev/null || true
      for c in $d/cap*/; do k=$(basename $c); mkdir -p "$SIM_DATA_DIR/$e/$k"
        cp $c/*.png $c/perception.json "$SIM_DATA_DIR/$e/$k"/ 2>/dev/null || true
        for cam in $c/masks/*/; do cp $cam/overlay.png "$SIM_DATA_DIR/$e/$k/$(basename $cam)_masks.png" 2>/dev/null || true; done
      done; done
  fi
  exit $RC
fi

# starts paused; simulation/sim_test.py starts recording, then unpauses
GZ_FLAGS="-v 3"
[[ "$MODE" == headless ]] && GZ_FLAGS="-s --headless-rendering -v 3"

# gz runs in output/$SCENE/ so a MUJOCO_LOG.TXT lands there. Known, harmless: at load
# the plugin's mj_forward sees stale ctrl once (README, "Notes on the MuJoCo plugin").
OUT=output/$SCENE
mkdir -p $OUT  # git-ignored, missing in a fresh clone
RC=0
docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
  set +u; source /opt/gz_ws/install/setup.bash; set -u
  python3 simulation/panda/gen_panda_sdf.py /opt/franka_description simulation/models/panda
  cd $OUT && rm -f MUJOCO_LOG.TXT result.json
  gz sim $GZ_FLAGS /demo/simulation/panda/$SCENE.sdf > gz_sim.log 2>&1 &
  GZ_PID=\$!
  RC=0
  python3 /demo/simulation/sim_test.py --out /demo/$OUT --log gz_sim.log \
    --world $SCENE --camera scene_cam --status /pick_place/status --label CAN_ON_PLATE \
    --video /demo/output/$SCENE.mp4 --timeout 180 \
    --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000' || RC=\$?
  if [[ '$MODE' == headless ]]; then kill \$GZ_PID; else
    echo 'Demo finished. Close the Gazebo window to exit.'; wait \$GZ_PID || true; fi
  exit \$RC
" || RC=$?
if [[ -n "${SIM_METRICS_DIR:-}" ]]; then
  mkdir -p "$SIM_METRICS_DIR" && cp $OUT/summary.json $OUT/summary.txt "$SIM_METRICS_DIR"/
fi
exit $RC
