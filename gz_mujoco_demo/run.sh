#!/usr/bin/env bash
# Run the Panda can-on-plate demo (Gazebo Kura + MuJoCo physics) in Docker.
#   ./run.sh            GUI on your desktop + MP4 in output/
#   ./run.sh headless   server only (GPU EGL rendering) + MP4 in output/
#   ./run.sh shell      interactive shell in the container
#   ./run.sh kitchen [headless]   articulated kitchen scene test (no robot) + MP4
#   ./run.sh kitchen_test         same as: ./run.sh kitchen headless
#   ./run.sh kitchen_robot [headless]   mobile Panda smoke test in the kitchen + MP4
#   ./run.sh kitchen_robot_test         same as: ./run.sh kitchen_robot headless
#   ./run.sh skill <name> [headless]    mobile Panda skill test + MP4, name one of
#        fridge_handle drawer_pull cup_pick_place reset_test replay_test
#   ./run.sh episode <fridge|drawer> [headless]   mobile Panda kitchen episode + MP4
#   Kitchen modes take --assets <replicacad|partnet> anywhere (default replicacad):
#   partnet uses the PartNet-Mobility fridge/cabinet (assets/generated_partnet/,
#   worlds/kitchen_partnet*.sdf) and adds a _partnet suffix to outputs and videos.
#   Fast mode (episode and skill modes, opt-in): --step <s> sets the physics step
#   (a multiple of 0.001, e.g. 0.004) and --rtf <x> the real-time factor (0 = as
#   fast as possible; default 1 with --step), --fps <n> the camera / mp4 rate in sim
#   time (default 30). Outputs get a _step<ms>ms suffix.
#   KITCHEN_STEP / KITCHEN_RTF / KITCHEN_FPS in the environment do the same. Fast mode also renders
#   on the GPU and encodes the mp4 with NVENC (KITCHEN_FAST_RENDER=0 keeps the default).
# Gazebo itself comes from ./gz_ws (built by ./build_gz.sh), mounted at /opt/gz_ws.
set -euo pipefail
cd "$(dirname "$0")"
[[ -f gz_ws/install/setup.bash ]] || { echo "Build Gazebo first: ./build_gz.sh"; exit 1; }
ASSETS=replicacad
STEP="${KITCHEN_STEP:-}" RTF="${KITCHEN_RTF:-}" FPS="${KITCHEN_FPS:-}"
ARGS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --assets) ASSETS="${2:?usage: --assets <replicacad|partnet>}"; shift 2 ;;
    --assets=*) ASSETS="${1#--assets=}"; shift ;;
    --step) STEP="${2:?usage: --step <seconds>}"; shift 2 ;;
    --rtf) RTF="${2:?usage: --rtf <factor>}"; shift 2 ;;
    --fps) FPS="${2:?usage: --fps <frames per sim second>}"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}
case $ASSETS in
  replicacad) SFX="" ;;
  partnet) SFX="_partnet" ;;
  *) echo "unknown --assets $ASSETS (replicacad|partnet)"; exit 2 ;;
esac
SCENE=can_on_plate
case "${1:-}" in
  kitchen) SCENE=kitchen; shift ;;
  kitchen_test) SCENE=kitchen; set -- headless ;;
  kitchen_robot) SCENE=kitchen_robot; shift ;;
  kitchen_robot_test) SCENE=kitchen_robot; set -- headless ;;
  skill) SCENE=kitchen_skills
    SKILL_NAME="${2:?usage: ./run.sh skill <fridge_handle|drawer_pull|cup_pick_place|reset_test|replay_test> [headless]}"
    shift 2 ;;
  episode) SCENE=kitchen_episode
    EPISODE_NAME="${2:?usage: ./run.sh episode <fridge|drawer> [headless]}"
    shift 2 ;;
esac
MODE="${1:-gui}"
# Fast mode: world copies get the new step / RTF (sed on the episode/skill world copy)
ASFX=$SFX FAST_SED=() FAST_ENV=()
[[ -n ${KITCHEN_PROFILE:-} ]] && FAST_ENV+=(-e KITCHEN_PROFILE=1)  # per-step timing in the summary
if [[ -n $STEP || -n $RTF || -n $FPS ]]; then
  [[ $SCENE == kitchen_episode || $SCENE == kitchen_skills ]] || { echo "--step/--rtf apply to the episode and skill modes only"; exit 2; }
  STEP=${STEP:-0.001} RTF=${RTF:-1.0}
  FAST_SED=(-e "s|<max_step_size>0.001</max_step_size>|<max_step_size>$STEP</max_step_size>|"
            -e "s|<real_time_factor>1.0</real_time_factor>|<real_time_factor>$RTF</real_time_factor>|")
  # camera rate and mp4 frame rate, both in sim time (the mp4 still plays at real speed)
  [[ -n $FPS ]] && FAST_SED+=(-e "s|<update_rate>30</update_rate>|<update_rate>$FPS</update_rate>|"
                              -e "s|<fps>30</fps>|<fps>$FPS</fps>|")
  FAST_ENV+=(-e KITCHEN_STEP="$STEP")
  # The container has no NVIDIA EGL vendor file, so headless rendering falls back to
  # Mesa llvmpipe, and the mp4 is encoded with libx264 on the CPU: together ~95 ms per
  # frame, more than the physics. Fast mode renders on the GPU (Mesa as fallback) and
  # encodes with NVENC (gz-common falls back to libx264). KITCHEN_FAST_RENDER=0: off.
  if [[ ${KITCHEN_FAST_RENDER:-1} != 0 ]]; then
    FAST_ENV+=(-e __EGL_VENDOR_LIBRARY_FILENAMES=/demo/docker/egl/10_nvidia.json:/usr/share/glvnd/egl_vendor.d/50_mesa.json
               -e GZ_VIDEO_ALLOWED_ENCODERS=NVENC)
  fi
  SFX="${SFX}_step$(awk -v s="$STEP" 'BEGIN { printf "%g", s * 1000 }')ms"
fi
RESOURCE_PATH=/demo/models
[[ $SCENE == kitchen* ]] && RESOURCE_PATH=/demo/models:/demo/assets/generated
[[ $SCENE == kitchen* && $ASSETS == partnet ]] && RESOURCE_PATH=/demo/models:/demo/assets/generated_partnet:/demo/assets/generated
[[ $SCENE != kitchen* && $ASSETS != replicacad ]] && { echo "--assets applies to the kitchen modes only"; exit 2; }
IMAGE=gz-kura-mujoco:latest
# worlds/kitchen*.sdf -> worlds/kitchen_partnet*.sdf for --assets partnet
world() { echo "worlds/${1/kitchen/kitchen$ASFX}.sdf"; }
ensure_models() {  # generate missing kitchen models
  # Room shell + CC0 textures (downloads missing textures once; plain colours if offline)
  if command -v python3 >/dev/null; then python3 -I asset_pipeline/make_room.py
  else docker run --rm --net host -u "$(id -u):$(id -g)" -v "$PWD":/demo -w /demo "$IMAGE" \
    python3 -I asset_pipeline/make_room.py; fi
  for m in fridge kitchen_counter table_01 cup; do
    [[ -f assets/generated/$m/model.sdf ]] || { asset_pipeline/make_replicacad.sh --no-test; break; }
  done
  if [[ $ASSETS == partnet ]]; then
    for m in fridge kitchen_counter; do
      [[ -f assets/generated_partnet/$m/model.sdf ]] || { asset_pipeline/make_partnet.sh --no-test; break; }
    done
  fi
}

# Allow the container to talk to the (X)Wayland display
if [[ "$MODE" != headless ]]; then
  xhost +SI:localuser:"$(id -un)" >/dev/null
fi

TTY=(); [[ -t 0 ]] && TTY=(-it)
DOCKER_ARGS=(
  --rm "${TTY[@]}" --gpus all --net host --ipc host
  -e DISPLAY="${DISPLAY:-:0}"
  -e QT_QPA_PLATFORM=xcb
  # Hybrid-graphics laptop: render on the RTX GPU, not the Intel iGPU
  -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia
  -e GZ_SIM_RESOURCE_PATH="$RESOURCE_PATH"
  -e GZ_PARTITION=$SCENE$SFX
  -e KITCHEN_ASSETS=$ASSETS
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw
  -e GZ_SIM_SYSTEM_PLUGIN_PATH=/demo/scripts
  # MuJoCo noslip pass removes soft-contact friction creep (docker/patches/)
  -e GZ_MUJOCO_NOSLIP_ITERATIONS="${GZ_MUJOCO_NOSLIP_ITERATIONS:-10}"
  # MP4 on the GPU encoder: software x264 ("slow" preset) runs in the render thread
  # and cuts the RTF. NONE = software. NVENC has no fallback if a session can't open.
  -e GZ_VIDEO_ALLOWED_ENCODERS="${GZ_VIDEO_ALLOWED_ENCODERS:-NVENC}"
  -v "$PWD/gz_ws":/opt/gz_ws
  -v "$PWD":/demo
  -w /demo
)

if [[ "$MODE" == shell ]]; then
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash
fi

# starts paused; scripts/pick_place.py starts recording, then unpauses
GZ_FLAGS="-v 3"
[[ "$MODE" == headless ]] && GZ_FLAGS="-s --headless-rendering -v 3"

if [[ $SCENE == kitchen_skills ]]; then
  ensure_models
  # One fresh gz process per run; exit code = test verdict. replay_test records a
  # drawer_pull run, then replays its actions in a second process and compares.
  run_skill() {  # <SKILL> <out dir under output/> <video name> [extra docker args...]
    local skill=$1 out=$2 video=$3; shift 3
    # close-up camera on the skill's target (world copy in the run's output dir)
    local cam="-0.6 -1.2 1.7 0 0.414 2.274"                       # drawer
    [[ $skill == fridge_handle ]] && cam="-2.5 0.9 1.9 0 0.418 0.766"
    [[ $skill == cup_pick_place || $skill == reset_test ]] && cam="2.9 -1.4 1.7 0 0.433 2.411"
    mkdir -p output/$out
    sed -e "s|<pose>2.75 -2.75 2.6 0 0.42 2.40</pose>|<pose>$cam</pose>|" \
        -e "s|<horizontal_fov>1.25</horizontal_fov>|<horizontal_fov>0.9</horizontal_fov>|" \
        ${FAST_SED[@]+"${FAST_SED[@]}"} $(world kitchen_skills) > output/$out/kitchen_skills.sdf
    docker run "${DOCKER_ARGS[@]}" ${FAST_ENV[@]+"${FAST_ENV[@]}"} -u "$(id -u):$(id -g)" -e HOME=/tmp -e SKILL="$skill" \
      -e GZ_PARTITION="skill_${out//\//_}" "$@" \
      -e KITCHEN_TEST_OUT=/demo/output/$out/skill.json "$IMAGE" bash -c "
      set +u; source /opt/gz_ws/install/setup.bash; set -u
      python3 /demo/scripts/gen_panda_sdf.py /opt/franka_description /demo/models/mobile_panda --mobile
      mkdir -p output/$out && cd output/$out && rm -f MUJOCO_LOG.TXT skill.json
      gz sim $GZ_FLAGS /demo/output/$out/kitchen_skills.sdf > gz_sim.log 2>&1 &
      GZ_PID=\$!
      RC=0
      python3 /demo/scripts/kitchen_test.py --out /demo/output/$out --log gz_sim.log \
        --video /demo/output/$video --status /mobile_panda_skill/status --timeout 900 \
        --label SKILL_\${SKILL^^} --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000' || RC=\$?
      if [[ '$MODE' == headless ]]; then kill \$GZ_PID; else
        echo 'Test finished. Close the Gazebo window to exit.'; wait \$GZ_PID || true; fi
      exit \$RC
    "
  }
  case $SKILL_NAME in
    fridge_handle|drawer_pull|cup_pick_place|reset_test)
      RC=0; run_skill "$SKILL_NAME" "skill_$SKILL_NAME$SFX" "skill_$SKILL_NAME$SFX.mp4" || RC=$? ;;
    replay_test)
      RC=0; run_skill drawer_pull skill_replay_test$SFX/record skill_replay_test${SFX}_record.mp4 || RC=$?
      if [[ $RC == 0 ]]; then
        run_skill replay skill_replay_test$SFX skill_replay_test$SFX.mp4 \
          -e REPLAY_DIR=/demo/output/skill_replay_test$SFX/record || RC=$?
      fi ;;
    *) echo "unknown skill: $SKILL_NAME"; exit 2 ;;
  esac
  OUT=output/skill_${SKILL_NAME}$SFX
  if [[ -n "${KITCHEN_METRICS_DIR:-}" ]]; then
    mkdir -p "$KITCHEN_METRICS_DIR" && cp $OUT/summary.json "$KITCHEN_METRICS_DIR"/summary$SFX.json \
      && cp $OUT/summary.txt "$KITCHEN_METRICS_DIR"/summary$SFX.txt
  fi
  exit $RC
fi

if [[ $SCENE == kitchen_episode ]]; then
  # Episodes (scripts/kitchen_episodes.py) run in a copy of the skills world with the
  # episode system and a camera on the action; one fresh gz process; exit code = verdict.
  case $EPISODE_NAME in
    fridge) cam="2.9 -2.6 2.6 0 0.44 2.33"; fov=1.1 ;;
    drawer) cam="-0.6 -1.2 1.7 0 0.414 2.274"; fov=0.9 ;;
    *) echo "unknown episode: $EPISODE_NAME"; exit 2 ;;
  esac
  ensure_models
  OUT=output/episode_$EPISODE_NAME$SFX
  mkdir -p $OUT
  sed -e "s|<module_name>mobile_panda_skill_system</module_name>|<module_name>mobile_panda_episode_system</module_name>|" \
      -e "s|<pose>2.75 -2.75 2.6 0 0.42 2.40</pose>|<pose>$cam</pose>|" \
      -e "s|<horizontal_fov>1.25</horizontal_fov>|<horizontal_fov>$fov</horizontal_fov>|" \
      ${FAST_SED[@]+"${FAST_SED[@]}"} $(world kitchen_skills) > $OUT/kitchen_episode.sdf
  RC=0
  docker run "${DOCKER_ARGS[@]}" ${FAST_ENV[@]+"${FAST_ENV[@]}"} -u "$(id -u):$(id -g)" -e HOME=/tmp -e EPISODE="$EPISODE_NAME" \
    -e GZ_PARTITION="episode_$EPISODE_NAME$SFX" -e KITCHEN_TEST_OUT=/demo/$OUT/episode.json "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 /demo/scripts/gen_panda_sdf.py /opt/franka_description /demo/models/mobile_panda --mobile
    cd $OUT && rm -f MUJOCO_LOG.TXT episode.json
    gz sim $GZ_FLAGS /demo/$OUT/kitchen_episode.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    python3 /demo/scripts/kitchen_test.py --out /demo/$OUT --log gz_sim.log \
      --video /demo/output/episode_$EPISODE_NAME$SFX.mp4 --status /mobile_panda_skill/status --timeout 840 \
      --label EPISODE_${EPISODE_NAME^^} --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000' || RC=\$?
    if [[ '$MODE' == headless ]]; then kill \$GZ_PID; else
      echo 'Episode finished. Close the Gazebo window to exit.'; wait \$GZ_PID || true; fi
    exit \$RC
  " || RC=$?
  if [[ -n "${KITCHEN_METRICS_DIR:-}" ]]; then
    mkdir -p "$KITCHEN_METRICS_DIR" && cp $OUT/summary.json "$KITCHEN_METRICS_DIR"/summary$SFX.json \
      && cp $OUT/summary.txt "$KITCHEN_METRICS_DIR"/summary$SFX.txt
  fi
  exit $RC
fi

if [[ $SCENE == kitchen* ]]; then
  ensure_models
  # kitchen: scene test (no robot); kitchen_robot: mobile Panda smoke test
  PREP=":"; TEST_ARGS=""; VIDEO=kitchen_test$SFX.mp4
  if [[ $SCENE == kitchen_robot ]]; then
    PREP="python3 /demo/scripts/gen_panda_sdf.py /opt/franka_description /demo/models/mobile_panda --mobile"
    # Known, harmless: at load the plugin mj_forward apparently sees stale ctrl after a
    # recompile (MuJoCo zeroes it; the can demo logs the same line)
    TEST_ARGS="--status /mobile_panda/status --label MOBILE_PANDA_SMOKE --timeout 600 --allow 'huge value in CTRL at ACTUATOR [0-9]+\. The simulation is unstable\. Time = 0\.0000'"
    VIDEO=kitchen_robot_test$SFX.mp4
  fi
  # gz runs in output/$OUT/ so a MUJOCO_LOG.TXT lands there; exit code = test verdict
  OUT=$SCENE$SFX
  RC=0
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -e KITCHEN_TEST_OUT=/demo/output/$OUT/kitchen_test.json "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    $PREP
    mkdir -p output/$OUT && cd output/$OUT && rm -f MUJOCO_LOG.TXT kitchen_test.json
    gz sim $GZ_FLAGS /demo/$(world $SCENE) > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    python3 /demo/scripts/kitchen_test.py --out /demo/output/$OUT --log gz_sim.log \
      --video /demo/output/$VIDEO $TEST_ARGS || RC=\$?
    if [[ '$MODE' == headless ]]; then kill \$GZ_PID; else
      echo 'Test finished. Close the Gazebo window to exit.'; wait \$GZ_PID || true; fi
    exit \$RC
  " || RC=$?
  if [[ -n "${KITCHEN_METRICS_DIR:-}" ]]; then
    mkdir -p "$KITCHEN_METRICS_DIR" && cp output/$OUT/summary.json "$KITCHEN_METRICS_DIR"/summary$SFX.json \
      && cp output/$OUT/summary.txt "$KITCHEN_METRICS_DIR"/summary$SFX.txt
  fi
  exit $RC
fi

mkdir -p output  # git-ignored, missing in a fresh clone
docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
  set -e
  source /opt/gz_ws/install/setup.bash
  python3 scripts/gen_panda_sdf.py /opt/franka_description models/panda
  gz sim $GZ_FLAGS worlds/can_on_plate.sdf > output/gz_sim.log 2>&1 &
  GZ_PID=\$!
  python3 scripts/pick_place.py --video /demo/output/can_on_plate.mp4 || true
  if [[ '$MODE' == headless ]]; then kill \$GZ_PID; else
    echo 'Demo finished. Close the Gazebo window to exit.'; wait \$GZ_PID || true; fi
"
