#!/usr/bin/env bash
# Run the Panda can-on-plate demo (Gazebo Kura + MuJoCo physics) in Docker.
#   ./run.sh            GUI on your desktop + MP4 in output/
#   ./run.sh headless   server only (GPU EGL rendering) + MP4 in output/
#   ./run.sh shell      interactive shell in the container
#   ./run.sh rig        bimanual PiperX rig (worlds/piperx_rig.sdf, generated): headless
#                       PASS/FAIL test (scripts/rig_test.py) + camera frames in
#                       output/piperx_rig/frames/; SIM_FRAMES_DIR=/abs/path copies them
#   ./run.sh rig-gui    the rig with the Gazebo GUI, idle (drive it over
#                       /piperx/<arm>/joint_cmd, /piperx/<arm>/gripper_cmd)
# The demo is driven by scripts/sim_test.py: PASS/FAIL per check in
# output/can_on_plate/summary.{json,txt}; exit code 0 = PASS.
# SIM_METRICS_DIR=/abs/path also copies the summary there.
# Kitchen / mobile Panda modes are archived: archive/gz_mujoco_demo/run.sh.
# Gazebo itself comes from ./gz_ws (built by ./build_gz.sh), mounted at /opt/gz_ws.
set -euo pipefail
cd "$(dirname "$0")"
[[ -f gz_ws/install/setup.bash ]] || { echo "Build Gazebo first: ./build_gz.sh"; exit 1; }
MODE="${1:-gui}"
SCENE=can_on_plate
[[ "$MODE" == rig* ]] && SCENE=piperx_rig
IMAGE=gz-kura-mujoco:latest

# Allow the container to talk to the (X)Wayland display
if [[ "$MODE" != headless && "$MODE" != rig ]]; then
  xhost +SI:localuser:"$(id -un)" >/dev/null
fi

TTY=(); [[ -t 0 ]] && TTY=(-it)
DOCKER_ARGS=(
  --rm "${TTY[@]}" --gpus all --net host --ipc host
  -e DISPLAY="${DISPLAY:-:0}"
  -e QT_QPA_PLATFORM=xcb
  # Hybrid-graphics laptop: render on the RTX GPU, not the Intel iGPU
  -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia
  -e GZ_SIM_RESOURCE_PATH=/demo/models
  -e GZ_PARTITION=$SCENE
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

if [[ "$MODE" == rig || "$MODE" == rig-gui ]]; then
  OUT=output/$SCENE
  mkdir -p $OUT
  RC=0
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 scripts/gen_piperx_rig.py
    cd $OUT && rm -f MUJOCO_LOG.TXT
    if [[ '$MODE' == rig-gui ]]; then exec gz sim -r -v 3 /demo/worlds/$SCENE.sdf; fi
    rm -rf frames
    gz sim -s --headless-rendering -v 3 /demo/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    RC=0
    python3 /demo/scripts/rig_test.py --out /demo/$OUT --frames /demo/$OUT/frames --log gz_sim.log \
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

# starts paused; scripts/sim_test.py starts recording, then unpauses
GZ_FLAGS="-v 3"
[[ "$MODE" == headless ]] && GZ_FLAGS="-s --headless-rendering -v 3"

# gz runs in output/$SCENE/ so a MUJOCO_LOG.TXT lands there. Known, harmless: at load
# the plugin's mj_forward sees stale ctrl once (README, "Notes on the MuJoCo plugin").
OUT=output/$SCENE
mkdir -p $OUT  # git-ignored, missing in a fresh clone
RC=0
docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
  set +u; source /opt/gz_ws/install/setup.bash; set -u
  python3 scripts/gen_panda_sdf.py /opt/franka_description models/panda
  cd $OUT && rm -f MUJOCO_LOG.TXT result.json
  gz sim $GZ_FLAGS /demo/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
  GZ_PID=\$!
  RC=0
  python3 /demo/scripts/sim_test.py --out /demo/$OUT --log gz_sim.log \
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
