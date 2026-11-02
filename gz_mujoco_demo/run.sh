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
#   ./run.sh moveit-build  build the MoveIt 2 Jazzy image (moveit/docker/Dockerfile)
#   ./run.sh moveit-test   rig sim + UDP bridge (headless) + MoveIt test
#                          (moveit/piperx_moveit/moveit_test.py): PASS/FAIL in
#                          output/moveit_test/summary.txt; SIM_METRICS_DIR copies it;
#                          MOVEIT_VIDEO=1 records output/moveit_test.mp4 (scene camera)
#   ./run.sh moveit-sim [gui]  rig sim + bridge only (headless, or with the GUI); then use
#   ./run.sh moveit-shell      a shell in the MoveIt container (python3 -m piperx_moveit...)
#   ./run.sh table-clean-gt    task 4: rig + plate/bowl/bin (worlds/piperx_table_clean.sdf,
#                       generated), scripted ground-truth pick of plate and bowl into the bin
#                       (scripts/table_clean_gt.py) driven by sim_test.py: PASS/FAIL in
#                       output/table_clean_gt/summary.{txt,json}, MP4 output/table_clean_gt.mp4,
#                       initial scene frame output/table_clean_gt/initial_scene.png.
#                       SIM_METRICS_DIR copies summary + logs, SIM_DATA_DIR the MP4 + frame
#   ./run.sh table-clean-gui   the same world with the Gazebo GUI, idle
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
[[ "$MODE" == rig* || "$MODE" == moveit* ]] && SCENE=piperx_rig
[[ "$MODE" == table-clean* ]] && SCENE=piperx_table_clean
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

# ---- Task 3: MoveIt 2 (ROS 2 Jazzy container) + UDP bridge to the ROS-free sim ----
MOVEIT_IMAGE=piperx-moveit-jazzy:latest
MOVEIT_ARGS=(
  --rm --net host -u "$(id -u):$(id -g)" -e HOME=/tmp
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  -v "$PWD":/demo -w /demo/moveit
)
if [[ "$MODE" == moveit-build ]]; then
  exec docker build -t $MOVEIT_IMAGE moveit/docker
fi
if [[ "$MODE" == moveit-shell ]]; then
  exec docker run "${TTY[@]}" "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c "source /opt/ros/jazzy/setup.bash; exec bash"
fi
# sim + bridge in the gz image; gz starts paused, the MoveIt side unpauses via the bridge
SIM_CMD="set +u; source /opt/gz_ws/install/setup.bash; set -u
  python3 scripts/gen_piperx_rig.py
  mkdir -p output/$SCENE-moveit && cd output/$SCENE-moveit && rm -f MUJOCO_LOG.TXT
  python3 /demo/scripts/piperx_bridge.py > bridge.log 2>&1 &"
if [[ "$MODE" == moveit-sim ]]; then
  GZ="gz sim -s --headless-rendering -v 3"; [[ "${2:-}" == gui ]] && GZ="gz sim -v 3"
  exec docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "$SIM_CMD
    exec $GZ /demo/worlds/$SCENE.sdf"
fi
if [[ "$MODE" == moveit-test ]]; then
  OUT=output/moveit_test
  mkdir -p $OUT output/$SCENE-moveit
  SIM_NAME=piperx_sim_$$
  DARGS=(); for a in "${DOCKER_ARGS[@]}"; do [[ "$a" == --rm || "$a" == -it ]] || DARGS+=("$a"); done
  docker run -d --name $SIM_NAME "${DARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "$SIM_CMD
    exec gz sim -s --headless-rendering -v 3 /demo/worlds/$SCENE.sdf > gz_sim.log 2>&1" >/dev/null
  trap 'docker logs $SIM_NAME > output/$SCENE-moveit/container.log 2>&1; docker rm -f $SIM_NAME >/dev/null 2>&1' EXIT
  RC=0
  timeout "${MOVEIT_TEST_TIMEOUT:-1500}" docker run "${MOVEIT_ARGS[@]}" $MOVEIT_IMAGE bash -c \
    "source /opt/ros/jazzy/setup.bash; python3 -m piperx_moveit.moveit_test --out /demo/$OUT \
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

# ---- Task 4: table cleaning with sim ground truth (the only task allowed to use it) ----
if [[ "$MODE" == table-clean-gt || "$MODE" == table-clean-gui ]]; then
  OUT=output/table_clean_gt
  VIDEO=output/table_clean_gt.mp4
  mkdir -p $OUT
  RC=0
  # world starts paused; sim_test.py starts the MP4 and unpauses; the driver waits for state
  docker run "${DOCKER_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp "$IMAGE" bash -c "
    set +u; source /opt/gz_ws/install/setup.bash; set -u
    python3 scripts/gen_piperx_rig.py --scene table_clean
    cd $OUT && rm -f MUJOCO_LOG.TXT result.json initial_scene.png
    if [[ '$MODE' == table-clean-gui ]]; then exec gz sim -r -v 3 /demo/worlds/$SCENE.sdf; fi
    gz sim -s --headless-rendering -v 3 /demo/worlds/$SCENE.sdf > gz_sim.log 2>&1 &
    GZ_PID=\$!
    python3 /demo/scripts/table_clean_gt.py --out /demo/$OUT --world $SCENE \
      --frame /demo/$OUT/initial_scene.png > driver.log 2>&1 &
    DRV_PID=\$!
    RC=0
    python3 /demo/scripts/sim_test.py --out /demo/$OUT --log gz_sim.log \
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
