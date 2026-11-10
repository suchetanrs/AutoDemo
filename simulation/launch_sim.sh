#!/usr/bin/env bash
# Bring up the sim INSIDE the sim container (gz-kura-mujoco; tools/run.sh starts it with the repo at /demo):
#   1) generate the rig model + world (simulation/rig/gen_piperx_rig.py) into a temp folder of the container
#      ($SIM_GEN_DIR, default /tmp/autodemo_sim: nothing in the repo tree, gone with the container),
#   2) gz sim (headless; paused until someone unpauses the world), logs in the current directory,
#   3) ros_gz_bridge (simulation/ros/bridge.yaml) + the rig's ROS 2 interface (simulation/ros/sim_rig.py) +
#      robot_state_publisher (/tf + /tf_static from the rig URDF planning/robot_description/urdf/bimanual_rig.urdf,
#      root frame "world" as on the rig, fed by sim_rig's /joint_states, sim time),
#   4) CMD in the foreground (then everything stops, exit status = CMD's), or without CMD: wait for gz sim.
#
#   simulation/launch_sim.sh [--gui] [--run] [--no-ros] [--scene rig|table_clean|vials] [gen_piperx_rig.py args] [-- CMD...]
#     --gui: with the Gazebo GUI; --run: start unpaused; --no-ros: gz only (gz-side tools: rig_test, capture_frames --gt)
# Env: SIM_KEEP_GENERATED=1 also copies the generated models/ + worlds/ to /demo/output/sim_generated/<world>/ (debug).
# CMD sees WORLD (piperx_<scene>) and SIM_GEN_DIR. Logs: gen.log, gz_sim.log, bridge.log, sim_rig.log, rsp.log.
set -euo pipefail
GUI=0 RUN=0 ROS=1 SCENE=rig GEN=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --gui) GUI=1 ;;
    --run) RUN=1 ;;
    --no-ros) ROS=0 ;;
    --scene) SCENE=$2; GEN+=(--scene "$2"); shift ;;
    --) shift; break ;;
    *) GEN+=("$1") ;;
  esac
  shift
done
export SIM_GEN_DIR=${SIM_GEN_DIR:-/tmp/autodemo_sim} WORLD=piperx_$SCENE
export GZ_SIM_RESOURCE_PATH=$SIM_GEN_DIR/models
python3 /demo/simulation/rig/gen_piperx_rig.py "${GEN[@]}" > gen.log 2>&1 || { cat gen.log; exit 1; }
if [[ "${SIM_KEEP_GENERATED:-0}" == 1 ]]; then
  K=/demo/output/sim_generated/$WORLD
  rm -rf "$K" && mkdir -p "$K" && cp -r "$SIM_GEN_DIR/models" "$SIM_GEN_DIR/worlds" "$K"/
fi
rm -f MUJOCO_LOG.TXT
GZ=(gz sim -v 3); [[ $GUI == 1 ]] || GZ+=(-s --headless-rendering); [[ $RUN == 1 ]] && GZ+=(-r)
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null' EXIT
"${GZ[@]}" "$SIM_GEN_DIR/worlds/$WORLD.sdf" > gz_sim.log 2>&1 &
PIDS+=($!)
if [[ $ROS == 1 ]]; then
  sed "s/@WORLD@/$WORLD/g" /demo/simulation/ros/bridge.yaml > "$SIM_GEN_DIR/bridge.yaml"
  ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$SIM_GEN_DIR/bridge.yaml" > bridge.log 2>&1 &
  PIDS+=($!)
  python3 /demo/simulation/ros/sim_rig.py > sim_rig.log 2>&1 &
  PIDS+=($!)
  python3 -c 'import sys, yaml; yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"use_sim_time": True,
    "robot_description": open(sys.argv[1]).read()}}}, open(sys.argv[2], "w"))' \
    /demo/planning/robot_description/urdf/bimanual_rig.urdf "$SIM_GEN_DIR/rsp.yaml"
  ros2 run robot_state_publisher robot_state_publisher --ros-args --params-file "$SIM_GEN_DIR/rsp.yaml" > rsp.log 2>&1 &
  PIDS+=($!)
fi
if [[ $# -gt 0 ]]; then
  RC=0; "$@" || RC=$?
  exit $RC
fi
wait "${PIDS[0]}"
