#!/bin/bash
# ROS 2 Jazzy + the mounted workspaces (Kura /opt/gz_ws, ros_gz /opt/ros_gz_ws), when present, then the command.
source /opt/ros/jazzy/setup.bash
for ws in /opt/gz_ws/install /opt/ros_gz_ws/install; do
  [[ -f $ws/setup.bash ]] && source "$ws/setup.bash"
done
exec "$@"
