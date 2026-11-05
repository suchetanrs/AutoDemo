# MoveIt 2 (ROS 2 Jazzy) planner image for the bimanual PiperX rig.
# Separate from gz-kura-mujoco (which stays ROS-free); the two talk over the UDP
# bridge (simulation/bridge/, host networking). Build: ./run.sh moveit-build
FROM ros:jazzy-ros-base

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit-py \
      ros-jazzy-moveit-ros-planning-interface \
      ros-jazzy-moveit-planners-ompl \
      ros-jazzy-pilz-industrial-motion-planner \
      ros-jazzy-moveit-kinematics \
      ros-jazzy-moveit-configs-utils \
      ros-jazzy-pick-ik \
      ros-jazzy-xacro \
      python3-numpy python3-yaml \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
