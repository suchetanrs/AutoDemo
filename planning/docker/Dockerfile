# MoveIt 2 (ROS 2 Jazzy) image of the planning node (planning/server/node.py) for the bimanual PiperX rig.
# Separate from the sim image gz-kura-mujoco; they talk ROS 2 over CycloneDDS (the rig's interface, host networking,
# dds_configs/cyclonedds_local.xml via CYCLONEDDS_URI, set by tools/run.sh).
# Build (context = planning/): ./run.sh moveit-build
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
      ros-jazzy-rmw-cyclonedds-cpp \
      ros-jazzy-control-msgs \
      ros-jazzy-vision-msgs \
      ros-jazzy-tf2-ros-py \
      python3-numpy python3-yaml \
    && rm -rf /var/lib/apt/lists/*

# the planning node's actions / services (planning/interfaces -> package planning_interfaces)
COPY interfaces /opt/planning_ws/src/planning_interfaces
RUN . /opt/ros/jazzy/setup.sh && cd /opt/planning_ws && colcon build --install-base install \
      && rm -rf build log

ENV PYTHONUNBUFFERED=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
RUN sed -i 's|^exec "\$@"|source /opt/planning_ws/install/setup.bash --\nexec "$@"|' /ros_entrypoint.sh \
    && echo 'source /opt/planning_ws/install/setup.bash' >> /etc/bash.bashrc
