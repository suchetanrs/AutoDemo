# syntax=docker/dockerfile:1
# ONE sim image: Gazebo "Kura" (gz-sim 11 / gz-physics 10, unreleased main branches, + the MuJoCo physics plugin)
# + ROS 2 Jazzy + ros_gz (bridge), both built from source (../build_gz.sh). Ubuntu 24.04 (noble) = ros:jazzy.
#
# The image holds dependencies only. The workspaces live on the host (git-ignored) and are mounted:
#   ThirdParty/gazebo/ws -> /opt/gz_ws      (Kura, pinned in ThirdParty/gazebo/kura.repos + patches/)
#   ThirdParty/ros_gz/ws -> /opt/ros_gz_ws  (ros_gz_interfaces + ros_gz_bridge, ThirdParty/ros_gz/MANIFEST + patches/)
# so rebuilds are incremental (colcon build/ dirs + ccache on the host).
#   target build   (gz-kura-mujoco:build)   compilers + -dev packages: only ../build_gz.sh uses it
#   target runtime (gz-kura-mujoco:latest)  runtime libraries + the world generator's Python libs: every sim container
FROM ros:jazzy-ros-base AS base
ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC LANG=C.UTF-8
# OSRF apt repo: OGRE-Next 2.3, DART, Zenoh (not in Ubuntu)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
    && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable noble main" \
         > /etc/apt/sources.list.d/gazebo-stable.list \
    && rm -rf /var/lib/apt/lists/*
ENV GZ_WS=/opt/gz_ws/install
ENV PATH=${GZ_WS}/bin:${PATH} \
    LD_LIBRARY_PATH=${GZ_WS}/lib \
    PYTHONPATH=${GZ_WS}/lib/python \
    CMAKE_PREFIX_PATH=${GZ_WS} \
    GZ_CONFIG_PATH=${GZ_WS}/share/gz \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# --- build: union of packages[-noble].apt across the Kura repos + ros_gz_bridge's ROS deps + ccache -------------------
FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      binutils-dev build-essential ccache cmake cppzmq-dev freeglut3-dev libassimp-dev \
      libavcodec-dev libavdevice-dev libavformat-dev libavutil-dev libbenchmark-dev \
      libcli11-dev libcurl4-openssl-dev libdart6.16-collision-bullet-dev \
      libdart6.16-collision-ode-dev libdart6.16-dev libdart6.16-external-ikfast-dev \
      libdart6.16-external-odelcpsolver-dev libdart6.16-utils-urdf-dev libdwarf-dev \
      libdw-dev libeigen3-dev libfreeimage-dev libgdal-dev libgflags-dev libgl1-mesa-dev \
      libglew-dev libglu1-mesa-dev libjsoncpp-dev libogre-1.9-dev libogre-next-2.3-dev \
      libprotobuf-dev libprotoc-dev libpython3-dev libqt6svg6 libspdlog-dev \
      libsqlite3-dev libswscale-dev libtinyxml2-dev liburdfdom-dev libvulkan-dev \
      libwebsockets-dev libxi-dev libxml2-utils libxmu-dev libyaml-dev libzenohc-dev \
      libzenohcpp-dev libzip-dev libzmq3-dev pkg-config protobuf-compiler \
      python3-dev python3-numpy python3-protobuf python3-psutil python3-pybind11 \
      python3-pytest python3-yaml qml6-module-qt5compat-graphicaleffects qml6-module-qtcharts \
      qml6-module-qtcore qml6-module-qt-labs-folderlistmodel qml6-module-qt-labs-platform \
      qml6-module-qt-labs-settings qml6-module-qtpositioning qml6-module-qtqml \
      qml6-module-qtqml-models qml6-module-qtqml-workerscript qml6-module-qtquick \
      qml6-module-qtquick-controls qml6-module-qtquick-dialogs qml6-module-qtquick-layouts \
      qml6-module-qtquick-templates qml6-module-qtquick-window qt6-5compat-dev \
      qt6-base-dev qt6-base-private-dev qt6-declarative-dev qt6-declarative-private-dev \
      ruby ruby-dev swig uuid-dev \
      ros-jazzy-actuator-msgs ros-jazzy-gps-msgs ros-jazzy-marine-acoustic-msgs ros-jazzy-vision-msgs \
      ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-control-msgs \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 entrypoint.sh /sim_entrypoint.sh
ENTRYPOINT ["/sim_entrypoint.sh"]
WORKDIR /demo
CMD ["bash"]

# --- runtime: what Kura's libraries/plugins load (gz-sim server + GUI (Qt6/QML), ogre2 rendering, MuJoCo physics, video
# recorder; not the unused DART / bullet physics or OGRE 1.9 render plugins), gz CLI (ruby), the ros_gz bridge, the rig
# node (rclpy, control_msgs, PIL for JPEG) and the world generator (numpy, scipy, trimesh, coacd) -----------------------
FROM base AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      libassimp5 libavcodec60 libavdevice60 libavformat60 libavutil58 libswscale7 \
      libcurl4t64 libdw1t64 libfreeimage3 libgdal34t64 libgflags2.2 libglew2.2 libjsoncpp25 \
      libogre-next-2.3.0 libprotobuf32t64 libprotoc32t64 libspdlog1.12 libsqlite3-0 libtinyxml2-10 \
      liburdfdom-model4.0 liburdfdom-world4.0 libwebsockets19t64 libyaml-0-2 libzenohc libzip4t64 libzmq5 \
      libegl1 libgl1 libglvnd0 libglx0 libvulkan1 libxi6 libxmu6 \
      libqt6core6t64 libqt6gui6t64 libqt6qml6 libqt6quick6 libqt6widgets6 libqt6svg6 qt6-qpa-plugins \
      qml6-module-qt5compat-graphicaleffects qml6-module-qtcharts qml6-module-qtcore qml6-module-qt-labs-folderlistmodel \
      qml6-module-qt-labs-platform qml6-module-qt-labs-settings qml6-module-qtpositioning qml6-module-qtqml \
      qml6-module-qtqml-models qml6-module-qtqml-workerscript qml6-module-qtquick qml6-module-qtquick-controls \
      qml6-module-qtquick-dialogs qml6-module-qtquick-layouts qml6-module-qtquick-templates qml6-module-qtquick-window \
      python3-numpy python3-protobuf python3-psutil python3-yaml python3-scipy python3-pip python3-pil ffmpeg ruby \
      ros-jazzy-actuator-msgs ros-jazzy-gps-msgs ros-jazzy-marine-acoustic-msgs ros-jazzy-vision-msgs \
      ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-control-msgs \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages coacd==1.0.14 trimesh==4.11.5 \
    && python3 -c "import coacd, trimesh, numpy; print('numpy', numpy.__version__)"
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all
COPY --chmod=755 entrypoint.sh /sim_entrypoint.sh
ENTRYPOINT ["/sim_entrypoint.sh"]
WORKDIR /demo
CMD ["bash"]
