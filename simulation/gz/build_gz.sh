#!/usr/bin/env bash
# Build Gazebo Kura (+ MuJoCo plugin) into ThirdParty/gazebo/ws and ros_gz (bridge) into ThirdParty/ros_gz/ws (both
# git-ignored), mounted into the sim containers at /opt/gz_ws and /opt/ros_gz_ws. Pinned sources:
# ThirdParty/gazebo/kura.repos + patches/ (applied once, idempotent), ThirdParty/ros_gz/MANIFEST + patches/ (fetch.sh).
# Builds are incremental (colcon build/ dirs + ccache persist on the host), so editing a source file or patch only
# recompiles what changed. Compiles in gz-kura-mujoco:build; the sim runs in gz-kura-mujoco:latest (runtime stage).
#
#   simulation/gz/build_gz.sh                        build Kura (everything that changed)
#   simulation/gz/build_gz.sh --packages-select gz-physics    (any extra colcon args)
#   simulation/gz/build_gz.sh ros_gz                 fetch + build ros_gz_interfaces, ros_gz_bridge against Kura
#   simulation/gz/build_gz.sh image                  (re)build only the two images (build, runtime)
set -euo pipefail
cd "$(dirname "$0")"
TP=$(cd ../../ThirdParty && pwd)
BUILD_IMAGE=gz-kura-mujoco:build IMAGE=gz-kura-mujoco:latest

if [[ "${1:-}" == image ]] || ! docker image inspect "$BUILD_IMAGE" "$IMAGE" >/dev/null 2>&1; then
  DOCKER_BUILDKIT=1 docker build --target build -t "$BUILD_IMAGE" docker/
  DOCKER_BUILDKIT=1 docker build --target runtime -t "$IMAGE" docker/
  [[ "${1:-}" == image ]] && exit 0
fi

run() {  # ws_host ws_container [extra docker args...] -- script args
  local ws=$1 at=$2; shift 2
  mkdir -p "$ws/.ccache"
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -e CCACHE_DIR="$at/.ccache" -e CCACHE_MAXSIZE=10G -v "$ws":"$at" -w "$at" "$@"
}
COLCON='colcon build --merge-install --parallel-workers "$(nproc)" --event-handlers console_direct- console_cohesion- status-
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache'
COLCON=${COLCON//$'\n'/ }

if [[ "${1:-}" == ros_gz ]]; then
  shift
  "$TP/fetch.sh" ros_gz
  mkdir -p "$TP/ros_gz/ws"
  run "$TP/ros_gz/ws" /opt/ros_gz_ws -v "$TP/gazebo/ws/install":/opt/gz_ws/install:ro \
    -v "$TP/ros_gz/src":/opt/ros_gz_src:ro "$BUILD_IMAGE" bash -c "
set -euo pipefail
$COLCON --base-paths /opt/ros_gz_src --packages-select ros_gz_interfaces ros_gz_bridge \"\$@\"
ccache -s | grep -E 'Hits|Misses' || true" build "$@"
  exit 0
fi

mkdir -p "$TP/gazebo/ws/src"
run "$TP/gazebo/ws" /opt/gz_ws \
  -v "$TP/gazebo/kura.repos":/opt/thirdparty/kura.repos:ro -v "$TP/gazebo/patches":/opt/thirdparty/patches:ro \
  "$BUILD_IMAGE" bash -c "
set -euo pipefail
# Sources: import once at the pinned commits (edit them freely afterwards).
if [[ ! -d src/gz-physics ]]; then
  vcs import src < /opt/thirdparty/kura.repos
  vcs log -l1 src > kura_versions.txt
fi
# Local patches: apply each once (skipped if already applied).
for p in /opt/thirdparty/patches/*.patch; do
  repo=\$(basename \"\$p\" | sed -E 's/^(gz-[a-z]+|sdformat)-.*/\1/')
  if git -C \"src/\$repo\" apply --reverse --check \"\$p\" 2>/dev/null; then
    echo \"patch already applied: \$(basename \"\$p\")\"
  else
    git -C \"src/\$repo\" apply \"\$p\" && echo \"applied patch: \$(basename \"\$p\")\"
  fi
done
$COLCON \"\$@\"
ccache -s | grep -E 'Hits|Misses' || true" build "$@"
