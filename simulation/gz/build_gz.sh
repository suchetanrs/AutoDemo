#!/usr/bin/env bash
# Build Gazebo Kura (+ MuJoCo plugin) into ThirdParty/gazebo/ws (git-ignored), which is
# mounted into the container at /opt/gz_ws. Pinned sources: ThirdParty/gazebo/kura.repos,
# our patches: ThirdParty/gazebo/patches/ (applied once, idempotent). Builds are incremental
# (colcon build/ dirs + ccache persist on the host), so editing a source file or patch only
# recompiles what changed.
#
#   simulation/gz/build_gz.sh                        build everything that changed
#   simulation/gz/build_gz.sh --packages-select gz-physics    (any extra colcon args)
#   simulation/gz/build_gz.sh image                  (re)build only the dependency image
set -euo pipefail
cd "$(dirname "$0")"
TP=$(cd ../../ThirdParty/gazebo && pwd)    # kura.repos, patches/, ws/
IMAGE=gz-kura-mujoco:latest

if [[ "${1:-}" == image ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" docker/
  [[ "${1:-}" == image ]] && exit 0
fi

mkdir -p "$TP/ws/src" "$TP/ws/.ccache"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e CCACHE_DIR=/opt/gz_ws/.ccache -e CCACHE_MAXSIZE=10G \
  -v "$TP/ws":/opt/gz_ws \
  -v "$TP/kura.repos":/opt/thirdparty/kura.repos:ro -v "$TP/patches":/opt/thirdparty/patches:ro \
  -w /opt/gz_ws "$IMAGE" bash -c '
set -euo pipefail
# Sources: import once at the pinned commits (edit them freely afterwards).
if [[ ! -d src/gz-physics ]]; then
  vcs import src < /opt/thirdparty/kura.repos
  vcs log -l1 src > kura_versions.txt
fi
# Local patches: apply each once (skipped if already applied).
for p in /opt/thirdparty/patches/*.patch; do
  repo=$(basename "$p" | sed -E "s/^(gz-[a-z]+|sdformat)-.*/\1/")
  if git -C "src/$repo" apply --reverse --check "$p" 2>/dev/null; then
    echo "patch already applied: $(basename "$p")"
  else
    git -C "src/$repo" apply "$p" && echo "applied patch: $(basename "$p")"
  fi
done
colcon build --merge-install --parallel-workers "$(nproc)" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  --event-handlers console_direct- console_cohesion- status- \
  "$@"
ccache -s | grep -E "Hits|Misses" || true
' build "$@"
