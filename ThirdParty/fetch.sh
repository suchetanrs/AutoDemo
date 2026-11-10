#!/usr/bin/env bash
# Clone pinned third-party sources into ThirdParty/<module>/src (git-ignored) and apply ThirdParty/<module>/patches/*.patch.
#   ThirdParty/fetch.sh all              every module whose MANIFEST has "fetch: ThirdParty/fetch.sh"
#   ThirdParty/fetch.sh foundationpose nvdiffrast pytorch3d graspgenx ros_gz
# MANIFEST keys used: "upstream: <git url>", "pin: <sha>", optional "extra: <subdir of src> <git url> <sha> [nolfs]"
# (cloned into src/<subdir>; nolfs = GIT_LFS_SKIP_SMUDGE). Idempotent: an existing clone is checked out at the pin (fails if
# local edits conflict), a patch already applied is skipped.
# Gazebo is not fetched here: simulation/gz/build_gz.sh imports ThirdParty/gazebo/kura.repos into ThirdParty/gazebo/ws.
set -euo pipefail
TP=$(cd "$(dirname "$0")" && pwd)

clone_at() {  # dir url sha [nolfs]
  local dir=$1 url=$2 sha=$3
  [[ "${4:-}" == nolfs ]] && export GIT_LFS_SKIP_SMUDGE=1 || unset GIT_LFS_SKIP_SMUDGE
  if [[ ! -d "$dir/.git" ]]; then
    git clone -q --no-checkout "$url" "$dir"
  fi
  git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null || git -C "$dir" fetch -q origin
  git -C "$dir" checkout -q "$sha"    # also fills a fresh --no-checkout clone; keeps applied patches if already at the pin
  echo "  $(basename "$dir") @ $(git -C "$dir" rev-parse --short=12 HEAD)"
}

fetch() {
  local m=$1 f=$TP/$1/MANIFEST
  [[ -f $f ]] || { echo "no $f" >&2; exit 1; }
  local url sha
  url=$(awk '$1=="upstream:"{print $2; exit}' "$f"); sha=$(awk '$1=="pin:"{print $2; exit}' "$f")
  echo "$m: $url"
  clone_at "$TP/$m/src" "$url" "$sha"
  awk '$1=="extra:"{print $2, $3, $4, $5}' "$f" | while read -r sub eurl esha opt; do
    clone_at "$TP/$m/src/$sub" "$eurl" "$esha" "$opt"
  done
  for p in "$TP/$m"/patches/*.patch; do
    [[ -f $p ]] || continue
    if git -C "$TP/$m/src" apply --reverse --check "$p" 2>/dev/null; then
      echo "  patch already applied: $(basename "$p")"
    else
      git -C "$TP/$m/src" apply "$p" && echo "  applied patch: $(basename "$p")"
    fi
  done
}

[[ $# -gt 0 ]] || { sed -n '2,3p' "$0"; exit 1; }
if [[ "$1" == all ]]; then
  set -- $(grep -l '^fetch: *ThirdParty/fetch.sh' "$TP"/*/MANIFEST | xargs -n1 dirname | xargs -n1 basename)
fi
for m in "$@"; do fetch "$m"; done
