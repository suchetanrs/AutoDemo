#!/usr/bin/env bash
# Build the ReplicaCAD kitchen models (fridge, kitchen_counter, table_01, cup)
# from assets/replicacad/ into assets/generated/ and load-test each one alone
# under the MuJoCo plugin. Re-runs itself in the gz-kura-mujoco container.
#   asset_pipeline/make_replicacad.sh              build + load test
#   asset_pipeline/make_replicacad.sh --snapshot   ... + one PNG per model (GPU)
#   asset_pipeline/make_replicacad.sh --no-test    build only
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f /.dockerenv ]]; then
  [[ -f gz_ws/install/setup.bash ]] || { echo "Build Gazebo first: ./build_gz.sh"; exit 1; }
  exec docker run --rm --gpus all -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    -v "$PWD/gz_ws":/opt/gz_ws -v "$PWD":/demo -w /demo \
    gz-kura-mujoco:latest bash asset_pipeline/make_replicacad.sh "$@"
fi
set +u; source /opt/gz_ws/install/setup.bash; set -u

R=assets/replicacad
OUT=assets/generated
C=asset_pipeline/configs
[[ -f $R/urdf/fridge/fridge.urdf ]] || { echo "ReplicaCAD files missing under $R"; exit 1; }
# -I: never import anything from the (untrusted) asset directories
P="python3 -I asset_pipeline/urdf_to_gz.py"

$P $R/urdf/fridge/fridge.urdf $OUT --config $C/replicacad_fridge.yaml
$P $R/urdf/kitchen_counter/kitchen_counter.urdf $OUT --config $C/replicacad_kitchen_counter.yaml
$P $R/configs/objects/frl_apartment_table_01.object_config.json $OUT --config $C/replicacad_table_01.yaml
$P $R/configs/objects/frl_apartment_cup_01.object_config.json $OUT --config $C/replicacad_cup_01.yaml

# Cup for the scene: the ReplicaCAD cup if it fits the Panda gripper, else a
# primitive cylinder cup. Width = smaller horizontal extent of its collisions.
WIDTH=$(python3 -I -c 'import json,sys; a=json.load(open(sys.argv[1]))["aabb_model_frame"]; print(min(a[1][0]-a[0][0], a[1][1]-a[0][1]))' \
  $OUT/replicacad_cup_01/manifest.json)
if python3 -I -c "import sys; sys.exit(0 if $WIDTH <= 0.07 else 1)"; then
  echo "cup: ReplicaCAD cup_01 is $WIDTH m wide (<= 0.07): using it"
  $P $R/configs/objects/frl_apartment_cup_01.object_config.json $OUT --config $C/replicacad_cup_01.yaml --name cup
else
  echo "cup: ReplicaCAD cup_01 is $WIDTH m wide (> 0.07): using the primitive cylinder cup"
  $P asset_pipeline/primitives/cup_cylinder.urdf $OUT --config $C/cup_cylinder.yaml
fi

[[ "${1:-}" == --no-test ]] && exit 0
python3 asset_pipeline/load_test.py --models-dir $OUT "$@" \
  fridge kitchen_counter table_01 cup replicacad_cup_01
