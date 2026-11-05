#!/usr/bin/env bash
# Headless run inside the container (no GUI); prints the controller log.
source /opt/gz_ws/install/setup.bash
export GZ_SIM_SYSTEM_PLUGIN_PATH=/demo/simulation/panda
python3 simulation/panda/gen_panda_sdf.py /opt/franka_description simulation/models/panda > /dev/null
gz sim -s --headless-rendering -v 3 simulation/panda/can_on_plate.sdf > output/gz_headless.log 2>&1 &
P=$!
python3 simulation/panda/pick_place.py --video /demo/output/headless.mp4
R=$?
kill $P; wait $P 2>/dev/null
exit $R
