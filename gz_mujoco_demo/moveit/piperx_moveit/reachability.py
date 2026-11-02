#!/usr/bin/env python3
"""Offline reachability of TCP orientations over the lightbox (no sim needed).

Left arm (the rig is mirror-symmetric: right = y -> -y, yaw -> -yaw), a grid of TCP
positions over the lightbox floor (x 0.15..0.95, y -0.65..0.65, several heights) and
orientations (top-down with the fingers closing along x / along y, tilted 45 deg toward
+x, horizontal toward +x): is there a collision-free IK solution (right arm at home,
180-deg grasp symmetry allowed)? Writes reachability.json and prints a map per height.

  python3 -m piperx_moveit.reachability [--out reachability.json]
"""
import argparse
import json
import math
import sys
import time

import numpy as np

from .api import PiperXMoveIt, tilted, top_down
from .config import ARMS, HOME


class StaticBridge:
    """Stands in for the sim: both arms at home, gripper closed."""
    listeners = []

    def __init__(self):
        self.state = {"t": 0.0, "arms": {a: {"q": list(HOME), "grip": 0.0, "fingers": [0.0, 0.0]} for a in ARMS}}

    def wait(self, *a, **k):
        return self.state

    def send(self, msg):
        pass


ORIENTS = {
    "down_yaw0": lambda x, y, z: top_down(x, y, z, 0.0),
    "down_yaw90": lambda x, y, z: top_down(x, y, z, math.pi / 2),
    "tilt45_fwd": lambda x, y, z: tilted(x, y, z, 45),
    "horizontal_fwd": lambda x, y, z: tilted(x, y, z, 0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reachability.json")
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args()
    rig = PiperXMoveIt(node_name="piperx_reach", bridge=StaticBridge(), publish_joint_states=False, unpause=False)
    xs = np.round(np.arange(0.15, 0.951, args.step), 3)
    ys = np.round(np.arange(-0.65, 0.651, args.step), 3)
    zs = [0.05, 0.15, 0.30, 0.45]
    res = {"grid": {"x": xs.tolist(), "y": ys.tolist(), "z": zs}, "arms": {}}
    t0 = time.time()
    for arm in ("left",):
        res["arms"][arm] = {}
        for name, f in ORIENTS.items():
            ok = np.zeros((len(zs), len(xs), len(ys)), bool)
            for iz, z in enumerate(zs):
                for ix, x in enumerate(xs):
                    for iy, y in enumerate(ys):
                        ok[iz, ix, iy] = rig.ik(arm, f(x, y, z), seeds=6, timeout=0.02) is not None
            res["arms"][arm][name] = {"reachable": ok.astype(int).tolist(),
                                      "fraction_per_z": [round(float(ok[i].mean()), 3) for i in range(len(zs))]}
            print(f"{arm:5s} {name:15s} reachable fraction per z {dict(zip(zs, res['arms'][arm][name]['fraction_per_z']))}",
                  flush=True)
            for iz, z in enumerate(zs):
                print(f"   z={z:.2f}  rows x={xs[0]}..{xs[-1]} (down), cols y={ys[0]}..{ys[-1]}")
                for ix in range(len(xs)):
                    print("     " + "".join("#" if v else "." for v in ok[iz, ix]))
    res["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(f"-> {args.out} ({res['wall_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
