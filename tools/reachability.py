#!/usr/bin/env python3
"""Offline reachability of TCP orientations over the lightbox (no sim needed).

Per arm (--arm; the lightbox is not mirror-symmetric since task M: walls y +0.79 / -0.975),
a grid of TCP positions over the lightbox floor (x 0.15..0.95, y across the lightbox walls, several heights) and
orientations (top-down with the fingers closing along x / along y, tilted 45 deg toward
+x, horizontal toward +x): is there a collision-free IK solution (right arm at home,
180-deg grasp symmetry allowed)? Writes reachability.json and prints a map per height.

  python3 -m tools.reachability [--out reachability.json] [--arm left|right|both]
"""
import argparse
import json
import math
import sys
import time

import numpy as np

from planning.piperx_moveit.api import PiperXMoveIt, tilted, top_down
from planning.piperx_moveit.config import ARMS, DESC, HOME


class StaticRobot:
    """Stands in for the robot (no sim): both arms at home, gripper closed."""

    def __init__(self):
        self.st = {"t": 0.0, "arms": {a: {"q": list(HOME), "grip": 0.0, "fingers": [0.0, 0.0]} for a in ARMS}}

    def state(self, timeout=10.0):
        return self.st

    def wait(self, pred=lambda st: True, timeout=10.0):
        return self.st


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
    ap.add_argument("--arm", default="left", choices=["left", "right", "both"])
    args = ap.parse_args()
    rig = PiperXMoveIt(StaticRobot(), node_name="piperx_reach", publish_joint_states=False)
    xs = np.round(np.arange(0.15, 0.951, args.step), 3)
    wy = json.loads((DESC / "rig_geometry.json").read_text())["lightbox_inner"]["y"]
    ys = np.array([y for y in np.round(np.arange(-1.05, 1.051, args.step), 3) if wy[0] + 0.02 < y < wy[1] - 0.02])
    zs = [0.05, 0.15, 0.30, 0.45]
    res = {"grid": {"x": xs.tolist(), "y": ys.tolist(), "z": zs}, "arms": {}}
    t0 = time.time()
    for arm in (ARMS if args.arm == "both" else (args.arm,)):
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
