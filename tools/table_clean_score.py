#!/usr/bin/env python3
"""Task 7 scorer (scorer ONLY: the one task 7 process that reads sim ground truth).

Runs in the gz image next to the sim. Records the initial object poses once the world runs,
waits for the loop's "LOOP_END {...}" line on the status topic (execution/table_clean_loop.py),
lets everything settle and checks, like task 4: each object inside the bin footprint (all hull points), centre of
mass below the rim, settled; nothing fell off the
lightbox floor; bin not pushed / tipped; arm home. Writes --result (checks, merged by
system_tests/sim_test.py) and says "DONE SUCCESS|FAILED" on the status topic.

  table_clean_score.py --out DIR [--world piperx_table_clean] [--timeout 2400]
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.transport import Node

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from planning import piperx_kin as pk  # noqa: E402
from assets import ASSETS  # noqa: E402
from planning.poses import matrix_from_quat  # noqa: E402

LIGHTBOX = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}   # inner faces (generated)


def q2R(w, x, y, z):
    return matrix_from_quat((w, x, y, z))


class ObjModel:
    """An asset's model.json (meta) and its collision-mesh vertices thinned to ~400 (hull points)."""
    def __init__(self, name):
        d = ASSETS / name
        self.meta = json.loads((d / "model.json").read_text())
        pts = np.array([[float(v) for v in ln.split()[1:4]] for c in self.meta["collision"] for ln in open(d / c)
                        if ln.startswith("v ")])
        self.pts = pts[:: max(1, len(pts) // 400)]

    def world_pts(self, T):
        return self.pts @ T[:3, :3].T + T[:3, 3]

KNOWN = ("plate", "bowl", "cup", "bin")      # the objects present in the world are scored (task S layouts)
SETTLE_MAX_S = 20.0


class GT:
    def __init__(self, world, status):
        self.node = Node()
        self.lock = threading.Lock()
        self.state, self.poses, self.loop_end = None, {}, None
        self.node.subscribe(StringMsg, "/piperx/state", self.on_state)
        self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self.on_poses)
        self.node.subscribe(StringMsg, status, self.on_status)
        self.pub = self.node.advertise(status, StringMsg)

    def on_state(self, m):
        with self.lock:
            self.state = json.loads(m.data)

    def on_poses(self, m):
        out = {}
        for p in m.pose:
            if p.name in KNOWN:
                T = np.eye(4)
                T[:3, :3] = q2R(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
                T[:3, 3] = (p.position.x, p.position.y, p.position.z)
                out[p.name] = T
        with self.lock:
            self.poses.update(out)

    def on_status(self, m):
        if m.data.startswith("[loop] LOOP_END"):
            with self.lock:
                self.loop_end = m.data

    def t(self):
        with self.lock:
            return self.state["t"] if self.state else -1.0

    def pose(self, n):
        with self.lock:
            return self.poses[n].copy()

    def wait_sim(self, dt):
        t_end, end = self.t() + dt, time.time() + 600
        while self.t() < t_end and time.time() < end:
            time.sleep(0.02)

    def say(self, text):
        print(f"[score] {text}", flush=True)
        m = StringMsg()
        m.data = text
        self.pub.publish(m)


def check(name, ok, value, limit):
    return {"name": name, "pass": bool(ok), "value": value, "limit": limit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default="piperx_table_clean")
    ap.add_argument("--status", default="/table_clean/status")
    ap.add_argument("--timeout", type=float, default=2400, help="wall seconds to wait for LOOP_END")
    a = ap.parse_args()
    result = os.path.join(a.out, "result.json")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(result):
        os.remove(result)
    gt = GT(a.world, a.status)
    end = time.time() + 300
    while (gt.t() < 1.0 or "bin" not in gt.poses or len(gt.poses) < 2) and time.time() < end:
        time.sleep(0.05)               # sim_test.py unpauses the world
    if gt.t() < 1.0:
        gt.say("DONE FAILED: the world never ran")
        time.sleep(1.0)
        return 2
    NAMES = [n for n in KNOWN if n in gt.poses]
    T0 = {n: gt.pose(n) for n in NAMES}
    gt.say("initial (GT, scorer only): " + ", ".join(f"{n} {np.round(T[:3, 3], 3).tolist()}" for n, T in T0.items()))
    end = time.time() + a.timeout
    track, t_last = [], -1.0          # diagnostics only (scorer side): object positions at 2 Hz sim
    while gt.loop_end is None and time.time() < end:
        time.sleep(0.05)
        if gt.t() - t_last >= 0.5:
            t_last = gt.t()
            track.append([round(t_last, 2)] + [round(float(v), 4) for n in NAMES for v in gt.pose(n)[:3, 3]])
    checks = [check("loop finished (LOOP_END)", gt.loop_end is not None, (gt.loop_end or "timeout")[:300], "LOOP_END")]
    loop = {}
    if gt.loop_end:
        try:
            loop = json.loads(gt.loop_end.split("LOOP_END", 1)[1])
        except ValueError:
            pass
    # settle: object motion over a sliding 1.5 s window (4 samples, 0.5 s apart), waiting up to SETTLE_MAX_S
    # sim seconds for it to drop below 3 mm (a plate dropped onto the bowl creeps off its rim for a few s)
    hist, t_settle0 = [], gt.t()
    while True:
        hist.append({n: gt.pose(n) for n in NAMES})
        hist = hist[-4:]
        if len(hist) == 4:
            moved_max = max(float(np.linalg.norm(h[n][:3, 3] - hist[-1][n][:3, 3])) for h in hist for n in NAMES)
            if moved_max < 0.003 or gt.t() - t_settle0 > SETTLE_MAX_S:
                break
        gt.wait_sim(0.5)
    settle_wait = round(gt.t() - t_settle0, 1)
    T_end = hist[-1]
    models = {n: ObjModel(n) for n in NAMES}
    bm = models["bin"].meta
    T_bin = T_end["bin"]
    rim_z = T_bin[2, 3] + bm["rim_height"]
    final = {}
    for name in [n for n in NAMES if n != "bin"]:
        T = T_end[name]
        P = models[name].world_pts(T)
        Pl = (P - T_bin[:3, 3]) @ T_bin[:3, :3]
        inside = bool((np.abs(Pl[:, 0]) <= bm["size"][0] / 2).all() and (np.abs(Pl[:, 1]) <= bm["size"][1] / 2).all())
        com = T @ np.array(list(models[name].meta["com"]) + [1.0])
        moved = max(float(np.linalg.norm(h[name][:3, 3] - T[:3, 3])) for h in hist)
        final[name] = dict(pos=T[:3, 3].round(4).tolist(), com_z=round(float(com[2]), 4),
                           top_z=round(float(P[:, 2].max()), 4), settle_motion=round(moved, 5))
        checks.append(check(f"{name}: inside the bin footprint (all hull points)", inside,
                            f"x {Pl[:, 0].min():+.3f}..{Pl[:, 0].max():+.3f}, y {Pl[:, 1].min():+.3f}..{Pl[:, 1].max():+.3f} (bin frame)",
                            f"|x| <= {bm['size'][0] / 2:.3f}, |y| <= {bm['size'][1] / 2:.3f}"))
        checks.append(check(f"{name}: below the rim (centre of mass)", com[2] < rim_z, round(float(com[2]), 3), f"< {rim_z:.3f}"))
        checks.append(check(f"{name}: settled (motion over the last 1.5 s, waited {settle_wait} s sim)", moved < 0.003,
                            round(moved, 5), f"< 0.003 m within {SETTLE_MAX_S:.0f} s"))
    off = [n for n, T in T_end.items()
           if not (LIGHTBOX["x"][0] <= T[0, 3] <= LIGHTBOX["x"][1] and LIGHTBOX["y"][0] <= T[1, 3] <= LIGHTBOX["y"][1])
           or T[2, 3] < -0.01]
    checks.append(check("nothing fell off the table (all objects on the lightbox floor area)", not off, off, []))
    bin_shift = float(np.linalg.norm(T_end["bin"][:2, 3] - T0["bin"][:2, 3]))
    bin_tilt = math.degrees(math.acos(min(1.0, T_end["bin"][2, 2])))
    checks.append(check("bin not pushed (< 2 cm) or tipped (< 5 deg)", bin_shift < 0.02 and bin_tilt < 5,
                        f"{bin_shift * 100:.2f} cm, {bin_tilt:.2f} deg", "2 cm, 5 deg"))
    with gt.lock:
        q = np.array(gt.state["arms"]["right"]["q"])
    home_err = float(np.max(np.abs(q - np.array(pk.HOME))))
    checks.append(check("arm back home", home_err < 0.05, round(home_err, 4), 0.05))
    ok = all(c["pass"] for c in checks)
    with open(result, "w") as f:
        json.dump(dict(checks=checks, final=final, loop=loop, sim_time_s=round(gt.t(), 1),
                       gt_track=dict(columns=["t"] + [f"{n}_{c}" for n in NAMES for c in "xyz"], rows=track),
                       settle_wait_s=settle_wait,
                       initial={n: T[:3, 3].round(4).tolist() for n, T in T0.items()}), f, indent=1)
    done = f"DONE {'SUCCESS' if ok else 'FAILED'}: " + "; ".join(
        f"{n} at {v['pos']} top {v['top_z']}" for n, v in final.items()) + f" (rim {rim_z:.3f})"
    for _ in range(3):              # gz-transport publishes asynchronously: give it time before exiting
        gt.say(done)
        time.sleep(0.5)
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
