#!/usr/bin/env python3
"""Task D / V2 scorer (scorer ONLY: reads sim ground truth). Runs in the gz image next to the vials world.

Waits for "LOOP_END" on the status topic (the planner / vial task), lets the tubes settle and checks every tube of the
layout: lying flat (axis tilt from horizontal < 20 deg), on a dish (tube centre within the dish's inner floor, axis
height at most 3 cm over the dish floor), one tube per dish, nothing dropped (no tube elsewhere), settled, both arms
home. Dynamic poses: the world's
dynamic_pose/info; rack / tray / dishes are static: $SIM_GEN_DIR/worlds/<world>_gt.json (written by gen_piperx_rig.py).

  vials_score.py --out DIR [--world piperx_vials] [--timeout 2400]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from gz.msgs.pose_v_pb2 import Pose_V

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from planning import piperx_kin as pk  # noqa: E402
from tools.table_clean_score import GT, check, q2R  # noqa: E402
from assets import ASSETS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = str(ASSETS)
SETTLE_MAX_S = 10.0
TILT_MAX = 20.0             # axis tilt from HORIZONTAL (V2: the tube lies on the dish)


class VialGT(GT):
    def on_poses(self, m: Pose_V):
        out = {}
        for p in m.pose:
            if p.name.startswith("vial_"):
                T = np.eye(4)
                T[:3, :3] = q2R(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
                T[:3, 3] = (p.position.x, p.position.y, p.position.z)
                out[p.name] = T
        with self.lock:
            self.poses.update(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default="piperx_vials")
    ap.add_argument("--status", default="/table_clean/status")
    ap.add_argument("--timeout", type=float, default=2400)
    a = ap.parse_args()
    result = os.path.join(a.out, "result.json")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(result):
        os.remove(result)
    static = json.load(open(os.path.join(os.environ.get("SIM_GEN_DIR", "/tmp/autodemo_sim"), "worlds", f"{a.world}_gt.json")))
    names = sorted(n for n in static["poses"] if n.startswith("vial_"))
    dishes = {n: p for n, p in static["poses"].items() if n.startswith("dish_")}
    dm = json.load(open(os.path.join(MODELS, "dish", "model.json")))
    gt = VialGT(a.world, a.status)
    end = time.time() + 300
    while (gt.t() < 1.0 or any(n not in gt.poses for n in names)) and time.time() < end:
        time.sleep(0.05)
    if gt.t() < 1.0:
        gt.say("DONE FAILED: the world never ran")
        time.sleep(1.0)
        return 2
    T0 = {n: gt.pose(n) for n in names}
    gt.say("initial (GT, scorer only): " + ", ".join(f"{n} {np.round(T[:3, 3], 3).tolist()}" for n, T in T0.items()))
    end = time.time() + a.timeout
    vm = json.load(open(os.path.join(MODELS, "vial", "model.json")))
    track, t_last = [], -1.0
    while gt.loop_end is None and time.time() < end:
        time.sleep(0.05)
        if gt.t() - t_last >= 0.5:
            t_last = gt.t()
            track.append([round(t_last, 2)] + [round(float(v), 4) for n in names for v in list(gt.pose(n)[:3, 3])
                                               + [math.degrees(math.asin(max(-1.0, min(1.0, gt.pose(n)[2, 2]))))]])
    checks = [check("episode finished (LOOP_END)", gt.loop_end is not None, (gt.loop_end or "timeout")[:300], "LOOP_END")]
    hist, t_settle0 = [], gt.t()
    while True:
        hist.append({n: gt.pose(n) for n in names})
        hist = hist[-4:]
        if len(hist) == 4:
            moved = max(float(np.linalg.norm(h[n][:3, 3] - hist[-1][n][:3, 3])) for h in hist for n in names)
            if moved < 0.002 or gt.t() - t_settle0 > SETTLE_MAX_S:
                break
        gt.wait_sim(0.5)
    T_end = hist[-1]
    final, used = {}, {}
    half = np.array(dm["inner_floor"]) / 2
    for n in names:
        T = T_end[n]
        tilt = abs(math.degrees(math.asin(max(-1.0, min(1.0, T[2, 2])))))      # from horizontal
        ctr = (T @ np.array([0, 0, vm["length"] / 2, 1.0]))[:3]
        inside = None
        for d, (x, y, z, yaw) in dishes.items():
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            dx, dy = ctr[0] - x, ctr[1] - y
            u, v = c * dx + s * dy, -s * dx + c * dy
            if abs(u) <= half[0] and abs(v) <= half[1] and z <= ctr[2] <= z + dm["floor"] + 0.03:
                inside = d
        used.setdefault(inside, []).append(n)
        moved = max(float(np.linalg.norm(h[n][:3, 3] - T[:3, 3])) for h in hist)
        final[n] = dict(pos=T[:3, 3].round(4).tolist(), centre=ctr.round(4).tolist(), tilt_deg=round(tilt, 2), dish=inside,
                        settle_motion=round(moved, 5))
        checks.append(check(f"{n}: lying flat (axis tilt from horizontal < {TILT_MAX:.0f} deg)", tilt < TILT_MAX,
                            round(tilt, 2), TILT_MAX))
        checks.append(check(f"{n}: on a dish (tube centre in the inner floor, near the floor)", inside is not None,
                            f"{inside or 'none'} at {ctr.round(4).tolist()}", "a dish"))
        checks.append(check(f"{n}: settled", moved < 0.002, round(moved, 5), "< 0.002 m"))
    multi = {d: v for d, v in used.items() if d is not None and len(v) > 1}
    checks.append(check("one tube per dish", not multi, multi, {}))
    checks.append(check("nothing dropped (every tube in a dish)", None not in used, used.get(None, []), []))
    with gt.lock:
        q = {a_: np.array(gt.state["arms"][a_]["q"]) for a_ in ("left", "right")}
    home_err = max(float(np.max(np.abs(q[a_] - np.array(pk.HOME)))) for a_ in q)
    checks.append(check("both arms back home", home_err < 0.05, round(home_err, 4), 0.05))
    ok = all(c["pass"] for c in checks)
    with open(result, "w") as f:
        json.dump(dict(checks=checks, final=final, sim_time_s=round(gt.t(), 1), layout=static["layout"],
                       initial={n: T[:3, 3].round(4).tolist() for n, T in T0.items()},
                       gt_track=dict(columns=["t"] + [f"{n}_{c}" for n in names for c in ("x", "y", "z", "elev_deg")], rows=track)), f, indent=1)
    done = f"DONE {'SUCCESS' if ok else 'FAILED'}: " + "; ".join(f"{n} in {v['dish']} tilt {v['tilt_deg']}" for n, v in final.items())
    for _ in range(3):
        gt.say(done)
        time.sleep(0.5)
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
