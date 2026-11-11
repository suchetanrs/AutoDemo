#!/usr/bin/env python3
"""PASS/FAIL test of task 3 through the planning node's ROS 2 API (./run.sh moveit-test): MoveIt plans in the planning
node, the gz sim executes over the rig's interface. This test is a pure client (planning/client.py, no MoveIt).

Needs the rig sim (running) and the planning node up (run.sh starts both).
  1) per arm, 10 scene poses (top-down pre-grasps over the table, the real rig's tilted bowl pre-grasp, two poses over
     the tub for the right arm, a tilted pose, home): planned + executed; final joint error < 0.05 rad; final TCP within
     1 cm / 3 deg of the goal (or its 180-deg twin); every recorded executed state collision-free (the node's unpadded
     check, arm-arm included);
  2) one synchronized two-arm move (one both_arms trajectory) + both home; grippers open 80 mm / close, both arms;
  3) rejections (plan only, nothing sent): a goal inside the table, a left goal on the right arm's TCP, both arms to
     the same point (each alone feasible); avoidance: a box obstacle between two poses, the plan around it executes
     collision-free;
  4) Pilz LIN straight down / up 5 cm; scene API: box attached to the left hand follows it, detach leaves it there;
     choose_grasp skips an unreachable candidate; config: the real profile caps joints at 0.30 rad/s.
Writes OUT/summary.json, OUT/summary.txt; exit code 0 = all checks pass.

  python3 -m tools.tests.moveit_test --out /demo/output/moveit_test
"""
import argparse
import json
import math
import os
import time

import numpy as np

from planning.client import PlannerClient
from planning.poses import matrix, pose_error, tilted, top_down
from planning.server.config import planning_limits, urdf_limits

JOINT_TOL, POS_TOL, ROT_TOL = 0.05, 0.01, 3.0
# Scene (world frame, metres). Top-down TCP poses are reachable only in a band x 0.15..0.45 at z 0.05 (x <= 0.35 at
# z 0.15), never at z >= 0.30; the 0.10 rad joint-limit margin lowers the band to z <= ~0.15-0.17 (planning/README.md
# "Reachability"). Tub opening (0.581, -0.7415), rim z 0.323: poses over it only ~30-45 deg below horizontal.
LEFT_POSES = [
    ("pregrasp centre", top_down(0.30, 0.10, 0.12, 0.0)),
    ("pregrasp front", top_down(0.25, 0.20, 0.12, math.pi / 2)),
    ("pregrasp low", top_down(0.35, 0.05, 0.08, math.pi / 4)),
    ("pregrasp far, low", top_down(0.40, 0.30, 0.06, 0.0)),
    ("pregrasp left side", top_down(0.20, 0.45, 0.12, math.pi / 2)),
    ("high over table", top_down(0.25, 0.30, 0.15, 0.0)),
    ("pregrasp far left", top_down(0.45, 0.40, 0.10, -math.pi / 4)),
    ("tilted 45 deg forward", tilted(0.35, 0.50, 0.35, 45)),
    ("pregrasp centre line", top_down(0.25, 0.00, 0.12, 0.0)),
    ("home", "home"),
]
# Right arm: calibrated J4 zero offset -5.3 deg (robot_description, 2026-11-12) puts top-down poses (J4 ~81 deg) inside the
# 0.10 rad margin of the J4 limit at y > ~-0.10 / z > ~0.12: the right poses below stay outside that band.
RIGHT_POSES = [
    ("pregrasp right centre", top_down(0.35, -0.15, 0.09, 0.0)),
    ("pregrasp front", top_down(0.25, -0.20, 0.12, math.pi / 2)),
    ("tilted wall pinch (real rig)", tilted(0.477, -0.341, 0.171, 72)),
    ("above tub, tilted", tilted(0.50, -0.65, 0.40, 30, -45)),
    ("above tub, steeper", tilted(0.45, -0.60, 0.40, 40, -30)),
    ("pregrasp far, low", top_down(0.40, -0.30, 0.06, 0.0)),
    ("pregrasp right side", top_down(0.20, -0.45, 0.12, math.pi / 2)),
    ("high over table", top_down(0.25, -0.30, 0.15, 0.0)),
    ("pregrasp centre line", top_down(0.25, 0.00, 0.09, 0.0)),
    ("home", "home"),
]
BOTH = (top_down(0.30, 0.15, 0.15, 0.0), top_down(0.25, -0.20, 0.15, 0.0))


def check(name, ok, value, limit):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value} (limit {limit})", flush=True)
    return {"name": name, "pass": bool(ok), "value": value, "limit": limit}


def move_checks(label, res, goals):
    """goals: {arm: pose | 'home'}; res: a PlannerClient.move* result."""
    c = [check(f"{label}: planned + executed", res["ok"] and res.get("executed"), res["message"], "ok")]
    if not (res["ok"] and res.get("executed")):
        return c
    c.append(check(f"{label}: final joint error", res["final_joint_error"] < JOINT_TOL,
                   f"{res['final_joint_error']:.4f} rad", f"{JOINT_TOL} rad"))
    for arm, g in goals.items():
        if isinstance(g, str):
            continue
        dp, dr = pose_error(res["final_poses"][arm], g, symmetric=True)
        res.setdefault("tcp_err", {})[arm] = [dp, dr]
        c.append(check(f"{label}: {arm} TCP at goal", dp < POS_TOL and dr < ROT_TOL,
                       f"{dp * 1000:.1f} mm / {dr:.2f} deg", f"{POS_TOL * 1000:.0f} mm / {ROT_TOL} deg"))
    c.append(check(f"{label}: executed path collision-free ({res['executed_states']} states checked)",
                   res["executed_states"] > 0 and res["executed_collisions"] == 0,
                   f"{res['executed_collisions']} colliding", 0))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t_wall = time.time()
    pc = PlannerClient(wait=180)
    checks, metrics = [], {"moves": []}
    checks.append(check("planning node: actions + services up", True, "/planning/*", "up"))

    def run(label, fn, goals):
        res = fn()
        checks.extend(move_checks(label, res, goals))
        metrics["moves"].append(dict(label=label, **{k: v for k, v in res.items()}))
        print(f"   {label}: plan {res.get('plan_time', 0):.2f} s, traj {res.get('duration', 0):.2f} s, "
              f"err {res.get('final_joint_error', float('nan')):.4f} rad", flush=True)
        return res

    # 1) 10 poses per arm (start: both at home)
    for arm, poses in (("left", LEFT_POSES), ("right", RIGHT_POSES)):
        for k, (name, goal) in enumerate(poses):
            if isinstance(goal, str):
                run(f"{arm} #{k + 1} {name}", lambda: pc.move_joints(arm, goal), {arm: goal})
            else:
                run(f"{arm} #{k + 1} {name}", lambda: pc.move_ee(arm, goal, allow_flip=True), {arm: goal})

    # 2) both arms at once (one both_arms trajectory), grippers, both home
    run("both arms synchronized", lambda: pc.move_both(*BOTH, allow_flip=True), {"left": BOTH[0], "right": BOTH[1]})
    for arm in ("left", "right"):
        w_open, w_closed = pc.open(arm, 0.08), pc.close(arm)
        metrics.setdefault("gripper", {})[arm] = [w_open, w_closed]
        checks.append(check(f"{arm} gripper open 80 mm / close", w_open is not None and w_closed is not None
                            and abs(w_open - 0.08) < 0.005 and w_closed < 0.005,
                            f"{(w_open or 0) * 1000:.1f} / {(w_closed or 0) * 1000:.1f} mm", "5 mm"))
    res = run("both arms home", lambda: pc.home(), {"left": "home", "right": "home"})

    # 3) rejections (plan only) / avoidance
    rej = {}
    r = pc.move_ee("left", top_down(0.30, 0.15, -0.03, 0.0), allow_flip=True, plan_only=True)
    rej["inside_table"] = r["message"]
    checks.append(check("reject: goal 3 cm inside the table", not r["ok"] and not r["executed"], r["message"], "no plan"))
    right_tcp = res["final_poses"].get("right") if res["ok"] else None
    if right_tcp is not None:
        r = pc.move_ee("left", top_down(*right_tcp[:3], 0.0), allow_flip=True, plan_only=True)
        rej["on_right_arm"] = r["message"]
        checks.append(check("reject: left goal at the right arm's TCP", not r["ok"] and not r["executed"], r["message"],
                            "no plan"))
    same = top_down(0.25, 0.0, 0.09, 0.0)
    rl = pc.move_ee("left", same, allow_flip=True, plan_only=True)
    rr = pc.move_ee("right", same, allow_flip=True, plan_only=True)
    rb = pc.move_both(same, same, allow_flip=True, plan_only=True)
    rej["arms_crossing"] = dict(left=rl["message"], right=rr["message"], both=rb["message"])
    checks.append(check("reject: both arms to the same point (each alone is feasible)",
                        rl["ok"] and rr["ok"] and not rb["ok"] and not rb["executed"],
                        f"left alone {rl['ok']}, right alone {rr['ok']}, together: {rb['message']}", "no plan"))

    a_pose, b_pose = top_down(0.30, 0.45, 0.12, 0.0), top_down(0.30, 0.05, 0.12, 0.0)
    run("avoid: to start A", lambda: pc.move_ee("left", a_pose, allow_flip=True), {"left": a_pose})
    checks.append(check("scene: add a box obstacle", pc.add_box("virtual_wall", (0.30, 0.25, 0.08, 1, 0, 0, 0),
                                                                (0.30, 0.04, 0.16))["ok"], "virtual_wall", "ok"))
    res = run("avoid: A -> B over the box", lambda: pc.move_ee("left", b_pose, allow_flip=True), {"left": b_pose})
    rej["avoid_duration_s"] = res.get("duration")
    checks.append(check("scene: remove the box", pc.remove("virtual_wall")["ok"], "virtual_wall", "ok"))
    metrics["rejections"] = rej

    # 4) Pilz LIN straight down / up from where the left TCP is now
    up = res["final_poses"]["left"] if res["ok"] else top_down(0.30, 0.05, 0.12, 0.0)
    low = (up[0], up[1], up[2] - 0.05) + tuple(up[3:])
    for label, goal in (("lin: straight down 5 cm", low), ("lin: straight up 5 cm", up)):
        res = run(label, lambda: pc.move_ee("left", goal, linear=True), {"left": goal})

    # scene API: a small box at the left TCP, attached, carried, detached
    tcp0 = matrix(res["final_poses"]["left"] if res["ok"] else up)
    box_pose = tuple(tcp0[:3, 3] + tcp0[:3, 2] * 0.02) + (1.0, 0.0, 0.0, 0.0)
    pc.add_box("test_box", box_pose, (0.02, 0.02, 0.02))
    a = pc.attach("left", "test_box")
    checks.append(check("scene: attach a box to the left hand", a["ok"] and a["attached_to"] == "left", a["message"], "held"))
    T0 = matrix(pc.object_pose("test_box")["pose"])
    goal = top_down(0.30, 0.20, 0.12, 0.0)
    res = run("attached: carry the box", lambda: pc.move_ee("left", goal, allow_flip=True), {"left": goal})
    if res["ok"]:
        T1 = matrix(pc.object_pose("test_box")["pose"])
        expect = matrix(res["final_poses"]["left"]) @ np.linalg.inv(tcp0) @ T0
        dp = float(np.linalg.norm(T1[:3, 3] - expect[:3, 3]))
        checks.append(check("scene: the held box moved with the hand", dp < 0.003, f"{dp * 1000:.1f} mm off", "3 mm"))
        d = pc.detach("test_box")
        dd = float(np.linalg.norm(matrix(d.get("pose", box_pose))[:3, 3] - T1[:3, 3])) if d["ok"] else 1.0
        checks.append(check("scene: detach leaves the box where it is", d["ok"] and d["attached_to"] == "" and dd < 1e-3,
                            f"{d['message']}, moved {dd * 1000:.2f} mm", "< 1 mm"))
    checks.append(check("scene: remove the box", pc.remove("test_box")["ok"], "test_box", "ok"))

    # choose_grasp (no object): an unreachable candidate first, then a reachable one
    cands = [top_down(0.30, 0.20, -0.10, 0.0), top_down(0.30, 0.15, 0.10, 0.0)]
    g = pc.choose_grasp("left", "", cands, widths=[0.03, 0.03], check_approach=True)
    metrics["choose_grasp"] = {k: v for k, v in g.items()}
    checks.append(check("choose_grasp: skips the unreachable candidate, returns the next + pre-grasp joints",
                        g["ok"] and g["index"] == 1 and len(g.get("pre_grasp_joints", [])) == 6, g["message"], "index 1"))
    run("left home", lambda: pc.home("left"), {"left": "home"})

    v_real = {n: planning_limits("real")["joint_limits"][n]["max_velocity"] for n in urdf_limits()}
    checks.append(check("config: real profile joint velocity cap", max(v_real.values()) <= 0.30 + 1e-9,
                        f"max {max(v_real.values())} rad/s", "0.30 rad/s"))
    moves = [m for m in metrics["moves"] if m.get("ok")]
    metrics["summary"] = {
        "moves": len(metrics["moves"]), "ok": len(moves),
        "max_final_joint_err_rad": max((m["final_joint_error"] for m in moves), default=None),
        "mean_plan_s": round(float(np.mean([m["plan_time"] for m in moves])), 3) if moves else None,
        "max_plan_s": max((m["plan_time"] for m in moves), default=None),
        "mean_traj_s": round(float(np.mean([m["duration"] for m in moves])), 3) if moves else None,
        "max_tcp_err_mm": max((e[0] * 1000 for m in moves for e in m.get("tcp_err", {}).values()), default=None),
    }
    ok = all(c["pass"] for c in checks)
    lines = [f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}: {c['value']} (limit {c['limit']})" for c in checks]
    lines.append(f"MOVEIT_TEST {'PASS' if ok else 'FAIL'} ({sum(c['pass'] for c in checks)}/{len(checks)} checks, "
                 f"{time.time() - t_wall:.0f} s wall) summary {json.dumps(metrics['summary'])}")
    print(lines[-1], flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(dict(pass_all=ok, checks=checks, metrics=metrics, wall_s=round(time.time() - t_wall, 1),
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1, default=float)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    os._exit(rc)
