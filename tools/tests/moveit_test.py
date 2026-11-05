#!/usr/bin/env python3
"""PASS/FAIL test of task 3: MoveIt plans + the gz sim executes (./run.sh moveit-test).

Needs the rig sim + simulation/bridge/piperx_bridge.py running (run.sh starts both).
  1) per arm, 10 scene poses (top-down pre-grasps over the plate/bowl area, a pose
     over the bin at the back right for the right arm, a tilted pose, home):
     planned (collision-aware IK + OMPL), executed in the sim; final joint error
     < 0.05 rad; final TCP within 1 cm / 3 deg of the goal; every executed sim state
     collision-free under the MoveIt model (arm-arm included);
  2) one simultaneous two-arm move (both_arms group, one trajectory); grippers open/close;
  3) rejections: a goal inside the table, a goal on the other arm, two individually
     valid goals whose combination collides (arms crossing); avoidance: a virtual
     wall between two poses, the straight joint path hits it, the plan does not;
  4) Pilz LIN straight descent / ascent (TCP stays on the line); physics sanity: a raw (unplanned) joint target that drives the fingers 6 cm into
     the lightbox floor must be stopped by contact (arm is torque-driven, not set
     kinematically); plus the setpoint-vs-joint lag during planned moves.
Writes OUT/summary.json, OUT/summary.txt; exit code 0 = all checks pass.

  python3 -m tools.tests.moveit_test --out /metrics/t3/run1
"""
import argparse
import json
import math
import os
import time

import numpy as np

from simulation.backends import make as sim_backends
from planning.piperx_moveit.api import PiperXMoveIt, flip, matrix_from_quat, tilted, top_down
from planning.piperx_moveit.config import ARMS

JOINT_TOL, POS_TOL, ROT_TOL = 0.05, 0.01, 3.0
# Scene (rig/world frame, metres). Arm bases at (0, +-0.355, 0.015) since task M (11.5 cm lower than
# before). Top-down TCP poses are only reachable in a band x 0.15..0.45 at z 0.05 (x <= 0.35 at z 0.15),
# |y - y_base| <~ 0.3 toward the centre, never at z >= 0.30 (J4 <= 89 deg limits the wrist; README
# "Reachability"). Real layout (task M): plate (0.405, -0.085), bowl (0.613, -0.323) beyond the top-down
# band (grasped by a tilted wall pinch, the real rig's pre-grasp below), tub opening (0.581, -0.7415),
# rim z 0.323: drop poses over it are reachable only ~30-45 deg below horizontal (posecheck scan).
LEFT_POSES = [
    ("pregrasp plate-area centre", top_down(0.30, 0.10, 0.12, 0.0)),
    ("pregrasp plate-area front", top_down(0.25, 0.20, 0.12, math.pi / 2)),
    ("pregrasp bowl-area low", top_down(0.35, 0.05, 0.08, math.pi / 4)),
    ("pregrasp far, low", top_down(0.40, 0.30, 0.06, 0.0)),
    ("pregrasp left side", top_down(0.20, 0.45, 0.12, math.pi / 2)),
    ("high over table", top_down(0.25, 0.30, 0.20, 0.0)),
    ("pregrasp far left", top_down(0.45, 0.40, 0.10, -math.pi / 4)),
    ("tilted 45 deg forward", tilted(0.35, 0.50, 0.35, 45)),
    ("pregrasp centre line", top_down(0.30, 0.00, 0.12, 0.0)),
    ("home", "home"),
]
RIGHT_POSES = [
    ("pregrasp over the plate (real layout)", top_down(0.38, -0.10, 0.10, 0.0)),
    ("pregrasp plate-area front", top_down(0.25, -0.20, 0.12, math.pi / 2)),
    ("pregrasp bowl wall pinch (real rig plan_grasp2)", tilted(0.477, -0.341, 0.171, 72)),
    ("above tub, tilted", tilted(0.50, -0.65, 0.40, 30, -45)),
    ("above tub, steeper", tilted(0.45, -0.60, 0.40, 45, -30)),
    ("pregrasp far, low", top_down(0.40, -0.30, 0.06, 0.0)),
    ("pregrasp right side", top_down(0.20, -0.45, 0.12, math.pi / 2)),
    ("high over table", top_down(0.25, -0.30, 0.20, 0.0)),
    ("pregrasp centre line", top_down(0.30, 0.00, 0.12, 0.0)),
    ("home", "home"),
]
BOTH = (top_down(0.30, 0.15, 0.18, 0.0), top_down(0.30, -0.15, 0.18, 0.0))


def check(name, ok, value, limit):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value} (limit {limit})", flush=True)
    return {"name": name, "pass": bool(ok), "value": value, "limit": limit}


def pose_err(rig, arm, q, goal):
    """Position / rotation error of the TCP; the 180-deg-about-approach twin counts (api.flip)."""
    p = rig.fk(arm, q)
    dp = float(np.linalg.norm(np.array(p[:3]) - np.array(goal[:3])))
    Ra = matrix_from_quat(p[3:])
    dr = min(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ matrix_from_quat(g[3:])) - 1) / 2))))
             for g in (goal, flip(goal)))
    return dp, dr


def move_checks(rig, label, res, goals):
    """goals: {arm: pose tuple | 'home'}; res: plan_and_execute(_both) result."""
    c = [check(f"{label}: planned", res["ok"], res.get("error") or f"{res['plan_s']} s", "plan found")]
    if not res["ok"]:
        return c
    c.append(check(f"{label}: final joint error", res["final_joint_err"] < JOINT_TOL,
                   f"{res['final_joint_err']:.4f} rad", f"{JOINT_TOL} rad"))
    for arm, g in goals.items():
        if isinstance(g, str):
            continue
        dp, dr = pose_err(rig, arm, res["final_q"][arm], g)
        res.setdefault("tcp_err", {})[arm] = [dp, dr]
        c.append(check(f"{label}: {arm} TCP at goal", dp < POS_TOL and dr < ROT_TOL,
                       f"{dp * 1000:.1f} mm / {dr:.2f} deg", f"{POS_TOL * 1000:.0f} mm / {ROT_TOL} deg"))
    bad = rig.path_collisions(res["history"])
    res["path_collisions"] = len(bad)
    c.append(check(f"{label}: executed path collision-free ({len(res['history'])} sim states)", not bad,
                   f"{len(bad)} colliding", 0))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", default="", help="scene-camera MP4 path as seen by the gz container")
    args = ap.parse_args()
    t_wall = time.time()
    _, sim = sim_backends(unpause=True)
    rig = PiperXMoveIt(sim, node_name="piperx_moveit_test")
    if args.video:
        sim.bridge.send({"cmd": "record", "start": True, "path": args.video})
    checks, metrics = [], {"moves": []}
    st = rig.state()
    checks.append(check("bridge: sim state received", st is not None, f"t={st['t']:.2f} s", "state"))
    lags = []

    def run(label, fn, goals):
        res = fn()
        hist = res.get("history", [])
        checks.extend(move_checks(rig, label, res, goals))
        lags.append(res.get("max_sp_lag", 0.0))
        row = {k: v for k, v in res.items() if k != "history"}
        row["label"] = label
        metrics["moves"].append(row)
        print(f"   {label}: plan {res.get('plan_s')} s, traj {res.get('traj_duration_s')} s, "
              f"exec {res.get('exec_wall_s')} s wall, err {res.get('final_joint_err', float('nan')):.4f} rad", flush=True)
        return res, hist

    # 1) 10 poses per arm (start: both at home)
    for arm, poses in (("left", LEFT_POSES), ("right", RIGHT_POSES)):
        for k, (name, goal) in enumerate(poses):
            run(f"{arm} #{k + 1} {name}", lambda: rig.plan_and_execute(arm, goal), {arm: goal})

    # 2) both arms at once (one both_arms trajectory)
    res, hist = run("both arms simultaneous", lambda: rig.plan_and_execute_both(*BOTH),
                    {"left": BOTH[0], "right": BOTH[1]})
    if res["ok"]:
        moved = {a: [h["t"] for h in hist if np.max(np.abs(np.array(h[a]) - np.array(hist[0][a]))) > 0.01]
                 for a in ARMS}
        overlap = (min(moved["left"][-1], moved["right"][-1]) - max(moved["left"][0], moved["right"][0])
                   if moved["left"] and moved["right"] else 0.0)
        checks.append(check("both arms simultaneous: arms move at the same time", overlap > 0.5,
                            f"{overlap:.2f} s overlap", "> 0.5 s"))
    for arm in ARMS:   # grippers (MoveIt only tracks them; the bridge drives gripper_cmd)
        w_open, w_closed = rig.gripper(arm, 0.08), rig.gripper(arm, 0.0)
        metrics.setdefault("gripper", {})[arm] = [w_open, w_closed]
        checks.append(check(f"{arm} gripper open 80 mm / close", abs(w_open - 0.08) < 0.005 and w_closed < 0.005,
                            f"{w_open * 1000:.1f} / {w_closed * 1000:.1f} mm", "5 mm"))
    res, _ = run("both arms home", lambda: rig.plan_and_execute_both("home", "home"), {"left": "home", "right": "home"})

    # 3) rejections / avoidance
    rej = {}
    tgt_before = np.array(rig.state()["arms"]["left"]["target"])   # commanded joint target
    _, info = rig.plan("left", top_down(0.30, 0.15, -0.03, 0.0))
    rej["inside_table"] = info
    checks.append(check("reject: goal 3 cm inside the table", not info["ok"], info["error"], "no plan"))
    right_tcp = rig.state()["arms"]["right"]["tcp"]
    _, info = rig.plan("left", top_down(right_tcp[0], right_tcp[1], right_tcp[2], 0.0))
    rej["on_right_arm"] = info
    checks.append(check("reject: left goal at the right arm's TCP", not info["ok"], info["error"], "no plan"))
    same = top_down(0.30, 0.0, 0.12, 0.0)
    q_l, q_r = rig.ik("left", same), rig.ik("right", same)
    _, info = rig.plan_both(same, same)
    rej["arms_crossing"] = dict(info, left_alone_ok=q_l is not None, right_alone_ok=q_r is not None)
    checks.append(check("reject: both arms to the same point (each alone is valid)",
                        q_l is not None and q_r is not None and not info["ok"],
                        f"left alone {'ok' if q_l is not None else 'no IK'}, right alone "
                        f"{'ok' if q_r is not None else 'no IK'}, together: {info['error']}", "no plan"))
    moved = float(np.max(np.abs(np.array(rig.state()["arms"]["left"]["target"]) - tgt_before)))
    checks.append(check("rejected goals: nothing sent to the arm (joint target unchanged)", moved < 1e-6,
                        f"{moved:.1e} rad", "0"))

    a_pose, b_pose = top_down(0.30, 0.45, 0.12, 0.0), top_down(0.30, 0.05, 0.12, 0.0)
    r0, _ = run("avoid: to start A", lambda: rig.plan_and_execute("left", a_pose), {"left": a_pose})
    rig.add_box("virtual_wall", (0.30, 0.25, 0.08), (0.30, 0.04, 0.16))
    qa, qb = rig.q("left"), rig.ik("left", b_pose)
    straight_hits = sum(rig.colliding(rig.robot_state(override={"left": qa + s * (qb - qa)}), padded=False)
                        for s in np.linspace(0, 1, 50)) if qb is not None else 0
    res, _ = run("avoid: A -> B over a virtual wall", lambda: rig.plan_and_execute("left", b_pose), {"left": b_pose})
    rej["avoid"] = {"straight_line_colliding_samples": int(straight_hits), "plan_ok": res["ok"]}
    if res["ok"]:
        tcp_z = max(rig.fk("left", h["left"])[2] for h in res["history"])
        rej["avoid"]["max_tcp_z"] = tcp_z
        checks.append(check("avoid: straight joint path hits the wall, the executed plan goes around",
                            straight_hits > 0 and res["path_collisions"] == 0,
                            f"straight {straight_hits}/50 samples colliding; executed {res['path_collisions']} colliding, max TCP z "
                            f"{tcp_z:.2f} m (wall top 0.16)", "straight > 0, executed 0"))
    rig.remove_object("virtual_wall")
    metrics["rejections"] = rej

    # 4) physics sanity: drive the fingers into the floor WITHOUT planning
    pre = top_down(0.30, 0.20, 0.10, 0.0)
    run("physics: to pre-contact pose", lambda: rig.plan_and_execute("left", pre), {"left": pre})
    # Pilz LIN: straight TCP descent and back (approach / retreat for grasps)
    low = top_down(0.30, 0.20, 0.05, 0.0)
    for label, goal in (("lin: straight down 5 cm", low), ("lin: straight up 5 cm", pre)):
        res, hist = run(label, lambda: rig.plan_and_execute("left", goal, planner="lin"), {"left": goal})
        if res["ok"]:
            pts = np.array([rig.fk("left", h["left"])[:3] for h in hist])
            dev = float(np.max(np.linalg.norm(pts[:, :2] - np.array(goal[:2]), axis=1)))
            metrics.setdefault("lin", []).append({"label": label, "max_xy_dev_m": dev})
            checks.append(check(f"{label}: TCP stays on the line", dev < 0.01, f"{dev * 1000:.1f} mm", "10 mm"))
    rs = rig.robot_state()
    q_pre = rig.q("left")
    ok_ik = rs.set_from_ik("left_arm", rig._pose_msg(top_down(0.30, 0.20, -0.06, 0.0)), "left_tcp", 0.1)
    rs.update()
    q_in = np.array(rs.get_joint_group_positions("left_arm"))
    sim.send_joints_raw("left", q_in)
    st = sim.bridge.wait_sim(3.0)
    s = st["arms"]["left"]
    jerr = float(np.max(np.abs(np.array(s["q"]) - q_in)))
    sp_err = float(np.max(np.abs(np.array(s["sp"]) - q_in)))
    phys = {"ik_into_floor": bool(ok_ik), "target_tcp_z": -0.06, "tcp_z": s["tcp"][2], "joint_err_to_target": jerr,
            "setpoint_err_to_target": sp_err, "q_target": q_in.tolist(), "q": s["q"]}
    checks.append(check("physics: floor contact stops a raw command 6 cm into the floor",
                        bool(ok_ik) and s["tcp"][2] > -0.02 and jerr > JOINT_TOL and sp_err < 1e-3,
                        f"TCP z {s['tcp'][2] * 100:.1f} cm (target -6.0), joint err {jerr:.3f} rad, "
                        f"setpoint reached target ({sp_err:.1e})", "TCP z > -2 cm, joint err > 0.05"))
    sim.send_joints_raw("left", q_pre)
    sim.bridge.wait_sim(2.0)
    run("physics: back home", lambda: rig.plan_and_execute("left", "home"), {"left": "home"})
    metrics["physics"] = phys
    metrics["max_sp_lag_rad"] = max(lags) if lags else 0.0
    checks.append(check("physics: joints lag the servo setpoint while moving (torque-driven, not set)",
                        metrics["max_sp_lag_rad"] > 1e-3, f"max {metrics['max_sp_lag_rad']:.4f} rad", "> 0.001 rad"))

    if args.video:
        sim.bridge.send({"cmd": "record", "start": False, "path": args.video})
        sim.bridge.wait_sim(1.0)
    moves = [m for m in metrics["moves"] if m.get("ok")]
    metrics["summary"] = {
        "moves": len(metrics["moves"]), "planned": len(moves),
        "max_final_joint_err_rad": max((m["final_joint_err"] for m in moves), default=None),
        "mean_plan_s": round(float(np.mean([m["plan_s"] for m in moves])), 3) if moves else None,
        "max_plan_s": max((m["plan_s"] for m in moves), default=None),
        "mean_traj_s": round(float(np.mean([m["traj_duration_s"] for m in moves])), 3) if moves else None,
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
    os._exit(rc)   # MoveItPy / rclpy threads can hang interpreter shutdown
