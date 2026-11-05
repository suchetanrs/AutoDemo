#!/usr/bin/env python3
"""Executor failure-path tests against the fake arm (fake_rig.py), all on the laptop, isolated from the rig:
each case runs fake + executor in ONE container with --net none, a private ROS_DOMAIN_ID and LOCALHOST discovery.

  python3 tests/test_executor.py OUT_DIR [--full-sequence SEQUENCE.json] [--only case,...]
Cases: ok, dry_run (default mode: nothing sent), reject, abort, stale, start_mismatch, track, empty_grasp, speed_cap,
stop_file, sigint (Ctrl-C); + full_ok / full_dry with --full-sequence (the real planned sequence, real timing).
Pass = the executor's reason code is the expected one, the expected cancel did / did not happen, and NOTHING was sent
after the failure (fake's goal log). OUT_DIR/summary.json + per case result.json / fake.json / run.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, RR)
import rr  # noqa: E402

START = [-0.0221, 0.6776, -0.4293, -0.0413, -0.0491, 0.007]


def mj_pts(qa, qb, T, dt=0.1):
    import numpy as np
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    n = int(round(T / dt))
    out = []
    for k in range(1, n + 1):
        s = k / n
        p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        dp = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
        out.append([round(k * dt, 4), (qa + p * (qb - qa)).tolist(), (dp * (qb - qa)).tolist()])
    out[-1][2] = [0.0] * 6
    return out


def synthetic(fast=False):
    """Short sequence with the real one's structure (traj / open / traj / close / check / lift / check / dump / ...)."""
    a = list(START)
    b = list(START); b[0] -= 0.25; b[1] += 0.20
    c = list(b); c[2] -= 0.05
    d = list(c); d[1] -= 0.08
    T = lambda lab, st, q0, q1, dur, **k: dict(dict(kind="traj", label=lab, stage=st, q_start=q0,
                                                    points=mj_pts(q0, q1, dur), goal_tol=0.03), **k)
    steps = [T("home -> pre-grasp", "pre_grasp", a, b, 0.6 if fast else 3.0, rebase=True),
             dict(kind="gripper", label="open", stage="open", width=0.07),
             T("approach", "grasp", b, c, 2.0),
             dict(kind="gripper", label="close", stage="close", width=0.0, expect_contact=True),
             dict(kind="check_grip", label="jaws on the bowl wall", stage="close", lo=0.002, hi=0.010, reason="empty_grasp"),
             T("lift", "lift", c, d, 2.0, rebase=True, goal_tol=0.06),
             dict(kind="check_grip", label="still holding", stage="lift", lo=0.002, hi=0.010, reason="empty_grasp"),
             dict(kind="gripper", label="dump", stage="dump", width=0.08),
             dict(kind="gripper", label="close", stage="close_after_dump", width=0.0),
             dict(kind="check_grip", label="jaws empty", stage="close_after_dump", lo=-0.002, hi=0.002, reason="bowl_still_in_jaws"),
             T("-> home", "home", d, a, 3.0)]
    return dict(arm="right", start_q=a, joint_names=[f"right_joint{i}" for i in range(1, 7)], steps=steps, problems=[])


# case: (fake mode, executor extra args, expected reason or None, cancel expected, sequence)
CASES = {
    "ok": ("ok", "--execute", None, False, "syn"),
    "dry_run": ("ok", "", None, False, "syn"),
    "reject": ("reject", "--execute", "goal_rejected", False, "syn"),
    "abort": ("abort", "--execute", "goal_aborted", False, "syn"),
    "stale": ("stale", "--execute", "joint_states_stale", True, "syn"),
    "start_mismatch": ("start_mismatch", "--execute", "start_mismatch", False, "syn"),
    "track": ("track", "--execute", "tracking_error", True, "syn"),
    "empty_grasp": ("empty_grasp", "--execute", "empty_grasp", False, "syn"),
    "speed_cap": ("ok", "--execute", "speed_cap", False, "fast"),
    "stop_file": ("ok", "--execute --stop-file /work/STOP", "operator_stop", True, "syn"),
    "sigint": ("ok", "--execute", "operator_stop", True, "syn"),
    "full_ok": ("ok", "--execute", None, False, "full"),
    "full_dry": ("ok", "", None, False, "full"),
}


def run_case(name, out, full_seq, domain):
    mode, extra, want, want_cancel, seqkind = CASES[name]
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    for f in ("result.json", "fake.json", "STOP"):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    seq = json.load(open(full_seq)) if seqkind == "full" else synthetic(fast=seqkind == "fast")
    with open(os.path.join(d, "sequence.json"), "w") as f:
        json.dump(seq, f)
    stop = "(sleep 4.5; touch /work/STOP) & " if name == "stop_file" else ""
    script = (f"python3 /rr/tests/fake_rig.py --start '{json.dumps(seq['start_q'])}' --mode {mode} --log /work/fake.json & "
              f"FAKE=$!; sleep 2.5; {stop}"
              + (f"python3 /rr/executor.py /work/sequence.json {extra} --result /work/result.json --discovery-s 6 & EX=$!; "
                 f"sleep 4.5; kill -INT $EX; wait $EX; RC=$?; " if name == "sigint" else
                 f"python3 /rr/executor.py /work/sequence.json {extra} --result /work/result.json --discovery-s 6; RC=$?; ") +
              f"sleep 0.5; kill $FAKE; wait $FAKE 2>/dev/null; exit $RC")
    cmd = ["docker", "run", "--rm", "--init", "--name", f"suchetan_r1_test_{name}_{os.getpid()}", "--net", "none",
           "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", f"ROS_DOMAIN_ID={domain}",
           "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST", "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
           "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1", "-v", f"{RR}:/rr:ro", "-v", f"{d}:/work", "-w", "/work",
           rr.ROS_IMAGE, "bash", "-c", f"source /opt/ros/jazzy/setup.bash; {script}"]
    t0 = time.time()
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    with open(os.path.join(d, "run.log"), "w") as f:
        f.write(p.stdout)
    res = json.load(open(os.path.join(d, "result.json"))) if os.path.exists(os.path.join(d, "result.json")) else {}
    ev = json.load(open(os.path.join(d, "fake.json"))) if os.path.exists(os.path.join(d, "fake.json")) else []
    goals = [e for e in ev if e["kind"] in ("traj_goal", "gripper_goal")]
    cancels = [e for e in ev if e["kind"] == "cancel"]
    reason = res.get("reason")
    checks = {"reason": reason == want, "status": res.get("status") == ("success" if want is None else "failed"),
              "cancel": bool(cancels) == want_cancel}
    if "--execute" not in extra:
        checks["nothing_sent"] = not goals and res.get("goals_sent") == 0
    else:
        checks["goals_match"] = len(goals) == res.get("goals_sent")
        if want is not None:       # nothing new after the failing goal: the fake saw exactly the executor's goals
            fail_t = res.get("ended", 0)
            checks["nothing_after_failure"] = all(e["t"] <= fail_t for e in goals)
    ok = all(checks.values())
    row = dict(case=name, fake_mode=mode, expected=want, got=reason, detail=res.get("detail"), hold=res.get("hold"),
               goals_sent=res.get("goals_sent"), fake_goals=len(goals), cancels=len(cancels), checks=checks, ok=ok,
               rc=p.returncode, wall_s=round(time.time() - t0, 1))
    print(f"{'PASS' if ok else 'FAIL'} {name:15s} expected {want} got {reason} goals {res.get('goals_sent')} "
          f"cancels {len(cancels)} ({row['wall_s']} s) {'' if ok else checks}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--full-sequence")
    ap.add_argument("--only")
    ap.add_argument("--domain", type=int, default=91)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    names = a.only.split(",") if a.only else [n for n in CASES if a.full_sequence or not n.startswith("full")]
    rows = [run_case(n, out, a.full_sequence, a.domain) for n in names]
    s = dict(passed=sum(r["ok"] for r in rows), total=len(rows), rows=rows)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(f"{s['passed']}/{s['total']} PASS")
    return 0 if s["passed"] == s["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
