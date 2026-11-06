#!/usr/bin/env python3
"""RealRobot (real_rig/backends.py) against two fake arms (fake_rig.py --arm right / left): fake + test in ONE container, --net none,
a private ROS_DOMAIN_ID, LOCALHOST discovery (never the rig's network).

  python3 real_rig/tests/test_backends.py OUT_DIR        (host; needs rr.ROS_IMAGE)
Checks: dry run sends nothing; execute plays a MoveIt-like (t, q) trajectory on the right arm, a both-arm trajectory (two
goals together) and a left gripper goal; a partial-arm trajectory is refused; a too-fast trajectory fails with speed_cap
and every later command is refused.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
START = [-0.0221, 0.6776, -0.4293, -0.0413, -0.0491, 0.007]


def inner(log):
    import numpy as np
    sys.path.insert(0, ROOT)
    from real_rig.backends import RealRobot, RIGHT, LEFT
    res = {}

    def traj(dq, T, n=30, q0=START):
        t = np.linspace(0, T, n)
        s = 10 * (t / T) ** 3 - 15 * (t / T) ** 4 + 6 * (t / T) ** 5      # test stimulus only (stands in for MoveIt)
        ds = (30 * (t / T) ** 2 - 60 * (t / T) ** 3 + 30 * (t / T) ** 4) / T
        return RIGHT, t, np.array(q0) + s[:, None] * np.array(dq), ds[:, None] * np.array(dq)

    dry = RealRobot(execute=False, discovery_s=6)
    st = dry.state()
    res["state_right"] = bool(np.allclose(st["arms"]["right"]["q"], START, atol=1e-3))
    r = dry.execute(*traj([0.1, 0.05, 0, 0, 0, 0], 3.0))
    res["dry_not_moved"] = r["final_joint_err"] > 0.05
    dry.close()
    goals_after_dry = [e for f in (log, log.replace(".json", "_left.json")) for e in json.load(open(f))
                       if e["kind"] in ("traj_goal", "gripper_goal")]
    res["dry_sent_nothing"] = not goals_after_dry

    rob = RealRobot(execute=True, discovery_s=6)
    r = rob.execute(*traj([0.1, 0.05, 0, 0, 0, 0], 3.0))
    res["exec_reached"] = r["final_joint_err"] < 0.03
    rob.gripper("right", 0.05)
    res["gripper_open"] = abs(rob.state()["arms"]["right"]["grip"] - 0.05) < 0.006
    _, t, qr, vr = traj([0.05, 0, 0, 0, 0, 0], 3.0, q0=rob.state()["arms"]["right"]["q"])
    _, _, ql, vl = traj([-0.05, 0.05, 0, 0, 0, 0], 3.0, q0=rob.state()["arms"]["left"]["q"])
    r = rob.execute(LEFT + RIGHT, t, np.hstack([ql, qr]), np.hstack([vl, vr]))
    res["both_reached"] = r["final_joint_err"] < 0.03 and set(r["final_q"]) == {"left", "right"}
    rob.gripper("left", 0.04)
    res["left_gripper_open"] = abs(rob.state()["arms"]["left"]["grip"] - 0.04) < 0.006
    try:
        rob.execute(LEFT[:3], [0, 1], [START[:3], START[:3]])
        res["partial_refused"] = False
    except ValueError:
        res["partial_refused"] = True
    try:
        rob.execute(*traj([0.5, 0, 0, 0, 0, 0], 0.5, q0=rob.state()["arms"]["right"]["q"]))
        res["speed_cap"] = False
    except RuntimeError as e:
        res["speed_cap"] = str(e).startswith("speed_cap")
    try:
        rob.gripper("right", 0.0)
        res["refused_after_failure"] = False
    except RuntimeError:
        res["refused_after_failure"] = True
    print("RESULT " + json.dumps(res), flush=True)
    return 0 if all(res.values()) else 1


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.join(ROOT, "real_rig"))
    import rr
    script = (f"python3 /demo/real_rig/tests/fake_rig.py --start '{json.dumps(START)}' --mode ok --log /work/fake.json & "
              "FAKE=$!; "
              f"python3 /demo/real_rig/tests/fake_rig.py --arm left --start '{json.dumps(START)}' --mode ok --log /work/fake_left.json & "
              "FAKEL=$!; sleep 2.5; python3 /demo/real_rig/tests/test_backends.py --inner /work/fake.json; RC=$?; "
              "kill $FAKE $FAKEL; wait $FAKE $FAKEL 2>/dev/null; exit $RC")
    cmd = ["docker", "run", "--rm", "--init", "--name", f"suchetan_rr_backends_{os.getpid()}", "--net", "none",
           "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "ROS_DOMAIN_ID=92",
           "-e", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST", "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
           "-e", "R1_ROS_DOMAIN_ID=92", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
           "-v", f"{ROOT}:/demo:ro", "-v", f"{out}:/work", "-w", "/work",
           rr.ROS_IMAGE, "bash", "-c", f"source /opt/ros/jazzy/setup.bash; {script}"]
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    open(os.path.join(out, "run.log"), "w").write(p.stdout)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    print(line[-1] if line else p.stdout[-2000:])
    print(f"REAL_BACKENDS_TEST {'PASS' if p.returncode == 0 else 'FAIL'}")
    return p.returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inner"]:
        rc = inner(sys.argv[2])
        sys.stdout.flush()
        os._exit(rc)            # rclpy teardown with live executor threads aborts
    sys.exit(main())
