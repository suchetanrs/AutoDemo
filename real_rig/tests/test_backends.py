#!/usr/bin/env python3
"""RealRobot (real_rig/backends.py) against the fake right arm (fake_rig.py): fake + test in ONE container, --net none,
a private ROS_DOMAIN_ID, LOCALHOST discovery (never the rig's network).

  python3 real_rig/tests/test_backends.py OUT_DIR        (host; needs rr.ROS_IMAGE)
Checks: dry run sends nothing; execute plays a MoveIt-like (t, q) trajectory and a gripper goal; left-arm commands are
refused; a too-fast trajectory fails with speed_cap and every later command is refused.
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
    from real_rig.backends import RealRobot, RIGHT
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
    goals_after_dry = [e for e in json.load(open(log)) if e["kind"] in ("traj_goal", "gripper_goal")]
    res["dry_sent_nothing"] = not goals_after_dry

    import rclpy
    rclpy.try_shutdown()
    rob = RealRobot(execute=True, discovery_s=6)
    r = rob.execute(*traj([0.1, 0.05, 0, 0, 0, 0], 3.0))
    res["exec_reached"] = r["final_joint_err"] < 0.03
    rob.gripper("right", 0.05)
    res["gripper_open"] = abs(rob.state()["arms"]["right"]["grip"] - 0.05) < 0.006
    try:
        rob.execute(["left_joint%d" % i for i in range(1, 7)], [0, 1], [START, START])
        res["left_refused"] = False
    except ValueError:
        res["left_refused"] = True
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
              "FAKE=$!; sleep 2.5; python3 /demo/real_rig/tests/test_backends.py --inner /work/fake.json; RC=$?; "
              "kill $FAKE; wait $FAKE 2>/dev/null; exit $RC")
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
