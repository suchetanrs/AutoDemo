#!/usr/bin/env python3
"""ssh capture backend (R1b): ONE read-only scene-camera snapshot taken ON THE RIG, copied to the laptop.
Same output as dds_capture.py (RAW/capN/<cam>_color.jpg, <cam>_depth.rvl, meta_raw.json), because it IS dds_capture.py,
run in a throwaway container on the rig (minimal port of rig_grasp/grab.py's capture of suchetan/real_rig_pipeline):
  - image rr.RIG_ROS_IMAGE (ros2-ws:jazzy, already on the rig), --rm, host network, the rig's domain, CycloneDDS,
    subscriptions only (no publishers / services / actions / parameters);
  - the only mount is a per-capture scratch dir under rr.RIG_SCRATCH (/home/clutterbot/suchetan_ws/AutoDemo/r1_capture);
  - never touches the rig's stack containers or repo (no docker exec, no compose); the scratch dir is removed afterwards.

  python3 rig_capture.py RAW_DIR [--n 1] [--domain 27]
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rr  # noqa: E402
from rr import Refuse  # noqa: E402

SSH = ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes"] + rr.SSH_OPTS


def _sh(cmd, timeout, log):
    log.write("$ " + " ".join(cmd) + "\n")
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    log.write(r.stdout)
    log.flush()
    return r.returncode, r.stdout


def capture(raw, n=1, domain=rr.DOMAIN, tag="cap"):
    os.makedirs(raw, exist_ok=True)
    name = f"suchetan_r1_rigcap_{tag}_{os.getpid()}"
    rdir = f"{rr.RIG_SCRATCH}/{time.strftime('%Y%m%d_%H%M%S')}_{tag}_{os.getpid()}"
    t0 = time.time()
    with open(os.path.join(raw, "capture.log"), "w") as log:
        try:
            rc, out = _sh(SSH + [rr.RIG_SSH, f"mkdir -p {rdir}/out"], 30, log)
            if rc == 0:
                rc, out = _sh(["scp", "-q", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes"] + rr.SSH_OPTS + [
                               os.path.join(HERE, "dds_capture.py"), f"{rr.RIG_SSH}:{rdir}/dds_capture.py"], 60, log)
            if rc == 0:
                inner = (f"source /opt/ros/jazzy/setup.bash; python3 /work/dds_capture.py /work/out --n {n} --period 1.0 "
                         f"--cams {rr.CAM} --wait 20")
                remote = (f"timeout 90 docker run --rm --name {name} --network host -u $(id -u):$(id -g) -e HOME=/tmp "
                          f"-e ROS_DOMAIN_ID={domain} -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e PYTHONDONTWRITEBYTECODE=1 "
                          f"-v {rdir}:/work -w /work --entrypoint bash {rr.RIG_ROS_IMAGE} -c {shlex.quote(inner)}")
                t1 = time.time()
                rc, out = _sh(SSH + [rr.RIG_SSH, remote], 150, log)
                log.write(f"# rig container wall {time.time() - t1:.1f} s\n")
            if rc == 0:
                rc, out2 = _sh(["scp", "-qr", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes"] + rr.SSH_OPTS + [
                                f"{rr.RIG_SSH}:{rdir}/out/.", raw], 120, log)
                out += out2
        except subprocess.TimeoutExpired as e:
            rc, out = 124, f"timeout: {e}"
            _sh(SSH + [rr.RIG_SSH, f"docker rm -f {name}"], 30, log)          # our own container only
        finally:
            try:
                _sh(SSH + [rr.RIG_SSH, f"rm -rf {rdir}"], 30, log)
            except subprocess.TimeoutExpired:
                log.write(f"# could not remove {rdir}\n")
        log.write(f"# total {time.time() - t0:.1f} s, rc {rc}\n")
    print(out.strip()[-400:], flush=True)
    if rc != 0:
        raise Refuse("capture_failed", f"ssh capture rc {rc} on domain {domain}: " + " | ".join(out.strip().splitlines()[-3:]))
    return raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--domain", type=int, default=rr.DOMAIN)
    a = ap.parse_args()
    capture(os.path.abspath(a.raw), a.n, a.domain)
