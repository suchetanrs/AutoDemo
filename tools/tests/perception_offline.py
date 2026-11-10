"""Quick-tier perception (step 1): T5 (seg_test) + pose-GT (pose_gt_test) on the sim fixtures and a GT-free sanity check
of the real captures, in ONE process with ONE segmenter load (pose image), all through ROS 2: every fixture is played on
the rig's topics and perception grabs it / is called over its ROS interface (tools/tests/ros_harness.py). Prompts,
instances and meshes come from assets/objects.yaml only.

  python -m tools.tests.perception_offline --out OUT [--fixtures tools/fixtures] [--backend foundationpose|cpu]

Real captures have no ground truth, so the sanity check is: every camera's colour + depth load, segmentation and the
pose estimator run without errors, the table plane is found, the objects known to be there are detected (REAL_DETECT)
and the REAL_POSE ones get a pose inside the lightbox (scene camera only: the real wrist cams are not calibrated). Other
poses are reported as INFO (e.g. the real bowl mesh / depth mismatch, GP1). OUT/summary.txt, exit 0 = PASS.
"""
import argparse
import functools
import glob
import json
import os
import sys
import time

import perception.segmentation.segmenter as segmenter

segmenter.make_segmenter = functools.lru_cache(segmenter.make_segmenter)   # one load for every sub-test
MODEL = "gdino-base+sam2.1-large+siglip"
LIGHTBOX_X, LIGHTBOX_Y = (0.05, 0.95), (-0.85, 0.85)
# real fixture -> (objects.yaml scene, {cam: objects that must be detected}, objects that must get a pose in the lightbox)
REAL = {"bowl_run1c": ("table", {"cam_335lg": ["bowl", "bin"]}, ["bin"]),
        "vials_cap1": ("vials", {"cam_335lg": ["rack", "tray"], "cam_305g": ["rack"]}, ["rack"]),
        "vials_cap4": ("vials", {"cam_335lg": ["rack", "tray"], "cam_305g": ["rack"]}, ["rack"])}


def sub(module, argv):
    old = sys.argv
    sys.argv = [module.__name__] + argv
    try:
        return module.main()
    finally:
        sys.argv = old


def real_sanity(fixtures, out, lines, backend):
    from tools.tests.ros_harness import detections, harness
    h = harness()
    ok_all = True
    for name, (scene, detect, expect) in REAL.items():
        fx = os.path.join(fixtures, "real", name)
        cams = list(json.load(open(os.path.join(fx, "raw", "meta_raw.json")))["cams"])
        od = os.path.join(out, "real", name)
        problems, found, posed, missing, t0 = [], {}, {}, [], time.time()
        try:
            with h.play(fx):
                frames = h.grab(cams)
                for c in frames.names():
                    valid = float((frames[c]["depth"] > 0).mean())
                    if valid < 0.3:
                        problems.append(f"{c} depth valid {valid:.2f} < 0.3")
                resp, det, facts = h.perceive(scene, out_dir=os.path.abspath(od), backend=backend, cams=",".join(cams),
                                              pose_cams="cam_335lg", zoom=True, rerun=False)
            if det is None:
                raise RuntimeError(f"perceive failed: {resp}")
            found = {c: sorted(d) for c, d in facts["detections"].items()}
            for c, objs in detect.items():
                problems += [f"{o} not detected in {c}" for o in objs if o not in found.get(c, [])]
            if not facts["meta"].get("floor"):
                problems.append("no table plane")
            dd = detections(det)
            for o in expect:
                hits = [T for cls, _, T in dd.values() if cls == o]
                if not hits:
                    problems.append(f"{o} not posed")
                elif not any(LIGHTBOX_X[0] < T[0, 3] < LIGHTBOX_X[1] and LIGHTBOX_Y[0] < T[1, 3] < LIGHTBOX_Y[1] for T in hits):
                    problems.append(f"{o} pose outside the lightbox {[T[:3, 3].round(3).tolist() for T in hits]}")
            posed = {k: round(sc, 3) for k, (_, sc, _) in dd.items()}
            missing = sorted(set(facts["meta"].get("per_object", {})) - {cls for cls, _, _ in dd.values()})
        except Exception as e:  # noqa: BLE001
            problems.append(f"{type(e).__name__}: {e}")
        ok_all &= not problems
        lines.append(f"{'PASS' if not problems else 'FAIL'}  real {name} ({backend}, scene cam, via ROS): "
                     f"{'; '.join(problems) or 'ok'} (detected {found}, {time.time() - t0:.1f} s)")
        lines.append(f"INFO  real {name}: posed {posed}" + (f", not posed {missing}" if missing else ""))
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", default="tools/fixtures")
    ap.add_argument("--backend", default=os.environ.get("AUTODEMO_POSE_BACKEND") or "foundationpose")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from tools.tests import pose_gt_test, seg_test
    lines, t0 = [], time.time()
    seg_caps = sorted(glob.glob(os.path.join(a.fixtures, "sim", "seg_cap*")))
    pose_caps = sorted(glob.glob(os.path.join(a.fixtures, "sim", "grasp_cap*")))
    rc5 = sub(seg_test, ["--captures", *seg_caps, "--out", os.path.join(a.out, "seg"), "--models", MODEL, "--repeat", "1"])
    lines.append(f"{'PASS' if rc5 == 0 else 'FAIL'}  T5 seg_test on {len(seg_caps)} sim fixtures "
                 f"({[ln for ln in open(os.path.join(a.out, 'seg', 'summary.txt')) if ln.startswith('==')][0].strip()[:120]})")
    rc6 = sub(pose_gt_test, ["--captures", *pose_caps, "--out", os.path.join(a.out, "pose"), "--backends", a.backend,
                             "--overlays", "0"])
    lines.append(f"{'PASS' if rc6 == 0 else 'FAIL'}  pose_gt_test on {len(pose_caps)} sim fixtures "
                 f"({open(os.path.join(a.out, 'pose', 'summary.txt')).readline().strip()[:160]})")
    ok_real = real_sanity(a.fixtures, a.out, lines, a.backend)
    ok = rc5 == 0 and rc6 == 0 and ok_real
    lines.append(f"PERCEPTION_OFFLINE {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    print("\n".join(lines), flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
