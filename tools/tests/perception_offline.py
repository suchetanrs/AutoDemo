"""Quick-tier perception: T5 (seg_test) + T6 (grasp_test) on the sim fixtures and a GT-free sanity check of the real
captures, in ONE process with ONE segmenter load (grasp image).

  python -m tools.tests.perception_offline --out OUT [--fixtures tools/fixtures]

Real captures have no ground truth, so the sanity check is: every camera's colour + depth load, the segmenter and the
pose estimator run without errors, and the scene objects that are known to be there are found
(bowl_run1c: bowl and tub detected in the scene camera with a pose inside the lightbox; vials: the table plane is
found and the yellow rack + black tray are detected with vial prompts). OUT/summary.txt, exit 0 = PASS.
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
# real fixture -> (prompts (None = the default table objects), {cam: objects that must be detected}, objects that must
# get a pose inside the lightbox)
VIALS = {"rack": ["yellow foam rack"], "tray": ["black tray"]}
# generic backend: fixture -> (objects.yaml scene, objects that must get a pose inside the lightbox)
REAL_GENERIC = {"bowl_run1c": ("table", ["bowl", "bin"]), "vials_cap1": ("vials", ["rack", "tray"]),
                "vials_cap4": ("vials", ["rack", "tray"])}
REAL_EXPECT = {"bowl_run1c": (None, {"cam_335lg": ["bowl", "bin"]}, ["bowl", "bin"]),
               "vials_cap1": (VIALS, {"cam_335lg": ["rack", "tray"], "cam_305g": ["rack"]}, []),
               "vials_cap4": (VIALS, {"cam_335lg": ["rack", "tray"], "cam_305g": ["rack"]}, [])}


def sub(module, argv):
    old = sys.argv
    sys.argv = [module.__name__] + argv
    try:
        return module.main()
    finally:
        sys.argv = old


def real_generic(fixtures, out, lines, backend):
    from perception.capture_io import segment_objects
    from perception.pose import estimator
    from perception.pose.overlay import render_capture
    seg = segmenter.make_segmenter(MODEL)
    specs, scenes = estimator.load_specs()
    ok_all = True
    for name, (scene, expect) in REAL_GENERIC.items():
        cap = os.path.join(fixtures, "real", name, "conv")
        od = os.path.join(out, "real", name, "generic")
        problems, t0 = [], time.time()
        try:
            segment_objects(seg, cap, os.path.join(od, "masks"), scenes[scene], specs, zoom=True)
            r = estimator.estimate_capture(cap, os.path.join(od, "masks"), scenes[scene], specs, backend_name=backend,
                                           cams=["cam_335lg"])
            render_capture(cap, r, od, specs)
            json.dump(r, open(os.path.join(od, "estimate.json"), "w"), indent=1, default=float)
            for o in expect:
                e = r.get(o, {})
                if not e.get("ok"):
                    problems.append(f"{o} pose failed: {e.get('error')}")
                elif not (LIGHTBOX_X[0] < e["pose"]["x"] < LIGHTBOX_X[1] and LIGHTBOX_Y[0] < e["pose"]["y"] < LIGHTBOX_Y[1]):
                    problems.append(f"{o} pose outside the lightbox {e['pose']}")
            found = {k: (v["pose"], v["score"]) for k, v in r.items() if not k.startswith("_") and v.get("ok")}
        except Exception as e:  # noqa: BLE001
            problems.append(f"{type(e).__name__}: {e}")
            found = {}
        ok_all &= not problems
        lines.append(f"INFO  real {name} generic ({backend}, scene cam): {'; '.join(problems) or 'expected objects posed'} "
                     f"(posed {({k: v[1] for k, v in found.items()})}, {time.time() - t0:.1f} s)")
    return ok_all


def real_sanity(fixtures, out, lines):
    import numpy as np
    from perception.capture_io import segment_capture
    from perception.pose import grasp_pose as gp
    seg = segmenter.make_segmenter(MODEL)
    ok_all = True
    for name, (prompts, detect, expect) in REAL_EXPECT.items():
        cap = os.path.join(fixtures, "real", name, "conv")
        od = os.path.join(out, "real", name)
        problems = []
        try:
            cams = gp.capture_cams(cap)
            for c in cams:
                cam = gp.load_cam(cap, c)
                valid = float((cam["depth"] > 0).mean())
                if valid < 0.3:
                    problems.append(f"{c} depth valid {valid:.2f} < 0.3")
            t0 = time.time()
            dets = segment_capture(seg, cap, os.path.join(od, "masks"), prompts)
            res, sc = gp.estimate_all(cap, os.path.join(od, "masks"), expect) if expect else ({}, gp.Scene(cap, os.path.join(od, "masks")))
            t = time.time() - t0
            if sc.floor is None:
                problems.append("no table plane")
            for c, objs in detect.items():
                problems += [f"{o} not detected in {c}" for o in objs if o not in dets.get(c, {}).get("objects", {})]
            for o in expect:
                r = res.get(o, {})
                if not r.get("ok"):
                    problems.append(f"{o} pose failed: {r.get('error')}")
                elif not (LIGHTBOX_X[0] < r["pose"]["x"] < LIGHTBOX_X[1] and LIGHTBOX_Y[0] < r["pose"]["y"] < LIGHTBOX_Y[1]):
                    problems.append(f"{o} pose outside the lightbox {r['pose']}")
            found = {c: sorted(d["objects"]) for c, d in dets.items()}
            json.dump(dict(found=found, poses={o: res[o].get("pose") for o in expect}), open(os.path.join(od, "sanity.json"), "w"),
                      indent=1, default=float)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{type(e).__name__}: {e}")
            found, t = {}, 0.0
        ok_all &= not problems
        lines.append(f"{'PASS' if not problems else 'FAIL'}  real {name}: {'; '.join(problems) or 'ok'} "
                     f"(detected {found}, {t:.1f} s)")
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", default="tools/fixtures")
    ap.add_argument("--backend", default=os.environ.get("AUTODEMO_POSE_BACKEND", "legacy"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from tools.tests import grasp_test, seg_test
    lines, t0 = [], time.time()
    seg_caps = sorted(glob.glob(os.path.join(a.fixtures, "sim", "seg_cap*")))
    grasp_caps = sorted(glob.glob(os.path.join(a.fixtures, "sim", "grasp_cap*")))
    rc5 = sub(seg_test, ["--captures", *seg_caps, "--out", os.path.join(a.out, "seg"), "--models", MODEL, "--repeat", "1"])
    lines.append(f"{'PASS' if rc5 == 0 else 'FAIL'}  T5 seg_test on {len(seg_caps)} sim fixtures "
                 f"({[ln for ln in open(os.path.join(a.out, 'seg', 'summary.txt')) if ln.startswith('==')][0].strip()[:120]})")
    rc6 = sub(grasp_test, ["--captures", *grasp_caps, "--out", os.path.join(a.out, "grasp")])
    lines.append(f"{'PASS' if rc6 == 0 else 'FAIL'}  T6 grasp_test on {len(grasp_caps)} sim fixtures "
                 f"({open(os.path.join(a.out, 'grasp', 'summary.txt')).read().splitlines()[-1][:160]})")
    ok_real = real_sanity(a.fixtures, a.out, lines)
    if a.backend != "legacy":
        real_generic(a.fixtures, a.out, lines, a.backend)     # informational (see the module docstring)
    ok = rc5 == 0 and rc6 == 0 and ok_real
    lines.append(f"PERCEPTION_OFFLINE {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    print("\n".join(lines), flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
