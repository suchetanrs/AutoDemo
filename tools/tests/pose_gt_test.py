"""Pose-GT test (batch GP, SCOPING_POSE.md C6): 6D pose of every object in sim captures vs the sim ground truth, for the
legacy hand fits (perception/pose/grasp_pose.py, vial_pose.py) and the generic estimator (perception/pose/estimator.py)
side by side on the same captures.

  python -m tools.tests.pose_gt_test --captures DIR [DIR ...] --out OUT [--names N ...] [--backends legacy,foundationpose]
         [--masks-from OUT_OF_AN_EARLIER_RUN]

Scorer only: <capture>/gt/object_poses.json (world poses of the mesh frames). Instances of one model (vial_1.., dish_1..)
are matched to the GT by position (closest first). Errors: translation of the mesh frame |t - t_gt| (3D, also xy / z),
rotation modulo the object's symmetry (objects.yaml, same as estimator.canonicalize), lying vs standing (up axis < 20 deg
from horizontal). PASS (generic backend only; legacy is reported): every GT object found, <= --trans-tol mm (3) and
<= --rot-tol deg (4), lying/standing correct. OUT/summary.txt, OUT/results.json, OUT/<cap>/<backend>/overlay_<cam>.png.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from perception.pose import estimator as est
from perception.pose import grasp_pose as gp

LYING_MAX_DEG = 20.0


def gt_poses(capture):
    js = json.load(open(os.path.join(capture, "gt", "object_poses.json")))
    return {n: gp.pose_matrix(p[:3], gp.q2R(*p[3:7])) for n, p in js["poses"].items()}


def legacy_poses(cap, specs, scenes, objs, seg, out):
    """{instance: T} from the hand fits (table: grasp_pose.estimate_all, vials: vial_pose.estimate) on their own masks."""
    from perception.capture_io import segment_capture
    from perception.pose import vial_pose
    res = {}
    if any(o in scenes["table"] for o in objs):
        md = os.path.join(out, "masks_legacy_table")
        if seg is not None:
            segment_capture(seg, cap, md)
        r, _ = gp.estimate_all(cap, md, [o for o in gp.OBJECTS if o in objs])
        res.update({o: np.array(v["T_obj"]) for o, v in r.items() if o != "_meta" and v.get("ok")})
    if any(o in scenes["vials"] for o in objs):
        md = os.path.join(out, "masks_legacy_vials")
        if seg is not None:
            segment_capture(seg, cap, md, vial_pose.PROMPTS, instances=vial_pose.INSTANCES)
        r = vial_pose.estimate(cap, md)
        for i, v in enumerate(r["vials"]):
            res[f"vial_{i + 1}"] = np.array(v["T_obj"])
        for i, d in enumerate(r["dishes"]):
            res[f"dish_{i + 1}"] = np.array(d["T_obj"])
        for k in ("rack", "tray"):
            if r[k].get("ok"):
                res[k] = np.array(r[k]["T_obj"])
    return res


def generic_poses(cap, specs, scenes, objs, seg, out, backend):
    from perception.capture_io import segment_objects
    md = os.path.join(out, "masks_generic")
    if seg is not None:
        segment_objects(seg, cap, md, objs, specs)
    r = est.estimate_capture(cap, md, objs, specs, backend_name=backend)
    return {k: np.array(v["T_obj"]) for k, v in r.items() if k != "_meta" and v.get("ok")}, r


def match(gt, est_T, specs):
    """GT name -> estimate name, per model class, closest positions first (each estimate used once)."""
    pairs = []
    for g, Tg in gt.items():
        for e, Te in est_T.items():
            if est.key_class(g, specs) == est.key_class(e, specs):
                pairs.append((float(np.linalg.norm(Tg[:3, 3] - Te[:3, 3])), g, e))
    out, used = {}, set()
    for d, g, e in sorted(pairs):
        if g not in out and e not in used:
            out[g] = e
            used.add(e)
    return out


def errors(T, Tg, sp):
    e = T[:3, 3] - Tg[:3, 3]
    tl, tl_gt = est.tilt_deg(T, sp["up_axis"]), est.tilt_deg(Tg, sp["up_axis"])
    return dict(t_mm=round(float(np.linalg.norm(e)) * 1000, 2), xy_mm=round(float(np.linalg.norm(e[:2])) * 1000, 2),
                z_mm=round(float(e[2]) * 1000, 2), rot_deg=round(est.sym_rot_err_deg(T[:3, :3], Tg[:3, :3], sp["symmetry"]), 2),
                lying=tl < LYING_MAX_DEG, lying_gt=tl_gt < LYING_MAX_DEG, tilt_deg=round(tl, 1), tilt_gt_deg=round(tl_gt, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None, help="display names of the captures (default: dir basenames)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", default="legacy,foundationpose")
    ap.add_argument("--masks-from", default="", help="reuse OUT/<cap>/masks_* of an earlier run instead of segmenting")
    ap.add_argument("--trans-tol", type=float, default=3.0)
    ap.add_argument("--rot-tol", type=float, default=4.0)
    ap.add_argument("--overlays", type=int, default=1)
    a = ap.parse_args()
    specs, scenes = est.load_specs()
    backends = a.backends.split(",")
    names = a.names or [os.path.basename(os.path.normpath(c)) for c in a.captures]
    seg = None
    if not a.masks_from:
        from perception.segmentation.segmenter import make_segmenter
        seg = make_segmenter("gdino-base+sam2.1-large+siglip")
    results, lines, ok_all = {}, [], True
    worst = {b: {} for b in backends}
    for cap, name in zip(a.captures, names):
        gt = gt_poses(cap)
        objs = [o for o in specs if any(est.key_class(g, specs) == o for g in gt)]
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        if a.masks_from:
            import shutil
            src = os.path.join(a.masks_from, name)
            for d in os.listdir(src):
                if d.startswith("masks_") and not os.path.exists(os.path.join(od, d)):
                    shutil.copytree(os.path.join(src, d), os.path.join(od, d))
        rec = {}
        for b in backends:
            t0 = time.time()
            raw = None
            if b == "legacy":
                Ts = legacy_poses(cap, specs, scenes, objs, seg, od)
            else:
                Ts, raw = generic_poses(cap, specs, scenes, objs, seg, od, b)
                json.dump(raw, open(os.path.join(od, f"{b}.json"), "w"), indent=1, default=float)
                if a.overlays:
                    from perception.pose.overlay import render_capture
                    render_capture(cap, raw, os.path.join(od, b), specs)
            dt = time.time() - t0
            m = match(gt, Ts, specs)
            per = {}
            for g, Tg in gt.items():
                sp = specs[est.key_class(g, specs)]
                if g not in m:
                    per[g] = dict(found=False, pass_=False)
                else:
                    e = errors(Ts[m[g]], Tg, sp)
                    e.update(found=True, est=m[g], pass_=bool(e["t_mm"] <= a.trans_tol and e["rot_deg"] <= a.rot_tol
                                                               and e["lying"] == e["lying_gt"]))
                    if raw is not None:
                        e["score"] = raw[m[g]].get("score")
                    per[g] = e
                cls = est.key_class(g, specs) + ("_lying" if per[g].get("lying_gt") else "")
                w = worst[b].setdefault(cls, dict(t_mm=0.0, rot_deg=0.0, n=0, fail=0))
                w["n"] += 1
                w["fail"] += int(not per[g]["pass_"])
                if per[g]["found"]:
                    w["t_mm"], w["rot_deg"] = max(w["t_mm"], per[g]["t_mm"]), max(w["rot_deg"], per[g]["rot_deg"])
                else:
                    w["missing"] = w.get("missing", 0) + 1
            if b != "legacy":
                ok_all &= all(p["pass_"] for p in per.values())
            rec[b] = dict(objects=per, runtime_s=round(dt, 2), meta=(raw or {}).get("_meta"))
            for g, p in per.items():
                lines.append(f"{name} {b:14s} {g:8s} " + ("MISSING" if not p["found"] else
                             f"{'PASS' if p['pass_'] else 'FAIL'} t {p['t_mm']:6.2f} mm (xy {p['xy_mm']:5.2f} z {p['z_mm']:+6.2f}) "
                             f"rot {p['rot_deg']:6.2f} deg tilt {p['tilt_deg']:5.1f} (gt {p['tilt_gt_deg']:5.1f})"
                             + (f" score {p['score']:.3f}" if p.get("score") is not None else "")))
            lines.append(f"{name} {b}: {dt:.1f} s")
            print("\n".join(lines[-len(per) - 1:]), flush=True)
        results[name] = rec
    table = ["", "worst per object (t mm / rot deg mod symmetry; fails/n): " + " | ".join(backends)]
    for cls in sorted({c for b in backends for c in worst[b]}):
        cells = []
        for b in backends:
            w = worst[b].get(cls)
            cells.append("-" if w is None else f"{w['t_mm']:6.2f} / {w['rot_deg']:6.2f} ({w['fail']}/{w['n']}"
                         + (f", {w['missing']} missing" if w.get("missing") else "") + ")")
        table.append(f"  {cls:12s} " + " | ".join(cells))
    head = (f"POSE_GT {'PASS' if ok_all else 'FAIL'} ({len(results)} captures; generic backend(s) "
            f"{[b for b in backends if b != 'legacy']} within {a.trans_tol} mm / {a.rot_tol} deg mod symmetry, lying correct)")
    summary = [head] + lines + table
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(summary) + "\n")
    json.dump(dict(pass_=ok_all, worst=worst, captures=results), open(os.path.join(a.out, "results.json"), "w"),
              indent=1, default=float)
    print("\n".join(table))
    print(head)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
