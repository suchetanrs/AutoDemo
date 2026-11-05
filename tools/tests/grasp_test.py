"""Task 6 test: segment captures (task 5 segmenter), estimate grasps / the bin drop point from
perception only (grasp_pose.py), then score against ground truth.

  python -m tools.tests.grasp_test --captures DIR [DIR ...] --out OUT [--model M] [--masks-from OUT5]

Scorer only: <capture>/gt/object_poses.json (sim object poses at the capture stamp). Ground truth
grasp = task 4's grasp (same label as the estimate's chosen grasp) computed from the GT pose; for
the symmetric bowl, the front grasp facing world -x from the GT centre; drop point = bin opening
centre at rim height from the GT pose. PASS: every object in every capture within
--pos-tol (2.5 cm) and --ang-tol (15 deg) for grasps, --drop-tol (3 cm) for the drop point.
Writes OUT/<cap>/{masks/, grasps.json, *_grasp.png, topdown_cloud.png}, OUT/results.json, OUT/summary.txt.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from perception.pose.grasp_pose import (OBJECTS, estimate_all, grasp_rot_err_deg, model, pose_matrix, q2R, world_grasps, wrap,
                         yaw_of)
from perception.pose.grasp_render import render_all


def gt_poses(capture):
    js = json.load(open(os.path.join(capture, "gt", "object_poses.json")))
    return {n: pose_matrix(p[:3], q2R(*p[3:7])) for n, p in js["poses"].items()}


def score(obj, r, T_gt):
    """Errors of one estimate vs ground truth."""
    T = np.array(r["T_obj"])
    d = dict(pos_err_xy_cm=round(float(np.linalg.norm(T[:2, 3] - T_gt[:2, 3])) * 100, 3),
             pos_err_z_cm=round(float(T[2, 3] - T_gt[2, 3]) * 100, 3))
    dyaw = math.degrees(wrap(yaw_of(T[:3, :3]) - yaw_of(T_gt[:3, :3])))
    if obj == "plate":
        d["yaw_err_deg"] = round(abs(dyaw), 2)
    elif obj == "bin":                  # 180-deg symmetric box (the drop point does not care)
        d["yaw_err_deg"] = round(abs(math.degrees(wrap(2 * math.radians(dyaw)))) / 2, 2)
    else:
        d["yaw_err_deg"] = None         # bowl: rotationally symmetric
    if obj == "bin":
        dp_gt = T_gt @ np.array([0, 0, model("bin").meta["rim_height"], 1.0])
        e = np.array(r["drop_point"]) - dp_gt[:3]
        d.update(drop_gt=dp_gt[:3].round(4).tolist(), drop_err_cm=round(float(np.linalg.norm(e)) * 100, 3),
                 drop_err_xy_cm=round(float(np.linalg.norm(e[:2])) * 100, 3))
    else:
        lab = r["grasp"]["label"]
        G = dict((g[0], g[1]) for g in world_grasps(obj, T_gt))
        Tg, Tgt = np.array(r["grasp"]["T"]), G[lab]
        tip, tip_gt = Tg[:3, 3] + Tg[:3, 2] * 0.018, Tgt[:3, 3] + Tgt[:3, 2] * 0.018
        d.update(grasp_label=lab, grasp_gt=Tgt[:3, 3].round(4).tolist(),
                 grasp_pos_err_cm=round(float(np.linalg.norm(Tg[:3, 3] - Tgt[:3, 3])) * 100, 3),
                 grasp_tip_err_cm=round(float(np.linalg.norm(tip - tip_gt)) * 100, 3),
                 grasp_ang_err_deg=round(grasp_rot_err_deg(Tg[:3, :3], Tgt[:3, :3]), 2),
                 reachable=r["grasp"].get("reachable"))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gdino-base+sam2.1-large+siglip")
    ap.add_argument("--masks-from", default="", help="reuse masks OUT5/<cap>/<cam>/<obj>_mask.png instead of segmenting")
    ap.add_argument("--pos-tol", type=float, default=2.5)
    ap.add_argument("--ang-tol", type=float, default=15.0)
    ap.add_argument("--drop-tol", type=float, default=3.0)
    ap.add_argument("--depth-noise", type=float, default=0.0,
                    help="robustness probe: Gaussian depth noise [m] at 0.8 m, growing with z^2 (Orbbec-like)")
    a = ap.parse_args()
    if a.depth_noise > 0:
        from perception.pose import grasp_pose
        load, rng = grasp_pose.load_cam, np.random.default_rng(0)

        def noisy(capture, cam):
            c = load(capture, cam)
            d = c["depth"]
            m = d > 0
            d[m] += rng.normal(0, a.depth_noise, m.sum()) * (d[m] / 0.8) ** 2
            return c
        grasp_pose.load_cam = noisy
    os.makedirs(a.out, exist_ok=True)
    seg = None
    if not a.masks_from:
        from perception.capture_io import segment_capture
        from perception.segmentation.segmenter import make_segmenter
        t0 = time.time()
        seg = make_segmenter(a.model)
        print(f"segmenter {a.model} loaded in {time.time() - t0:.1f} s", flush=True)
    results, lines, ok_all = {}, [], True
    for cap in a.captures:
        name = os.path.basename(os.path.normpath(cap))
        od = os.path.join(a.out, name)
        if seg is not None:
            t0 = time.time()
            segment_capture(seg, cap, os.path.join(od, "masks"))
            t_seg = time.time() - t0
            masks = os.path.join(od, "masks")
        else:
            masks, t_seg = os.path.join(a.masks_from, name), 0.0
        res, sc = estimate_all(cap, masks)
        gt = gt_poses(cap)
        render_all(sc, res, od, gt)
        json.dump(res, open(os.path.join(od, "grasps.json"), "w"), indent=1)
        rec = {"segment_s": round(t_seg, 2), "estimate_s": res["_meta"]["total_s"], "objects": {}}
        for obj in [o for o in OBJECTS if o in gt]:      # objects in this world (the cup is optional)
            r = res[obj]
            if not r["ok"]:
                rec["objects"][obj] = dict(pass_=False, error=r.get("error"))
                ok_all = False
                lines.append(f"{name} {obj}: FAIL {r.get('error')}")
                continue
            s = score(obj, r, gt[obj])
            T_gt = gt[obj]
            s["gt_pose"] = dict(x=round(T_gt[0, 3], 4), y=round(T_gt[1, 3], 4),
                                yaw_deg=round(math.degrees(yaw_of(T_gt[:3, :3])), 2))
            s["est_pose"] = r["pose"]
            s["confidence"] = r["confidence"]
            s["views"] = r["views"]
            if obj == "bin":
                p = s["drop_err_cm"] <= a.drop_tol
                txt = f"drop {s['drop_err_cm']:.2f} cm"
            else:
                p = s["grasp_pos_err_cm"] <= a.pos_tol and s["grasp_ang_err_deg"] <= a.ang_tol
                txt = (f"grasp {s['grasp_label']} {s['grasp_pos_err_cm']:.2f} cm {s['grasp_ang_err_deg']:.2f} deg "
                       f"(tips {s['grasp_tip_err_cm']:.2f} cm), reachable {s['reachable']}")
            s["pass"] = bool(p)
            ok_all &= p
            rec["objects"][obj] = s
            yaw = "-" if s["yaw_err_deg"] is None else f"{s['yaw_err_deg']:.2f}"
            lines.append(f"{name} {obj}: {'PASS' if p else 'FAIL'} {txt}; pose err xy {s['pos_err_xy_cm']:.2f} cm "
                         f"yaw {yaw} deg (gt yaw {s['gt_pose']['yaw_deg']:.1f}); conf {r['confidence']:.2f}; "
                         f"views {','.join(v.split(':')[0] for v in r['views'])}")
        lines.append(f"{name}: segment {t_seg:.1f} s, estimate {res['_meta']['total_s']:.1f} s")
        results[name] = rec
        print("\n".join(lines[-4:]), flush=True)
    worst = {}
    for rec in results.values():
        for obj, s in rec["objects"].items():
            k = "drop_err_cm" if obj == "bin" else "grasp_pos_err_cm"
            w = worst.setdefault(obj, {})
            for kk in (k, "grasp_ang_err_deg", "pos_err_xy_cm", "yaw_err_deg"):
                if s.get(kk) is not None:
                    w[kk] = max(w.get(kk, 0), s[kk])
    summary = [f"T6 grasp test: {'PASS' if ok_all else 'FAIL'} ({len(results)} captures; tol grasp {a.pos_tol} cm / "
               f"{a.ang_tol} deg, drop {a.drop_tol} cm)"] + lines + ["worst: " + json.dumps(worst)]
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(summary) + "\n")
    json.dump(dict(pass_=ok_all, worst=worst, captures=results), open(os.path.join(a.out, "results.json"), "w"),
              indent=1)
    print(summary[0])
    print(summary[-1])
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
