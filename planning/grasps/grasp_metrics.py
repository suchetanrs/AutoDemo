"""Quality of a grasps .npz on its object mesh, object + gripper only (no scene, no reachability) -> JSON.

  python3 -m planning.grasps.grasp_metrics --grasps G.npz --model_dir perception/object_models/vial \
      [--regions cone:0:0.0163,body:0.0163:0.1025,cap:0.1025:0.1195] [--axis 0,0,1] \
      [--use_case "left_cap=(region=='cap') & (elev_deg<=75)"] --out metrics.json [--features features.npz]

Per grasp (planning/grasps/geometry.py): jaw width + shift, contact centre on the pads, collisions and penetration depth
at the open jaws (as placed) and closed (jaws centred on the object, 0.5 mm clearance per finger); contact centre height h along --axis (object frame), its --regions label, the approach elevation
(0 = from above along -axis, 90 = side-on, 180 = from below), approach azimuth around the axis, jaw-axis angle to the axis
(90 = jaws closing across it). Summaries for all grasps, the top-100 and score >= 0.5 / 0.9. A --use_case is a numpy
expression over the feature names (score, width, shift_mm, h, region, elev_deg, azim_deg, jaw_axis_deg, pad_dist_mm,
pad_dz_mm, on_pad_frac, section_on_pad_frac, past_tip_mm, open_hit, open_finger_hit, open_base_hit, closed_hit, closed_base_hit, pen_open_mm, pen_closed_mm, valid)
where valid = width within the stroke, no collision at the open jaws, nothing but finger contact at the closed jaws.
"""
import argparse
import json
import math
import os

import numpy as np

from planning.grasps.geometry import GraspGeometry, load_model
from planning.grasps.gripper import ParallelGripper


def features(npz, model_dir, axis=(0, 0, 1), regions=None, collide=True):
    d = np.load(npz, allow_pickle=False)
    T, S = d["T_obj_tcp"].astype(float), d["score"].astype(float)
    mesh, meta, pieces = load_model(model_dir)
    g = ParallelGripper()
    geo = GraspGeometry(g, mesh, pieces)
    up = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    N = len(S)
    F = {k: np.full(N, np.nan) for k in ("width", "shift_mm", "h", "elev_deg", "azim_deg", "jaw_axis_deg", "pad_dist_mm",
                                         "pad_dz_mm", "pad_dy_mm", "on_pad_frac", "section_on_pad_frac", "past_tip_mm",
                                         "pen_open_mm", "pen_closed_mm")}
    for k in ("open_hit", "open_finger_hit", "open_base_hit", "closed_hit", "closed_base_hit"):
        F[k] = np.zeros(N, bool)
    F["score"] = S
    F["region"] = np.array([""] * N, dtype=object)
    centre = np.zeros((N, 3))
    for i, t in enumerate(T):
        j = geo.jaw(t)
        a, x = t[:3, 2], t[:3, 0]
        F["elev_deg"][i] = math.degrees(math.acos(np.clip(a @ -up, -1, 1)))
        F["azim_deg"][i] = math.degrees(math.atan2(a @ e2, a @ e1)) % 360
        F["jaw_axis_deg"][i] = math.degrees(math.acos(min(1.0, abs(x @ up))))
        c_tcp = np.array(j["contact_centre_tcp"]) if j["width"] is not None else g.pad_centre()
        centre[i] = t[:3, :3] @ c_tcp + t[:3, 3]
        F["h"][i] = centre[i] @ up
        if j["width"] is not None:
            F["width"][i], F["shift_mm"][i] = j["width"], 1000 * j["shift"]
            F["pad_dist_mm"][i], F["pad_dz_mm"][i] = 1000 * j["pad_dist"], 1000 * j["pad_dz"]
            F["pad_dy_mm"][i], F["on_pad_frac"][i] = 1000 * j["pad_dy"], j["on_pad_frac"]
            if j["section_on_pad_frac"] is not None:
                F["section_on_pad_frac"][i], F["past_tip_mm"][i] = j["section_on_pad_frac"], 1000 * j["past_tip"]
        if collide:
            hit, pen = geo.collisions(t, g.max_width)
            F["open_hit"][i] = any(hit.values())
            F["open_finger_hit"][i] = any(hit[f] for f in g.fingers)
            F["open_base_hit"][i] = hit[g.base]
            F["pen_open_mm"][i] = 1000 * pen
            if j["width"] is not None:
                hit, pen = geo.collisions(t, min(g.max_width, j["width"] + 0.001), j["shift"])   # centred, 0.5 mm clearance
                F["closed_hit"][i] = any(hit.values())
                F["closed_base_hit"][i] = hit[g.base]
                F["pen_closed_mm"][i] = 1000 * pen
        if regions:
            for name, lo, hi in regions:
                if lo <= F["h"][i] < hi + 1e-9:
                    F["region"][i] = name
                    break
    F["valid"] = (~np.isnan(F["width"])) & (F["width"] <= g.max_width) & ~F["open_hit"] & ~F["closed_hit"]
    return F, centre, T, meta


def stats(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None
    q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100])
    return dict(n=int(len(v)), mean=round(float(v.mean()), 4), min=round(q[0], 4), p5=round(q[1], 4), p25=round(q[2], 4),
                median=round(q[3], 4), p75=round(q[4], 4), p95=round(q[5], 4), max=round(q[6], 4))


def hist(v, edges):
    v = np.asarray(v, float)
    c, _ = np.histogram(v[~np.isnan(v)], bins=edges)
    return {f"{edges[i]:g}-{edges[i + 1]:g}": int(n) for i, n in enumerate(c)}


def distinct(T, pos_tol=0.005, ang_tol_deg=15.0, symmetric=True):
    """Greedy count of grasps that differ by > pos_tol or > ang_tol (180 deg about the approach = the same grasp)."""
    ct = math.cos(math.radians(ang_tol_deg))
    P, Z, X = T[:, :3, 3], T[:, :3, 2], T[:, :3, 0]
    keep = []
    for i in range(len(T)):
        if keep:
            k = np.array(keep)
            c = X[k] @ X[i]
            dup = (np.linalg.norm(P[k] - P[i], axis=1) <= pos_tol) & (Z[k] @ Z[i] >= ct) & \
                  ((np.abs(c) if symmetric else c) >= ct)
            if dup.any():
                continue
        keep.append(i)
    return len(keep)


def summary(F, centre, T, sel, regions, max_width):
    n = int(sel.sum())
    out = dict(n=n)
    if n == 0:
        return out
    f = {k: v[sel] for k, v in F.items()}
    w = f["width"]
    out["score"] = stats(f["score"])
    out["score_hist"] = hist(f["score"], np.round(np.linspace(0, 1, 11), 1))
    out["width_mm"] = stats(1000 * w)
    out["width"] = dict(nan=int(np.isnan(w).sum()), over_stroke=int(np.sum(w > max_width)),
                        within_65_70mm=int(np.sum((w >= 0.065) & (w <= max_width))),
                        frac_within_65_70mm=round(float(np.mean((w >= 0.065) & (w <= max_width))), 4))
    out["shift_mm_abs"] = stats(np.abs(f["shift_mm"]))
    out["pad"] = dict(dist_mm=stats(f["pad_dist_mm"]), dz_mm=stats(f["pad_dz_mm"]), dy_mm=stats(f["pad_dy_mm"]),
                      on_pad_frac=stats(f["on_pad_frac"]), section_on_pad_frac=stats(f["section_on_pad_frac"]),
                      past_tip_mm=stats(f["past_tip_mm"]),
                      frac_section_all_on_pad=round(float(np.nanmean(f["section_on_pad_frac"] >= 0.999)), 4),
                      frac_centre_within_5mm=round(float(np.nanmean(f["pad_dist_mm"] <= 5)), 4),
                      frac_all_contact_on_pad=round(float(np.nanmean(f["on_pad_frac"] >= 0.999)), 4))
    out["collision"] = dict(open_any=int(f["open_hit"].sum()), open_finger=int(f["open_finger_hit"].sum()),
                            open_base=int(f["open_base_hit"].sum()), closed_any=int(f["closed_hit"].sum()),
                            closed_base=int(f["closed_base_hit"].sum()),
                            pen_open_mm=stats(f["pen_open_mm"][f["open_hit"]]),
                            pen_closed_mm=stats(f["pen_closed_mm"][f["closed_hit"]]),
                            valid=int(f["valid"].sum()), frac_valid=round(float(f["valid"].mean()), 4))
    out["coverage"] = dict(
        h_mm=stats(1000 * f["h"]),
        h_hist_10mm=hist(1000 * f["h"], np.arange(math.floor(np.nanmin(1000 * F["h"]) / 10) * 10,
                                                  np.nanmax(1000 * F["h"]) + 10, 10)),
        elev_hist_30deg=hist(f["elev_deg"], np.arange(0, 181, 30)),
        azim_hist_30deg=hist(f["azim_deg"], np.arange(0, 361, 30)),
        azim_bins_covered_of_12=int(np.count_nonzero(np.histogram(f["azim_deg"], bins=np.arange(0, 361, 30))[0])),
        jaw_axis_hist_30deg=hist(f["jaw_axis_deg"], np.arange(0, 91, 15)),
        distinct_5mm_15deg=distinct(T[sel]))
    if regions:
        out["regions"] = {}
        for name, _, _ in regions:
            r = f["region"] == name
            out["regions"][name] = dict(n=int(r.sum()), valid=int((r & f["valid"]).sum()),
                                        best_score=round(float(f["score"][r].max()), 4) if r.any() else None,
                                        azim_bins_covered_of_12=int(np.count_nonzero(np.histogram(
                                            f["azim_deg"][r], bins=np.arange(0, 361, 30))[0])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grasps", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--axis", default="0,0,1", help="object axis for heights / elevation (object frame)")
    ap.add_argument("--regions", default="", help="name:lo:hi,... along --axis [m]")
    ap.add_argument("--use_case", action="append", default=[], help="name=expression (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", default="", help="also save the per-grasp features (.npz)")
    a = ap.parse_args()
    regions = [(r.split(":")[0], float(r.split(":")[1]), float(r.split(":")[2])) for r in a.regions.split(",") if r]
    F, centre, T, meta = features(a.grasps, a.model_dir, [float(v) for v in a.axis.split(",")], regions)
    g_max = ParallelGripper().max_width
    gmeta = json.loads(str(np.load(a.grasps)["meta"])) if "meta" in np.load(a.grasps) else {}
    S = F["score"]
    top = np.zeros(len(S), bool)
    top[np.argsort(-S)[:100]] = True
    out = dict(grasps=os.path.abspath(a.grasps), method=gmeta.get("method"), model_dir=a.model_dir, axis=a.axis,
               regions=regions, max_width_m=g_max,
               all=summary(F, centre, T, np.ones(len(S), bool), regions, g_max),
               top100=summary(F, centre, T, top, regions, g_max),
               score_ge_0p5=summary(F, centre, T, S >= 0.5, regions, g_max),
               score_ge_0p9=summary(F, centre, T, S >= 0.9, regions, g_max),
               use_cases={})
    env = dict(F, np=np)
    for uc in a.use_case:
        name, expr = uc.split("=", 1)
        m = np.asarray(eval(expr, {"__builtins__": {}}, env), bool)
        mv = m & F["valid"]
        i = np.flatnonzero(mv)
        out["use_cases"][name] = dict(
            expr=expr, n=int(m.sum()), n_valid=int(mv.sum()),
            best_score=round(float(S[i].max()), 4) if len(i) else None,
            n_valid_score_ge_0p5=int((mv & (S >= 0.5)).sum()), n_valid_score_ge_0p9=int((mv & (S >= 0.9)).sum()),
            best_rank=int(np.flatnonzero(np.argsort(-S) == i[np.argmax(S[i])])[0]) if len(i) else None,
            width_mm=stats(1000 * F["width"][mv]), pad_dist_mm=stats(F["pad_dist_mm"][mv]),
            pad_dz_mm=stats(F["pad_dz_mm"][mv]), section_on_pad_frac=stats(F["section_on_pad_frac"][mv]),
            azim_bins_covered_of_12=int(np.count_nonzero(np.histogram(F["azim_deg"][mv], bins=np.arange(0, 361, 30))[0])),
            score=stats(S[mv]))
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.features:
        np.savez_compressed(a.features, centre=centre, **{k: (v.astype(str) if v.dtype == object else v) for k, v in F.items()})
    s = out["all"]
    print(f"{s['n']} grasps: valid {s['collision']['valid']} ({s['collision']['frac_valid']:.0%}), "
          f"width median {s['width_mm']['median']} mm, pad dist median {s['pad']['dist_mm']['median']} mm, "
          f"open hits {s['collision']['open_any']}, azim bins {s['coverage']['azim_bins_covered_of_12']}/12")
    for k, v in out["use_cases"].items():
        print(f"  {k}: {v['n']} match, {v['n_valid']} valid, best score {v['best_score']}")


if __name__ == "__main__":
    main()
