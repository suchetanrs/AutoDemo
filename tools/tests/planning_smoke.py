#!/usr/bin/env python3
"""Smoke test of the planning node's API on a perceived scene (./run.sh planning-smoke [LAYOUT]; perception has run).
Pure client (planning/client.py, no MoveIt): load the scene from perception, choose a left grasp for one object of
class --object from its committed grasps (planning/grasps/candidates.py, rule --rule as JSON), open to the grasp
width + 1 cm, free move to the pre-grasp, straight approach to the grasp and back (jaws open), home, open / close both
grippers. -> OUT/smoke.json; exit 0 = PASS.

  python3 -m tools.tests.planning_smoke --out /demo/output/planning_smoke/vials3
"""
import argparse
import json
import os
import re
import time

from planning.client import PlannerClient
from planning.grasps.candidates import candidates

# a cap grasp from above-front (the rule is the caller's data; this one = the vial task's left cap rule)
DEFAULT_RULE = dict(z=(0.105, 0.117), jaw_deg=70, elev_deg=(30, 60), heading_max=60, reach_elev=45, twins=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--object", default="vial")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--rule", default=json.dumps(DEFAULT_RULE))
    a = ap.parse_args()
    t0 = time.time()
    checks = []

    def check(name, ok, value):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}", flush=True)
        checks.append(dict(name=name, ok=bool(ok), value=value))
        return ok

    pc = PlannerClient(wait=180)
    sc = pc.load_scene(timeout=30)
    check("load_scene", sc["ok"] and sc["object_ids"], f"{sc['message']}: {sc['object_ids']} table_z {sc['table_z']:.4f}")
    objs = sorted(o for o in sc["object_ids"] if re.fullmatch(rf"{a.object}(_\d+)?", o))
    if check(f"a perceived {a.object}", bool(objs), objs):
        oid = objs[0]
        T = pc.object_pose(oid)["T"]
        rule = json.loads(a.rule)
        rule = {k: tuple(v) if isinstance(v, list) else v for k, v in rule.items()}
        cands = list(candidates(a.object, T, rule, arm=a.arm))
        check(f"{oid}: grasp candidates (candidates.py)", bool(cands), len(cands))
        t = time.time()
        g = pc.choose_grasp(a.arm, oid, cands, check_approach=True)
        check(f"{oid}: choose_grasp ({a.arm})", g["ok"], f"{g['message']} in {time.time() - t:.1f} s")
        if g["ok"]:
            w = pc.open(a.arm, min(g["width"] + 0.01, 0.1))
            check(f"{a.arm} open to the grasp width + 1 cm", w is not None and abs(w - g["width"] - 0.01) < 0.005,
                  f"{(w or 0) * 1000:.1f} mm")
            for label, r in ((f"{a.arm} to the pre-grasp (free, pose goal)", lambda: pc.move_ee(a.arm, g["pre_grasp"])),
                             (f"{a.arm} straight approach to the grasp (open)", lambda: pc.move_ee(
                                 a.arm, g["grasp"], linear=True, touch=[oid])),
                             (f"{a.arm} straight back to the pre-grasp", lambda: pc.move_ee(
                                 a.arm, g["pre_grasp"], linear=True, speed="retreat", touch=[oid]))):
                r = r()
                check(label, r["ok"] and r["executed"] and r["final_joint_error"] < 0.05 and r["executed_collisions"] == 0,
                      f"{r['message']}, err {r.get('final_joint_error', -1):.4f} rad, "
                      f"{r.get('executed_collisions')} colliding of {r.get('executed_states')}")
            r = pc.home(a.arm)
            check(f"{a.arm} back home", r["ok"] and r["executed"] and r["executed_collisions"] == 0, r["message"])
    for arm in ("left", "right"):
        wo, wc = pc.open(arm, 0.05), pc.close(arm)
        check(f"{arm} gripper open 5 cm / close", wo is not None and wc is not None and abs(wo - 0.05) < 0.005
              and wc < 0.005, f"{(wo or 0) * 1000:.1f} / {(wc or 0) * 1000:.1f} mm")
    ok = all(c["ok"] for c in checks)
    print(f"SMOKE {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)}, {time.time() - t0:.0f} s)",
          flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "smoke.json"), "w") as f:
        json.dump(dict(ok=ok, checks=checks), f, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    os._exit(main())
