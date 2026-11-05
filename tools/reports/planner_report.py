#!/usr/bin/env python3
"""Task P: PASS/FAIL table over `./run.sh test-e2e` / `test-full` episodes (stdlib only, host).

  python3 tools/reports/planner_report.py OUT GT_CHECK_RC NAME[,NAME...]   -> stdout table, OUT/summary.json; exit 0 = all PASS

An episode passes when
  - the task 7 scorer (sim ground truth, scorer only, at episode end) passed every check: every object in the tub,
  - the planner ended with a final message (stop end_turn) and gave up on nothing,
  - order: no pick call targeted an object that the preceding describe_scene showed supporting something, and in
    a scene where the cup stood on the plate, the plate's first pick call comes after the cup's successful pick,
  - no capture of the planner's skill calls has a gt/ dir.
Also checks statically that the mock model imports nothing but json/math (it can only read the messages).
"""
import ast
import glob
import json
import os
import sys

MOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tasks", "planner", "mock_model.py")


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def mock_inputs_ok():
    tree = ast.parse(open(MOCK).read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    return mods <= {"json", "math", "__future__"}, sorted(mods)


def order_check(results):
    """results: transcript skill_results in call order. -> (ok, notes, cup_was_on_plate)."""
    notes, ok, last_scene, cup_on_plate = [], True, None, False
    cup_ok_at, plate_first_at = None, None
    for i, sr in enumerate(results):
        name, r = sr["name"], sr["result"]
        if name == "describe_scene":
            last_scene = {o["name"]: o for o in r.get("objects", [])}
            if "cup" in last_scene and "plate" in (last_scene["cup"].get("on_top_of") or []):
                cup_on_plate = True
            continue
        obj = name[len("pick_"):-len("_place_in_tub")] if name.startswith("pick_") else None
        if obj and last_scene and (last_scene.get(obj, {}).get("supports") or []):
            ok = False
            notes.append(f"call {i + 1} {name} while describe_scene showed {obj} supporting {last_scene[obj]['supports']}")
        if obj == "cup" and r.get("success") and cup_ok_at is None:
            cup_ok_at = i
        if obj == "plate" and plate_first_at is None:
            plate_first_at = i
    if cup_on_plate:
        if plate_first_at is not None and (cup_ok_at is None or plate_first_at < cup_ok_at):
            ok = False
            notes.append("plate picked before the cup was in the tub")
        else:
            notes.append("cup (on the plate) picked before the plate")
    return ok, notes, cup_on_plate


def main():
    out, gt_rc, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    mock_ok, mods = mock_inputs_ok()
    rows, eps = [], []
    for name in names:
        d = os.path.join(out, name)
        sm = load(os.path.join(d, "summary.json"))
        tr = load(os.path.join(d, "planner", "transcript.json"))
        ps = load(os.path.join(d, "planner", "planner_summary.json"))
        spec = load(os.path.join(d, "spec.json"))
        calls = tr.get("calls", [])
        results = tr.get("skill_results", [])
        picks = [c for c in calls if c["name"].startswith("pick_")]
        seen, planner_retries = {}, 0
        for c in picks:
            if c["failure_code"] == "object_blocked":
                continue
            seen[c["name"]] = seen.get(c["name"], 0) + 1
            planner_retries += seen[c["name"]] > 1
        skill_retries = sum(int(c.get("retries") or 0) for c in picks)
        failures = [f"{c['name']}:{c['failure_code']}" for c in calls if c["success"] is False]
        final = tr.get("final_text", "")
        gave_up = "gave up" in final.lower() or "given up" in final.lower() or "stopping" in final.lower()
        o_ok, o_notes, cup_on_plate = order_check(results)
        gt_dirs = glob.glob(os.path.join(d, "planner", "skills", "*", "cap*", "gt"))
        failed = [c["name"] for c in sm.get("checks", []) if not c["pass"]]
        stop = tr.get("stop") or ps.get("stop")
        ok = bool(sm.get("pass_all")) and stop == "end_turn" and not gave_up and o_ok and not gt_dirs
        per = {}
        for c in calls:
            per.setdefault(c["name"], []).append(c["wall_s"])
        model_s = sum(t.get("model_s", 0) for t in tr.get("turns", []))
        seq = [c["name"].replace("_place_in_tub", "") + ("" if c["success"] else f"!{c['failure_code']}") for c in calls]
        e = dict(episode=name, spec=spec, pass_=ok, scorer_pass=sm.get("pass_all"), failed_checks=failed,
                 stop=stop, gave_up=gave_up, turns=len(tr.get("turns", [])), sequence=seq, order_ok=o_ok,
                 order_notes=o_notes, cup_on_plate_seen=cup_on_plate, skill_retries=skill_retries,
                 planner_retries=planner_retries, failures=failures, episode_wall_s=sm.get("wall_s"),
                 planner_wall_s=tr.get("wall_s"), model_s=round(model_s, 3),
                 skill_wall_s={k: dict(n=len(v), mean=round(sum(v) / len(v), 1), total=round(sum(v), 1))
                               for k, v in per.items()},
                 calls=calls, captures_with_gt_dir=gt_dirs, final_text=final)
        eps.append(e)
        rows.append(f"{'PASS' if ok else 'FAIL'}  {name} ({spec.get('layout')}, seed {spec.get('seed') or 'none'}"
                    f"{', ' + spec['gen'] if spec.get('gen') else ''}): scorer "
                    f"{'PASS' if sm.get('pass_all') else 'FAIL'} ({len(sm.get('checks', [])) - len(failed)}/"
                    f"{len(sm.get('checks', []))}), stop {stop}, {e['turns']} turns, episode {sm.get('wall_s')} s, "
                    f"skill retries {skill_retries}, planner retries {planner_retries}, failures {failures or 0}\n"
                    f"      calls: {' -> '.join(seq)}\n"
                    f"      time per call (mean s): " + ", ".join(f"{k.replace('_place_in_tub', '')} {v['mean']} (x{v['n']})"
                                                           for k, v in e["skill_wall_s"].items())
                    + (f"\n      order: {'; '.join(o_notes)}" if o_notes else "")
                    + (f"\n      FAILED checks: {failed}" if failed else ""))
    npass = sum(e["pass_"] for e in eps)
    allok = npass == len(names) and gt_rc == 0 and mock_ok
    rows.append(f"{'PASS' if gt_rc == 0 else 'FAIL'}  planner + skills + loop code free of sim GT APIs (gt_check.txt)")
    rows.append(f"{'PASS' if mock_ok else 'FAIL'}  mock model imports only {mods} (reads nothing but the messages)")
    rows.append(f"PLANNER_TEST {'PASS' if allok else 'FAIL'} ({npass}/{len(names)} episodes)")
    print("\n".join(rows))
    json.dump(dict(pass_all=allok, episodes=eps, gt_check_rc=gt_rc, mock_imports=mods),
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
