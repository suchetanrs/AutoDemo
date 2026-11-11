#!/usr/bin/env python3
"""PASS/FAIL table over table-clean episodes (`./run.sh test-e2e` / `test-full`; stdlib only, host).

  python3 tools/reports/loop_report.py OUT GT_CHECK_RC NAME[,NAME...]   -> stdout table, OUT/summary.json; exit 0 = all PASS

An episode passes when the scorer (sim ground truth, at episode end) passed every check (every object in the bin, ...),
the loop ended "clean", and no object was picked while perception showed something standing on it (cup before plate).
"""
import json
import os
import sys


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def order_check(its):
    """Picks in iteration order vs what perception saw on top of the picked object at that iteration."""
    bad = [f"iter {r['iter']}: {r['object']} picked under {r['seen'][r['object']]['supports']}"
           for r in its if r.get("object") and (r["seen"].get(r["object"], {}).get("supports") or [])]
    stacked = any(v.get("supports") for r in its for v in r.get("seen", {}).values())
    return not bad, bad, stacked


def main():
    out, gt_rc, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    eps, n = [], 0
    for name in names:
        sm, ls = load(f"{out}/{name}/summary.json"), load(f"{out}/{name}/loop/loop_summary.json")
        its = ls.get("iterations", [])
        failed = [c["name"] for c in sm.get("checks", []) if not c["pass"]]
        o_ok, o_notes, stacked = order_check(its)
        ok = bool(sm.get("pass_all")) and ls.get("verdict") == "clean" and o_ok
        n += ok
        picks = [f"{r['object']}: {r['outcome'][:100]} ({r.get('wall_s')} s)" for r in its if r.get("object")]
        eps.append(dict(name=name, ok=ok, scorer_failed=failed, verdict=ls.get("verdict"), order_ok=o_ok,
                        order_notes=o_notes, stacked=stacked, picks=picks, episode_s=sm.get("wall_s"),
                        loop_s=ls.get("wall_s")))
        print(f"{'PASS' if ok else 'FAIL'}  {name}: scorer {len(sm.get('checks', [])) - len(failed)}/"
              f"{len(sm.get('checks', []))}, loop {ls.get('verdict')}, episode {sm.get('wall_s')} s, loop {ls.get('wall_s')} s"
              + (", stacked scene: order ok" if stacked and o_ok else "")
              + (f"\n      FAILED checks: {failed}" if failed else "") + "".join(f"\n      ORDER: {x}" for x in o_notes))
        for p in picks:
            print(f"      {p}")
    print(f"{'PASS' if gt_rc == 0 else 'FAIL'}  task code free of sim GT APIs (gt_check.txt)")
    allok = n == len(names) and gt_rc == 0
    print(f"TABLE_CLEAN_TEST {'PASS' if allok else 'FAIL'} ({n}/{len(names)} episodes)")
    json.dump(dict(episodes=eps, gt_check_rc=gt_rc, pass_all=allok), open(f"{out}/summary.json", "w"), indent=1)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
