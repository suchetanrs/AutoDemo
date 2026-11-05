#!/usr/bin/env python3
"""Task S: PASS/FAIL table over `./run.sh skill-test` episodes (stdlib only, runs on the host).

  tools/reports/skills_report.py OUT N GT_CHECK_RC SKILL_SEQ   -> stdout table, OUT/summary.json; exit 0 = all PASS
An episode passes when every skill call of SKILL_SEQ returned success, the task 7 scorer (sim ground truth,
scorer only) passed every check and no capture of the skills has a gt/ dir.
"""
import glob
import json
import os
import sys


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def main():
    out, n, gt_rc, seq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
    rows, eps = [], []
    for i in range(1, n + 1):
        d = os.path.join(out, f"ep{i}")
        sm = load(os.path.join(d, "summary.json"))
        calls = []
        for k, name in enumerate(seq, 1):
            r = load(os.path.join(d, f"skill_{k}_{name}.json"))
            calls.append(dict(skill=name, success=r.get("success"), failure_code=r.get("failure_code"),
                              message=r.get("message"), attempts=r.get("attempts"), retries=r.get("retries"),
                              postcondition=r.get("postcondition"), wall_s=(r.get("timings") or {}).get("wall_s"),
                              sim_s=(r.get("timings") or {}).get("sim_s")))
        gt_dirs = glob.glob(os.path.join(d, "skills", "*", "cap*", "gt"))
        failed = [c["name"] for c in sm.get("checks", []) if not c["pass"]]
        ok = bool(sm.get("pass_all")) and all(c["success"] is True for c in calls) and not gt_dirs
        gen = open(os.path.join(d, "gen.log")).read() if os.path.exists(os.path.join(d, "gen.log")) else ""
        eps.append(dict(episode=f"ep{i}", pass_=ok, scorer_pass=sm.get("pass_all"), failed_checks=failed, calls=calls,
                        episode_wall_s=sm.get("wall_s"), captures_with_gt_dir=gt_dirs, final=sm.get("final"),
                        scene=[ln for ln in gen.splitlines() if "jitter" in ln or "cup on" in ln][:6]))
        rows.append(f"{'PASS' if ok else 'FAIL'}  ep{i}: scorer {'PASS' if sm.get('pass_all') else 'FAIL'}"
                    f" ({len(sm.get('checks', [])) - len(failed)}/{len(sm.get('checks', []))}), episode {sm.get('wall_s')} s; "
                    + "; ".join(f"{c['skill']} -> {'success' if c['success'] else 'FAILED ' + str(c['failure_code'])}"
                                f" (attempts {c['attempts']}, retries {c['retries']}, {c['wall_s']} s wall / {c['sim_s']} s sim)"
                                for c in calls)
                    + (f"; FAILED checks: {failed}" if failed else ""))
    npass = sum(e["pass_"] for e in eps)
    allok = npass == n and gt_rc == 0
    rows.append(f"{'PASS' if gt_rc == 0 else 'FAIL'}  loop + skills code free of sim GT APIs (gt_check.txt)")
    rows.append(f"SKILL_TEST {'PASS' if allok else 'FAIL'} ({npass}/{n} episodes, skills {','.join(seq)})")
    print("\n".join(rows))
    json.dump(dict(pass_all=allok, episodes=eps, gt_check_rc=gt_rc, skills=seq),
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
