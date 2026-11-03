#!/usr/bin/env python3
"""Task 7: PASS/FAIL table over the table-clean-test episodes (stdlib only, runs on the host).

  table_clean_report.py OUT N GT_CHECK_RC  -> stdout table, OUT/summary.json; exit 0 = all PASS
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
    out, n, gt_rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rows, eps = [], []
    for i in range(1, n + 1):
        d = os.path.join(out, f"ep{i}")
        sm, ls = load(os.path.join(d, "summary.json")), load(os.path.join(d, "loop_summary.json"))
        gen = open(os.path.join(d, "gen.log")).read() if os.path.exists(os.path.join(d, "gen.log")) else ""
        gt_dirs = glob.glob(os.path.join(d, "cap*", "gt"))
        ok = bool(sm.get("pass_all")) and ls.get("verdict") == "clean" and not gt_dirs
        failed = [c["name"] for c in sm.get("checks", []) if not c["pass"]]
        t = ls.get("timings", {})
        ep = dict(episode=f"ep{i}", pass_=ok, verdict=ls.get("verdict"), attempts=ls.get("attempts"),
                  retries=ls.get("retries_total"), moveit_fallbacks=ls.get("moveit_fallbacks"),
                  loop_wall_s=ls.get("wall_s"), loop_sim_s=ls.get("sim_s"), episode_wall_s=sm.get("wall_s"),
                  failed_checks=failed, captures_with_gt_dir=gt_dirs, scene=[ln for ln in gen.splitlines()
                                                                           if "jitter" in ln or "yaw" in ln][:4],
                  timings=t, final=sm.get("final"))
        eps.append(ep)
        tm = lambda k: t.get(k, {}).get("mean", "-")  # noqa: E731
        rows.append(f"{'PASS' if ok else 'FAIL'}  ep{i}: verdict {ep['verdict']}, attempts {ep['attempts']}, "
                    f"retries {ep['retries']}, MoveIt fallbacks {ep['moveit_fallbacks']}, loop {ep['loop_wall_s']} s wall"
                    f" / {ep['loop_sim_s']} s sim, episode {ep['episode_wall_s']} s; mean capture {tm('capture_s')} s, "
                    f"perceive {tm('perceive_s')} s (seg {tm('segment_s')}, est {tm('estimate_s')}), grasp+drop plan "
                    f"{tm('grasp_drop_plan_s')} s, attempt {tm('attempt_wall_s')} s"
                    + (f"; FAILED: {failed}" if failed else ""))
    gpu = []
    p = os.path.join(out, "gpu_mem.csv")
    if os.path.exists(p):
        for ln in open(p).read().splitlines()[1:]:
            try:
                gpu.append(int(ln.split(",")[1].split()[0]))
            except (IndexError, ValueError):
                pass
    npass = sum(e["pass_"] for e in eps)
    allok = npass == n and gt_rc == 0
    rows.append(f"{'PASS' if gt_rc == 0 else 'FAIL'}  loop code free of sim GT APIs (gt_check.txt)")
    if gpu:
        rows.append(f"GPU memory (whole GPU, nvidia-smi every 2 s): max {max(gpu)} MiB, samples {len(gpu)}")
    rows.append(f"TABLE_CLEAN_TEST {'PASS' if allok else 'FAIL'} ({npass}/{n} episodes, retries total "
                f"{sum(e['retries'] or 0 for e in eps)})")
    print("\n".join(rows))
    json.dump(dict(pass_all=allok, episodes=eps, gt_check_rc=gt_rc, gpu_max_mib=max(gpu) if gpu else None),
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
