#!/usr/bin/env python3
"""Table clean (T7 / S / N): every table object into the bin with the RIGHT arm, from perception only, from the skills
in execution/skills/.

  loop: perceive_scene -> load_scene -> the first object of ORDER on the table that nothing stands on (the cup before
  the plate it stands on) -> pick_object(right) -> place_object_in_bin(right); a failure -> go_home(right)
  -> perceive again; stop when no object is left on the table (or every one left gave up) ->
  "[loop] LOOP_END {...}" on the status topic (the scorer, tools/table_clean_score.py, waits for it).

  python3 -m execution.table_clean_loop --out DIR [--order cup,bowl,plate]      (MoveIt image: rclpy + planning_interfaces)
Writes OUT/loop_summary.json (every iteration: perception, choices, moves, jaws, outcome) and OUT/perceive_<k>/.
"""
import argparse
import json
import os
import time

import numpy as np

from execution.skills.base import Context, Fail, new_record
from execution.skills.go_home import GoHome
from execution.skills.perceive_scene import PerceiveScene
from execution.skills.pick_object import MAX_OPEN, PickObject
from execution.skills.place_object_in_bin import PlaceObjectInBin
from planning.grasps.candidates import graspable

ARM = "right"                   # only the right arm reaches the bin
OBJECTS = graspable("table")    # pickable = objects.yaml table objects with a grasps file (plate, bowl, cup)
MAX_ATTEMPTS = int(os.environ.get("LOOP_MAX_ATTEMPTS", 3))


class TableClean:
    def __init__(self, out, order):
        self.ctx = c = Context(out, "loop")
        self.pc, self.order = c.pc, order
        self.perceive, self.pick, self.place, self.go_home = PerceiveScene(c), PickObject(c), PlaceObjectInBin(c), GoHome(c)

    def run(self, max_iters=10):
        t0 = time.time()
        self.ctx.wait_start()
        attempts = {o: 0 for o in OBJECTS}
        summary = dict(order=self.order, iterations=[], attempts=attempts, verdict="max iterations")
        try:
            for k in range(1, max_iters + 1):
                res, dt = self.perceive("table", f"perceive_{k}")
                seen = {o: res[o] for o in OBJECTS + ("bin",) if (res.get(o) or {}).get("ok")}
                table = [o for o in self.order if o in seen and seen[o].get("in_bin") is False]
                self.ctx.say(f"iter {k} ({dt} s): " + "; ".join(
                    f"{o} {'IN BIN' if v.get('in_bin') else 'table' if o != 'bin' else ''} "
                    f"{(v['pose']['x'], v['pose']['y'])}" + (f" under {v['supports']}" if v.get("supports") else "")
                    for o, v in seen.items()))
                rec = new_record(iter=k, perceive_s=dt, seen={o: dict(in_bin=v.get("in_bin"), supports=v.get("supports"),
                                                                      pose=v.get("pose")) for o, v in seen.items()})
                summary["iterations"].append(rec)
                if "bin" not in seen:
                    summary["verdict"] = "bin not found"
                    break
                if not table:
                    summary["verdict"] = "clean"
                    break
                todo = [o for o in table if attempts[o] < MAX_ATTEMPTS and not seen[o].get("supports")]
                if not todo:
                    summary["verdict"] = "gave up: " + ", ".join(table)
                    break
                obj = todo[0]
                attempts[obj] += 1
                rec.update(object=obj, attempt=attempts[obj])
                sc = self.pc.load_scene(timeout=30)
                if not sc["ok"] or not {obj, "bin", "table"} <= set(sc["object_ids"]):
                    raise Fail(f"load_scene: {sc['message']} {sc.get('object_ids')}")
                self.ctx.say(f"pick {obj} (attempt {attempts[obj]}/{MAX_ATTEMPTS})")
                t1 = time.time()
                T_bin = np.asarray(seen["bin"]["T_obj"], float)
                try:
                    T = self.pick(ARM, rec, obj, np.asarray(seen[obj]["T_obj"], float), sc["table_z"],
                                  under=[u for u in seen[obj].get("supported_by") or [] if u in sc["object_ids"]],
                                  away_from=T_bin[:2, 3])
                    self.place(ARM, rec, obj, T, T_bin, avoid=[np.asarray(seen[o]["T_obj"])[:2, 3] for o in OBJECTS
                                                               if o in seen and seen[o].get("in_bin")])
                    rec["outcome"] = "released over the bin"
                except Fail as e:
                    rec["outcome"] = str(e)
                    self.go_home(ARM, [obj, "table", "bin"], release=obj, open_width=MAX_OPEN)
                rec["wall_s"] = round(time.time() - t1, 1)
                rec["plan_s"] = round(sum(c["s"] for c in rec["choices"]) + sum(m.get("plan_s", 0) for m in rec["moves"]), 1)
                self.ctx.say(f"{obj}: {rec['outcome']} ({rec['wall_s']} s, planning {rec['plan_s']} s, jaws {rec['jaws']})")
                self.ctx.dump(summary, "loop_summary.json")
        except Fail as e:
            summary["verdict"] = f"error: {e}"
        retries = {o: max(0, a - 1) for o, a in attempts.items()}
        summary.update(retries=retries, wall_s=round(time.time() - t0, 1))
        self.ctx.dump(summary, "loop_summary.json")
        self.ctx.say(f"done: {summary['verdict']} ({summary['wall_s']} s)")
        self.ctx.end(dict(verdict=summary["verdict"], attempts=attempts, retries=retries))
        return summary


def main():
    ap = argparse.ArgumentParser(prog="table_clean_loop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default=os.environ.get("LOOP_ORDER") or "cup,bowl,plate")
    ap.add_argument("--max-iters", type=int, default=10)
    a = ap.parse_args()
    s = TableClean(a.out, a.order.split(",")).run(a.max_iters)
    print(json.dumps(dict(verdict=s["verdict"], attempts=s["attempts"], wall_s=s["wall_s"])), flush=True)
    return 0 if s["verdict"] == "clean" else 1


if __name__ == "__main__":
    os._exit(main())
