#!/usr/bin/env python3
"""Vial task (D / V2 / RR / S2): every tube from the rack into a free dish, LYING FLAT, from the skills in
execution/skills/: the LEFT arm picks a tube by the cap, hands it to the RIGHT arm, which lays it on a dish.

  perceive_scene -> load_scene -> per tube (nearest the left arm first):
    pick_vial_from_rack(left) -> transfer_vial_to_other_arm() -> place_vial_in_tray(right, free dishes nearest the
    right arm first); a failure -> go_home(both), stop
  -> perceive again: verify (tubes lying in the dishes used; a miss -> a second look with both hands open, the
     closed fingers hide part of the tray from the wrist cams) and one more round (scene reloaded, the tubes laid down
     kept as boxes) for tubes still in the rack that the first call missed -> "[loop] LOOP_END {...}" on the status topic.

  python3 -m execution.vial_task --out DIR [--max-tubes N] [--plan-only]      (MoveIt image: rclpy + planning_interfaces)
"""
import argparse
import json
import os
import time

import numpy as np

from execution.skills.base import Context, Fail, new_record
from execution.skills.go_home import GoHome
from execution.skills.perceive_scene import PerceiveScene
from execution.skills.pick_vial_from_rack import PickVialFromRack
from execution.skills.place_vial_in_tray import PlaceVialInTray
from execution.skills.transfer_vial_to_other_arm import BASE, TransferVialToOtherArm
from execution.skills.vial_common import OPEN_W, VIAL

PICK_ARM = "left"       # picks from the rack; the other arm places
ROUNDS = 2              # perceive -> tubes, again for tubes a perception call missed (each call also verifies)


class VialTask:
    def __init__(self, out):
        self.ctx = c = Context(out, "vials")
        self.pc, self.support = c.pc, []
        self.perceive_scene, self.go_home = PerceiveScene(c), GoHome(c)
        self.pick, self.transfer, self.place = PickVialFromRack(c), TransferVialToOtherArm(c), PlaceVialInTray(c)

    def perceive(self, tag):
        res, dt = self.perceive_scene("vials", tag)
        self.ctx.say(f"perceived ({dt} s): " + "; ".join(f"{v['name']} {v['location']}" for v in res["vials"])
                     + f" | free dishes {[d['name'] for d in res['dishes'] if not d['occupied']]}"
                     + f" | rack {'ok' if res['rack'].get('ok') else 'MISSING'}")
        return res, dt

    def tubes(self, summary, res, used, placed, max_tubes, plan_only, rack_only):
        """One round: load the scene from the last perception call, every tube still in the rack (nearest the pick
        arm first) into a free dish (nearest the place arm first); stops at the first failure. rack_only (a later
        round): only tubes seen in the rack, the scene objects kept (+ the new detections)."""
        sc = self.pc.load_scene(timeout=30, keep_existing=rack_only)
        if not sc["ok"]:
            raise Fail(f"load_scene: {sc['message']}")
        ids = {o: self.pc.object_pose(o)["T"] for o in sc["object_ids"]}

        def scene_id(T):        # perception names (vial_<slot>, dish_<n>) -> scene ids (detection ids): same pose
            T = np.asarray(T, float)
            o = min(ids, key=lambda o: np.linalg.norm(ids[o][:3, 3] - T[:3, 3]))
            return o if np.linalg.norm(ids[o][:3, 3] - T[:3, 3]) < 0.005 else None
        tubes = sorted((v for v in res["vials"] if v["location"] in (("rack",) if rack_only else ("rack", "table"))
                        and scene_id(v["T_obj"])),
                       key=lambda v: np.linalg.norm(np.asarray(v["T_obj"])[:2, 3] - BASE[PICK_ARM]))
        dishes = [dict(name=d["name"], id=scene_id(d["T_obj"]), T=np.asarray(d["T_obj"], float)) for d in res["dishes"]
                  if not d["occupied"] and scene_id(d["T_obj"])
                  and all(np.linalg.norm(np.asarray(d["T_obj"])[:2, 3] - u) > 0.03 for u in used)]
        rack = scene_id(res["rack"]["T_obj"]) if res["rack"].get("ok") else None
        tray = res.get("tray") or {}
        self.support = [o for o in [scene_id(tray["T_obj"]) if tray.get("ok") else None] if o]   # the dishes stand on it
        summary.setdefault("load_scene", []).append(sc["message"])
        summary.setdefault("tubes_seen", []).append([v["name"] for v in tubes])
        summary.setdefault("free_dishes", []).append([d["name"] for d in dishes])
        for v in tubes[:max_tubes or None]:
            rec = new_record(vial=v["name"], id=scene_id(v["T_obj"]))
            summary["tubes"].append(rec)
            t1 = time.time()
            try:
                if not dishes:
                    raise Fail("no free dish")
                T_v = np.asarray(v["T_obj"], float)
                if plan_only:
                    g = self.pick.choose(rec, "cap grasp", PICK_ARM, rec["id"], self.pick.cap_grasps(PICK_ARM, T_v),
                                         check_approach=True)
                    rec["outcome"] = "planned (plan only)" if g["ok"] else f"no motion plan: {g['message'][:200]}"
                    continue
                w, T = self.pick(PICK_ARM, rec, rec["id"], T_v, rack)
                arm, T = self.transfer(rec, rec["id"], w, T)
                dishes.sort(key=lambda d: np.linalg.norm(d["T"][:2, 3] - BASE[arm]))
                d = self.place(arm, rec, rec["id"], T, dishes, self.support)
                dishes.remove(d)
                used.append(d["T"][:2, 3])
                placed.append(rec["id"])
                rec.update(outcome="released in the dish", dish=d["name"])
            except Fail as e:
                rec["outcome"] = str(e)
                self.go_home("both", [rec["id"]] + [d["id"] for d in dishes] + ([rack] if rack else []) + self.support,
                             release=rec["id"], open_width=OPEN_W)
            rec["wall_s"] = round(time.time() - t1, 1)
            rec["plan_s"] = round(sum(c["s"] for c in rec["choices"]) + sum(m["plan_s"] for m in rec["moves"]), 1)
            self.ctx.say(f"{rec['vial']}: {rec['outcome']} ({rec['wall_s']} s, planning {rec['plan_s']} s, "
                         f"fit {rec['fit']}, jaws {rec['jaws']})")
            self.ctx.dump(summary, "vial_summary.json")
            if rec["outcome"] != "released in the dish":
                break

    def stash(self, placed):
        """The tubes laid down so far -> boxes in the scene (a new scene may reuse their detection ids)."""
        for i, oid in enumerate(placed):
            o = self.pc.object_pose(oid)
            if o.get("ok") and o.get("T") is not None:
                T = np.array(o["T"], float)
                T[:3, 3] += T[:3, 2] * VIAL["length"] / 2
                self.pc.remove(oid)
                self.pc.add_box(f"laid_tube_{i}", T, (2 * VIAL["cap_radius"], 2 * VIAL["cap_radius"], VIAL["length"]))
        placed.clear()

    @staticmethod
    def lying_in(res, names, used):
        """Dishes (names, positions used) with a lying tube: perception's dish, or the tube centre within 5 cm of a
        used dish (perception misses a dish now and then, and names dishes positionally then)."""
        lying = [v for v in res["vials"] if v.get("lying")]
        c = [np.asarray(v["T_obj"])[:2, 3] + np.asarray(v["T_obj"])[:2, 2] * VIAL["length"] / 2 for v in lying]
        return ({v["dish"] for v in lying if v["dish"]}
                | {n for n, u in zip(names, used) if any(np.linalg.norm(x - u) < 0.05 for x in c)})

    def run(self, max_tubes=0, plan_only=False):
        t0 = time.time()
        self.ctx.wait_start()
        summary = dict(tubes=[], verified=None, rounds=0)
        used, placed = [], []           # dish positions used (perception does not always see a lying tube), tube ids
        try:
            for rnd in range(ROUNDS + 1):
                names = [r["dish"] for r in summary["tubes"] if r.get("dish")]
                if rnd and (plan_only or not names):
                    break
                res, dt = self.perceive("perceive" if rnd == 0 else "verify" if rnd == 1 else f"verify_{rnd}")
                summary.setdefault("perceive_s", dt)
                if rnd:         # verify: a tube lying in every dish used
                    seen = self.lying_in(res, names, used)
                    if not all(d in seen for d in names):       # closed fingers hide part of the tray from the wrist
                        for a in ("left", "right"):             # cams: look again with the hands open
                            self.pc.open(a)
                        r2, _ = self.perceive(f"verify_{rnd}_open")
                        seen |= self.lying_in(r2, names, used)
                        for a in ("left", "right"):
                            self.pc.close(a)
                    summary["verified"] = all(d in seen for d in names)
                    summary["verify"] = dict(placed=names, lying_tubes_seen_in=sorted(seen))
                failed = any(not r["outcome"].startswith("released") for r in summary["tubes"])
                if rnd == ROUNDS or failed or rnd and not any(v["location"] == "rack" for v in res["vials"]):
                    break
                if rnd:         # tubes the last call missed: a new scene, the tubes laid down so far kept as boxes
                    self.stash(placed)
                summary["rounds"] = rnd + 1
                self.tubes(summary, res, used, placed, max_tubes, plan_only, rack_only=bool(rnd))
        except Fail as e:
            summary["error"] = str(e)
        ok = bool(summary["tubes"]) and all(r["outcome"].startswith(("released", "planned")) for r in summary["tubes"])
        summary.update(outcome="all tubes released in dishes" if ok else (summary.get("error") or next(
            (r["outcome"] for r in summary["tubes"] if not r["outcome"].startswith(("released", "planned"))), "no tube")),
            ok=ok, wall_s=round(time.time() - t0, 1))
        self.ctx.dump(summary, "vial_summary.json")
        self.ctx.say(f"done: {summary['outcome']}, verified {summary['verified']} ({summary['wall_s']} s)")
        self.ctx.end(dict(verdict=summary["outcome"], ok=ok, verified=summary["verified"]))
        return summary


def main():
    ap = argparse.ArgumentParser(prog="vial_task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tubes", type=int, default=0, help="0 = every tube in the rack")
    ap.add_argument("--plan-only", action="store_true", help="perceive, load the scene, choose cap grasps; no motion")
    a = ap.parse_args()
    s = VialTask(a.out).run(a.max_tubes, a.plan_only)
    print(json.dumps(dict(outcome=s["outcome"], ok=s["ok"], verified=s["verified"], wall_s=s["wall_s"])), flush=True)
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    os._exit(main())
