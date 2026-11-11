"""Offline check of the agent loop + mock planner against a fake skill executor (host, no sim, stdlib only):
    python3 -m tools.tests.test_mock       (from the repo root)
The fake executor plays a tiny world (objects with location / supports) and answers in the skills' result
format; pick outcomes can be scripted per call to exercise retries, give-up and object_blocked. The tool list is
the planner's old tool names (the skill registry is gone; the planner itself is not wired to execution/skills/).
"""
import json
import sys

from tasks.planner.agent import run_agent
from tasks.planner.mock_model import MockPlannerModel

SIZES = {"plate": [0.25, 0.2, 0.022], "bowl": [0.218, 0.218, 0.085], "cup": [0.09, 0.09, 0.095]}
TOOLS = [dict(name=n, description=n, input_schema={"type": "object", "properties": {}}) for n in (
    "describe_scene", "pick_plate_place_in_tub", "pick_bowl_place_in_tub", "pick_cup_place_in_tub",
    "pick_vial_place_in_dish", "go_home")]
POSES = {"plate": (0.27, -0.16), "bowl": (0.32, 0.12), "cup": (0.23, -0.19), "bin": (0.55, -0.5)}


class FakeWorld:
    def __init__(self, objs, on=None, script=None, hide_relation=False):
        self.loc = {o: "table" for o in objs}
        self.on = dict(on or {})                # top -> bottom
        self.script = {k: list(v) for k, v in (script or {}).items()}     # skill -> outcomes ("ok" | failure code)
        self.hide_relation = hide_relation

    def describe(self):
        objs = []
        for o in ("plate", "bowl", "cup"):
            if o not in self.loc:
                objs.append(dict(name=o, detected=False))
                continue
            sup = [t for t, b in self.on.items() if b == o and self.loc[t] == "table"]
            top = [self.on[o]] if o in self.on and self.loc[o] == "table" else []
            if self.hide_relation:
                sup, top = [], []
            objs.append(dict(name=o, detected=True, pose=dict(x=POSES[o][0], y=POSES[o][1], z=0, yaw_deg=0),
                             size_m=SIZES[o], location=self.loc[o], on_top_of=top, supports=sup,
                             pickable_now=self.loc[o] == "table" and not sup))
        objs.append(dict(name="bin", detected=True, pose=dict(x=0.55, y=-0.5, z=0, yaw_deg=0), location="table"))
        return dict(success=True, failure_code=None, objects=objs, relations=[], message="")

    def __call__(self, name, inp):
        if name == "describe_scene":
            return dict(self.describe(), skill=name)
        o = name[len("pick_"):-len("_place_in_tub")]
        if self.loc.get(o) != "table":
            return dict(skill=name, success=True, failure_code=None, attempts=0, retries=0, message="already in the tub")
        sup = [t for t, b in self.on.items() if b == o and self.loc[t] == "table"]
        if sup:
            return dict(skill=name, success=False, failure_code="object_blocked", attempts=0, retries=0,
                        blocked_by=sup, message=f"{sup} on top")
        out = (self.script.get(name) or ["ok"]).pop(0) if self.script.get(name) else "ok"
        if out == "ok":
            self.loc[o] = "bin"
            return dict(skill=name, success=True, failure_code=None, attempts=1, retries=0, message="in the tub")
        return dict(skill=name, success=False, failure_code=out, attempts=3, retries=2, message=out)


class FakeVials:
    """Task D: tubes in rack slots, dishes free / occupied; script: per tube outcomes ("ok" | failure code)."""
    def __init__(self, slots, dishes=("dish_far", "dish_near_left", "dish_near_right"), script=None):
        self.where = {f"vial_{s}": s for s in slots}
        self.free = list(dishes)
        self.script = {k: list(v) for k, v in (script or {}).items()}

    def describe(self):
        todo = [v for v, w in self.where.items() if w.startswith("rack")]
        return dict(success=True, failure_code=None, objects=[], relations=[], vials_to_place=todo,
                    free_dishes=list(self.free), message="")

    def __call__(self, name, inp):
        if name == "describe_scene":
            return dict(self.describe(), skill=name)
        v = inp["vial"]
        if v == "next":
            v = next(t for t, w in self.where.items() if w.startswith("rack"))
        out = self.script.get(v, ["ok"]).pop(0) if self.script.get(v) else "ok"
        if out == "ok" and self.free:
            self.where[v] = self.free.pop(0)
            return dict(skill=name, success=True, failure_code=None, attempts=1, message="in the dish")
        return dict(skill=name, success=False, failure_code=out, attempts=2, message=out)


def run(world):
    s = run_agent(MockPlannerModel(), TOOLS, world, log=lambda *_: None)
    return s, [c["name"].replace("_place_in_tub", "").replace("describe_scene", "D") for c in s["calls"]]


def main():
    cases = []

    def case(name, world, want_seq, want_left=()):
        s, seq = run(world)
        left = sorted(o for o, l in world.loc.items() if l == "table")
        ok = seq == want_seq and s["stop"] == "end_turn" and left == sorted(want_left)
        cases.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {' '.join(seq)} | stop {s['stop']} | left {left} | {s['turns']} turns"
              + ("" if ok else f"\n      want {' '.join(want_seq)} left {list(want_left)}\n      final: {s['final_text']}"))

    case("nominal (bowl smaller than plate)", FakeWorld(["plate", "bowl"]),
         ["D", "pick_bowl", "D", "pick_plate", "D"])
    case("cup on plate: cup first, supporter plate last", FakeWorld(["plate", "bowl", "cup"], on={"cup": "plate"}),
         ["D", "pick_cup", "D", "pick_bowl", "D", "pick_plate", "D"])
    case("cup alone: smallest first", FakeWorld(["plate", "bowl", "cup"]),
         ["D", "pick_cup", "D", "pick_bowl", "D", "pick_plate", "D"])
    case("one failure then success (planner retry)", FakeWorld(["plate", "bowl"], script={"pick_bowl_place_in_tub": ["grasp_failed"]}),
         ["D", "pick_bowl", "D", "pick_bowl", "D", "pick_plate", "D"])
    case("two failures: give up on the bowl, still clear the plate",
         FakeWorld(["plate", "bowl"], script={"pick_bowl_place_in_tub": ["no_feasible_grasp", "no_feasible_grasp"]}),
         ["D", "pick_bowl", "D", "pick_bowl", "D", "pick_plate", "D"], want_left=["bowl"])
    case("relation missed by perception, cup still first (smaller)",
         FakeWorld(["plate", "cup"], on={"cup": "plate"}, hide_relation=True),
         ["D", "pick_cup", "D", "pick_plate", "D"])
    w = FakeWorld(["plate", "cup"], on={"cup": "plate"}, hide_relation=True)
    SIZES_BAK = dict(SIZES)
    SIZES["cup"] = [0.5, 0.5, 0.1]          # cup now "bigger": plate is tried first, gets object_blocked
    case("object_blocked on the first pick -> pick blocked_by next", w,
         ["D", "pick_plate", "D", "pick_cup", "D", "pick_plate", "D"])
    SIZES.update(SIZES_BAK)
    case("cup on plate, cup fails twice: plate stays blocked, planner stops and reports",
         FakeWorld(["plate", "bowl", "cup"], on={"cup": "plate"},
                   script={"pick_cup_place_in_tub": ["grasp_failed", "grasp_failed"]}),
         ["D", "pick_cup", "D", "pick_cup", "D", "pick_bowl", "D"], want_left=["cup", "plate"])
    def vcase(name, world, want_seq, want_left=()):
        s, seq = run(world)
        seq = [x.replace("pick_vial_place_in_dish", "V") for x in seq]
        left = sorted(v for v, w in world.where.items() if w.startswith("rack"))
        ok = seq == want_seq and s["stop"] == "end_turn" and left == sorted(want_left)
        cases.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {' '.join(seq)} | stop {s['stop']} | left {left}"
              + ("" if ok else f"\n      want {' '.join(want_seq)} left {list(want_left)}\n      final: {s['final_text']}"))
    vcase("vials: 3 tubes, 3 dishes", FakeVials(["rack_far_left", "rack_near_left", "rack_far_right"]),
          ["D", "V", "D", "V", "D", "V", "D"])
    vcase("vials: one failure then success; two failures in a row stop the planner",
          FakeVials(["rack_far_left", "rack_near_left"], script={"vial_rack_far_left": ["grasp_failed"],
                                                                 "vial_rack_near_left": ["no_motion_plan"] * 2}),
          ["D", "V", "D", "V", "D", "V", "D", "V", "D"], want_left=["vial_rack_near_left"])
    # perceive-only (planner --perceive-only): describe_scene is the only tool -> one call, then the final report
    for name, world in (("table", FakeWorld(["plate", "bowl", "cup"], on={"cup": "plate"})),
                        ("vials", FakeVials(["rack_far_left", "rack_near_left"]))):
        s = run_agent(MockPlannerModel(), [t for t in TOOLS if t["name"] == "describe_scene"], world,
                      log=lambda *_: None)
        seq = [c["name"] for c in s["calls"]]
        ok = seq == ["describe_scene"] and s["stop"] == "end_turn" and s["final_text"].startswith("Perceive-only")
        cases.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  perceive-only {name}: {' '.join(seq)} | stop {s['stop']}"
              + ("" if ok else f"\n      final: {s['final_text']}"))
    print(f"PLANNER_MOCK_TEST {'PASS' if all(cases) else 'FAIL'} ({sum(cases)}/{len(cases)})")
    return 0 if all(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
