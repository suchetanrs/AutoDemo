"""Unit check of the skill registry (no sim, no ROS; runs on the host):

  python3 -m tools.tests.test_registry     (from the repo root)   -> PASS/FAIL lines, exit 0 = all pass

Checks: the expected skills are listed; every parameter / result schema is valid (own checker, and the
jsonschema package's draft-07 meta-schema when installed); LLM tool definitions are well formed; call()
dispatches by name, validates and defaults arguments, maps task-7 loop summaries to results (success,
not_detected, object_blocked, grasp_failed, drop_failed, ...) whose fields match the result schemas, and
turns unknown names / bad arguments / exceptions into failure results.
"""
import json
import re
import sys
import tempfile

from tasks.skills import library, registry

EXPECTED = ["describe_scene", "pick_bowl_place_in_tub", "pick_plate_place_in_tub", "pick_cup_place_in_tub", "go_home",
            "pick_vial_place_in_dish"]
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail and not ok else ""))


class FakeLoop:
    """Stands in for table_clean_loop.Loop: run() returns a canned summary."""
    def __init__(self, summary):
        self.summary, self.max_attempts, self.calls = summary, None, []

    def run(self, order=None, out=None):
        self.calls.append((list(order), out, self.max_attempts))
        return self.summary


class FakeCtx:
    def __init__(self, summary):
        self.out_root = tempfile.mkdtemp(prefix="skilltest_")
        self._loop = FakeLoop(summary)
        self.said = []

    def loop(self):
        return self._loop

    def call_dir(self, name):
        import os
        d = os.path.join(self.out_root, name)
        os.makedirs(d, exist_ok=True)
        return d

    def say(self, text):
        self.said.append(text)


def est(ok=True, in_bin=False, supports=()):
    return dict(ok=ok, in_bin=in_bin if ok else None, pose=dict(x=0.3, y=-0.1, z=0.0, yaw_deg=0.0) if ok else None,
                supports=list(supports), supported_by=[])


def summary(verdict, obj, attempts, outcomes, first, last):
    return dict(verdict=verdict, attempts={obj: attempts}, outcome={obj: None}, attempt_outcomes={obj: outcomes} if outcomes else {},
                initial_estimates={obj: first}, final_estimates={obj: last}, timings={"capture_s": {"mean": 0.7}},
                sim_s=12.0)


def main():
    names = registry.REGISTRY.names()
    check("registry lists the task S skills", all(n in names for n in EXPECTED), f"{names}")
    check("pick skills named pick_<object>_place_in_<tub|dish>",
          all(re.fullmatch(r"pick_[a-z]+_place_in_(tub|dish)", n) for n in names if n.startswith("pick_")))
    try:
        import jsonschema
        meta = jsonschema.Draft7Validator
    except ImportError:
        meta = None
    for s in registry.list_skills():
        sp = s.spec()
        probs = registry.check_schema(s.parameters) + registry.check_schema(s.returns)
        if meta is not None:
            for sch in (s.parameters, s.returns):
                try:
                    meta.check_schema(sch)
                except jsonschema.SchemaError as e:
                    probs.append(str(e)[:200])
        check(f"{s.name}: schemas valid ({'own + jsonschema draft-07' if meta else 'own checker'})", not probs, probs)
        t = s.tool()
        ok = (set(t) == {"name", "description", "input_schema"} and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", t["name"])
              and t["input_schema"].get("type") == "object" and len(t["description"]) > 40
              and json.loads(json.dumps(t)) == t)
        check(f"{s.name}: LLM tool definition well formed", ok, t)
        check(f"{s.name}: spec has pre/postconditions and failure codes",
              sp["preconditions"] and sp["postconditions"] and sp["failure_codes"], sp)
    check("tools() lists every skill", [t["name"] for t in registry.tools()] == names)

    # dispatch + result mapping (fake executor)
    obj = "cup"
    cases = [
        ("success", summary("clean", obj, 1, ["released over the bin"], est(), est(in_bin=True)), True, None),
        ("not detected", summary("clean", obj, 0, [], est(ok=False), est(ok=False)), False, "not_detected"),
        ("already in the tub", summary("clean", obj, 0, [], est(in_bin=True), est(in_bin=True)), True, None),
        ("blocked", summary("blocked", obj, 0, [], est(supports=["cup"]), est(supports=["cup"])), False, "object_blocked"),
        ("grasp failed x3", summary("gave up", obj, 3, ["grasp failed (empty jaws)"] * 3, est(), est()), False, "grasp_failed"),
        ("released but on the table", summary("gave up", obj, 3, ["released over the bin"] * 3, est(), est()), False, "drop_failed"),
        ("no plan", summary("gave up", obj, 1, ["no motion plan"], est(), est()), False, "no_motion_plan"),
        ("dropped", summary("gave up", obj, 3, ["dropped during carry"] * 3, est(), est()), False, "object_dropped"),
        ("bin missing", summary("bin not found", obj, 0, [], est(), est()), False, "bin_not_detected"),
    ]
    sk = registry.get(f"pick_{obj}_place_in_tub")
    for label, sm, succ, code in cases:
        ctx = FakeCtx(sm)
        r = registry.call(sk.name, {"max_attempts": 3}, ctx)
        errs = registry.validate(r, sk.returns)
        if meta is not None:
            errs += [e.message for e in meta(sk.returns).iter_errors(r)]
        check(f"call {sk.name} [{label}] -> success {succ}, failure_code {code}, result matches schema",
              r["success"] is succ and r["failure_code"] == code and not errs and ctx._loop.calls[0][0] == [obj],
              f"{r.get('success')}, {r.get('failure_code')}, {errs}")
    ctx = FakeCtx(summary("clean", obj, 1, ["released over the bin"], est(), est(in_bin=True)))
    r = registry.call(sk.name, {}, ctx)
    check("default argument filled (max_attempts 3)", ctx._loop.calls[0][2] == 3 and r["retries"] == 0)
    r = registry.call(sk.name, {"max_attempts": 9}, ctx)
    check("argument out of range -> invalid_arguments", r["failure_code"] == "invalid_arguments", r)
    r = registry.call(sk.name, {"speed": 1}, ctx)
    check("unexpected argument -> invalid_arguments", r["failure_code"] == "invalid_arguments", r)
    r = registry.call("pick_spoon_place_in_tub", {}, ctx)
    check("unknown skill -> unknown_skill", r["failure_code"] == "unknown_skill" and r["success"] is False, r)

    class Boom(FakeCtx):
        def loop(self):
            raise RuntimeError("bridge down")
    r = registry.call(sk.name, {}, Boom({}))
    check("exception -> execution_error result", r["failure_code"] == "execution_error" and "bridge down" in r["message"], r)
    reg = registry.Registry()
    reg.register(registry.Skill("echo", "Echo the argument back (test skill).", lambda ctx, x=1: dict(success=True, x=x),
                                parameters={"type": "object", "properties": {"x": {"type": "integer", "default": 1}}}))
    r = reg.call("echo", {"x": 5})
    check("separate Registry: register + call dispatch", r["success"] and r["x"] == 5 and r["skill"] == "echo", r)
    try:
        reg.register(registry.Skill("echo", "dup", lambda ctx: {}))
        check("duplicate name rejected", False)
    except ValueError:
        check("duplicate name rejected", True)
    _ = library
    ok = all(RESULTS)
    print(f"SKILL_REGISTRY_TEST {'PASS' if ok else 'FAIL'} ({sum(RESULTS)}/{len(RESULTS)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
