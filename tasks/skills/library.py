"""The registered skills (task S). Importing this module registers them in skills.registry.REGISTRY.

  pick_<object>_place_in_tub   (bowl, plate, cup) action: perceive -> plan -> pick -> dump into the tub ->
                               home -> verify by perception, with retries. Body = task 7's closed loop
                               (execution/table_clean_loop.Loop.run with order [object]); no sim ground truth.
  describe_scene               perception only: objects, poses, sizes, confidences, on_top_of relations.
  go_home                      action: right arm to the home pose (MoveIt), gripper closed.
"""
from __future__ import annotations

import json
import os
import time

from .registry import RESULT_BASE, Skill, register

# what a planner needs to know about each pickable object (sizes from perception/object_models/<name>/model.json)
OBJECTS = {
    "bowl": ("the pink bowl (21.8 cm across, 8.5 cm deep)", "pinching its front wall"),
    "plate": ("the beige 3-compartment plate (25 x 20 x 2.2 cm)", "pinching its long divider"),
    "cup": ("the red plastic cup (9 cm across, 9.5 cm tall; also when it stands on the plate)", "pinching its front wall"),
}
# task 7 loop outcome of the last attempt -> failure code
OUTCOME_CODES = {
    "no feasible grasp/drop plan": "no_feasible_grasp",
    "no path to the pre-grasp": "no_motion_plan",
    "no carry path": "no_motion_plan",
    "grasp failed (empty jaws)": "grasp_failed",
    "dropped during lift": "object_dropped",
    "dropped during carry": "object_dropped",
    "released over the bin": "drop_failed",
}

POSE = {"type": "object", "properties": {k: {"type": "number"} for k in ("x", "y", "z", "yaw_deg")},
        "description": "world frame (rig base), metres / degrees; origin = bottom centre of the object"}
TIMINGS = {"type": "object", "properties": {"wall_s": {"type": "number"}, "sim_s": {"type": "number"},
                                            "phases": {"type": "object"}}, "required": ["wall_s"]}


def _result_schema(extra, required=()):
    s = json.loads(json.dumps(RESULT_BASE))
    s["properties"].update(extra)
    s["required"] = s["required"] + list(required)
    s["properties"]["timings"] = TIMINGS
    return s


PICK_RETURNS = _result_schema({
    "object": {"type": "string"},
    "attempts": {"type": "integer", "description": "pick attempts executed (0: nothing to do or not attempted)"},
    "retries": {"type": "integer", "description": "attempts - 1 (never negative)"},
    "attempt_outcomes": {"type": "array", "items": {"type": "string"}},
    "postcondition": {"type": "object", "description": "perception check after the last attempt",
                      "properties": {"checked": {"type": "boolean"}, "holds": {"type": "boolean"},
                                     "object_on_table": {"type": "boolean"},
                                     "object_in_bin": {"type": ["boolean", "null"],
                                                       "description": "null: not detected anywhere any more"},
                                     "object_detected": {"type": "boolean"}}},
    "initial_pose": {"type": ["object", "null"]},
    "blocked_by": {"type": "array", "items": {"type": "string"}},
    "trace_dir": {"type": "string"},
}, ("object", "attempts", "retries", "postcondition"))


def _code_for(outcome):
    if not outcome:
        return "execution_error"
    if outcome.startswith("error"):
        return "execution_error"
    return OUTCOME_CODES.get(outcome, "execution_error")


def pick_place(ctx, obj, max_attempts=3):
    """perceive -> plan -> pick -> dump -> home -> re-perceive (verify), retried up to max_attempts."""
    loop = ctx.loop()
    d = ctx.call_dir(f"pick_{obj}_place_in_tub")
    loop.max_attempts = int(max_attempts)
    ctx.say(f"pick_{obj}_place_in_tub: start (max {max_attempts} attempts, trace {d})")
    t0 = time.time()
    s = loop.run(order=[obj], out=d)
    e0 = (s.get("initial_estimates") or {}).get(obj) or {}
    e1 = (s.get("final_estimates") or {}).get(obj) or {}
    attempts = int(s["attempts"].get(obj, 0))
    outcomes = s.get("attempt_outcomes", {}).get(obj, [])
    on_table = bool(e1.get("ok")) and e1.get("in_bin") is False
    post = dict(checked=s.get("final_estimates") is not None, object_detected=bool(e1.get("ok")),
                object_on_table=on_table, object_in_bin=(e1.get("in_bin") is True) if e1.get("ok") else None)
    post["holds"] = bool(post["checked"] and not on_table)
    verdict = s["verdict"]
    blocked_by = list(e1.get("supports") or [])
    res = dict(object=obj, attempts=attempts, retries=max(0, attempts - 1), attempt_outcomes=outcomes,
               postcondition=post, initial_pose=e0.get("pose"), blocked_by=blocked_by, trace_dir=d,
               loop_verdict=verdict, moveit_fallbacks=s.get("moveit_fallbacks"),
               timings=dict(wall_s=round(time.time() - t0, 2), sim_s=s.get("sim_s"),
                            phases={k: v["mean"] for k, v in (s.get("timings") or {}).items()}))
    if verdict == "perception error":
        res.update(success=False, failure_code="perception_error", message="perception service failed (see trace)")
    elif verdict == "bin not found":
        res.update(success=False, failure_code="bin_not_detected", message="the tub was not detected")
    elif verdict == "blocked":
        res.update(success=False, failure_code="object_blocked",
                   message=f"{', '.join(blocked_by)} on top of the {obj}: pick {'/'.join(blocked_by)} first")
    elif attempts == 0 and verdict == "clean":
        if e0.get("ok") and e0.get("in_bin"):
            res.update(success=True, failure_code=None, message=f"the {obj} is already in the tub")
        else:
            res.update(success=False, failure_code="not_detected", message=f"no {obj} detected on the table")
    elif verdict == "clean" and post["holds"]:
        where = "in the tub" if post["object_in_bin"] else "no longer detected on the table"
        res.update(success=True, failure_code=None,
                   message=f"the {obj} is {where} after {attempts} attempt(s)")
    else:
        last = outcomes[-1] if outcomes else s.get("outcome", {}).get(obj)
        res.update(success=False, failure_code=_code_for(last),
                   message=f"{verdict}: {s.get('outcome', {}).get(obj) or last}")
    with open(os.path.join(d, "skill_result.json"), "w") as f:
        json.dump(res, f, indent=1)
    ctx.say(f"pick_{obj}_place_in_tub: {'SUCCESS' if res['success'] else 'FAILED ' + res['failure_code']}: "
            f"{res['message']}")
    return res


def _make_pick(obj, what, grasp):
    return Skill(
        name=f"pick_{obj}_place_in_tub",
        description=(f"Pick up {what} from the table with the right arm ({grasp}) and drop it into the tub (dark blue bin), "
                     "then return the arm home and check with the cameras that it is no longer on the table. "
                     "Runs perception, grasp + drop planning, motion planning and execution itself and retries "
                     "a failed attempt (re-perceiving first). Takes ~2-4 minutes in simulation."),
        fn=lambda ctx, max_attempts=3, _o=obj: pick_place(ctx, _o, max_attempts),
        parameters={"type": "object", "additionalProperties": False, "properties": {
            "max_attempts": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3,
                             "description": "pick attempts before giving up (1 = no retry)"}}},
        returns=PICK_RETURNS,
        preconditions=[f"the {obj} is on the table and visible to the scene camera",
                       f"nothing is stacked on top of the {obj} (describe_scene: its 'supports' list is empty)",
                       "the tub is visible", "the right arm is free (not holding anything)"],
        postconditions=[f"the {obj} is no longer on the table (in the tub)", "the right arm is at home, gripper closed"],
        failure_codes=["not_detected", "bin_not_detected", "object_blocked", "no_feasible_grasp", "no_motion_plan",
                       "grasp_failed", "object_dropped", "drop_failed", "perception_error", "execution_error"],
    )


# ------------------------------------------------------------------ describe_scene
def describe_scene(ctx):
    from execution.table_clean_loop import OBJECTS as PICKABLE, jsonable
    from perception.service.client import perceive
    t0 = time.time()
    while ctx.robot.state()["t"] < 1.5:          # objects settle after the unpause
        time.sleep(0.05)
    d = ctx.call_dir("describe_scene")
    try:
        cap = ctx.camera.capture(os.path.join(d, "cap"))
        t_cap = time.time() - t0
        t1 = time.time()
        perc = perceive(cap, cap)
    except Exception as e:  # noqa: BLE001
        return dict(success=False, failure_code="perception_error", message=f"{type(e).__name__}: {e}", objects=[],
                    relations=[], trace_dir=d)
    res = perc["results"]
    score = {}
    for cam, dets in perc.get("detections", {}).items():
        for o, v in dets.items():
            score[o] = max(score.get(o, 0.0), float(v["score"]))
    objects = []
    for o in list(PICKABLE) + ["bin"]:
        r = res.get(o, {})
        e = dict(name=o, detected=bool(r.get("ok")), detection_score=round(score.get(o, 0.0), 3))
        if r.get("ok"):
            e.update(pose=r["pose"], size_m=r.get("size"), pose_confidence=r.get("confidence"),
                     views=[v.split(":")[0] for v in r.get("views", [])])
            if o == "bin":
                e.update(location="table", drop_point=r.get("drop_point"))
            else:
                e.update(location="bin" if r.get("in_bin") else "table", on_top_of=r.get("supported_by") or [],
                         supports=r.get("supports") or [])
                e["pickable_now"] = e["location"] == "table" and not e["supports"]
                e["skill"] = f"pick_{o}_place_in_tub"
        objects.append(e)
    rel = [dict(subject=r["subject"], relation=r["relation"], object=r["object"]) for r in perc.get("relations", [])]
    out = dict(success=bool(res.get("bin", {}).get("ok")), objects=objects, relations=rel,
               failure_code=None if res.get("bin", {}).get("ok") else "bin_not_detected",
               message="; ".join(f"{x['name']}: {x.get('location', 'not detected') if x['detected'] else 'not detected'}"
                                 for x in objects) + ("; " + "; ".join(f"{r['subject']} on_top_of {r['object']}"
                                                                      for r in rel) if rel else ""),
               trace_dir=d, relation_evidence=perc.get("relations", []),
               timings=dict(wall_s=round(time.time() - t0, 2), capture_s=round(t_cap, 2),
                            perceive_s=round(time.time() - t1, 2)))
    out = jsonable(out)
    with open(os.path.join(d, "skill_result.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


OBJ_ENTRY = {"type": "object", "properties": {
    "name": {"type": "string"}, "detected": {"type": "boolean"}, "detection_score": {"type": "number"},
    "pose": POSE, "size_m": {"type": "array", "items": {"type": "number"}},
    "pose_confidence": {"type": "number"}, "location": {"type": "string", "enum": ["table", "bin"]},
    "on_top_of": {"type": "array", "items": {"type": "string"}}, "supports": {"type": "array", "items": {"type": "string"}},
    "pickable_now": {"type": "boolean"}, "skill": {"type": "string"}, "drop_point": {"type": "array"}}}

register(Skill(
    name="describe_scene", kind="perception",
    description=("Look at the table with the cameras (no motion) and report every known object (plate, bowl, cup) "
                 "and the tub: detected or not, pose, size, confidences, whether it is on the table or already in "
                 "the tub, and support relations such as 'cup on_top_of plate' derived from the point clouds. "
                 "Use it to decide which pick skill to call next: an object with a non-empty 'supports' list has "
                 "something on top and must not be picked before that."),
    fn=describe_scene,
    parameters={"type": "object", "additionalProperties": False, "properties": {}},
    returns=_result_schema({
        "objects": {"type": "array", "items": OBJ_ENTRY},
        "relations": {"type": "array", "items": {"type": "object", "properties": {
            "subject": {"type": "string"}, "relation": {"type": "string", "enum": ["on_top_of"]},
            "object": {"type": "string"}}}},
        "trace_dir": {"type": "string"}}, ("objects", "relations")),
    preconditions=["the arms do not block the scene camera's view (e.g. at home)"],
    postconditions=["nothing in the scene has changed"],
    failure_codes=["bin_not_detected", "perception_error"],
))


# ------------------------------------------------------------------ go_home
def go_home(ctx):
    import numpy as np
    from execution import pick_planner as pp
    from planning import piperx_kin as pk
    from planning.piperx_ik import joint_path
    loop = ctx.loop()
    m = loop.move("home", pk.HOME, fallback=joint_path(loop.q(), pk.HOME, vmax=pp.JOINT_VMAX))
    loop.grip(0.0, 0.5)
    err = float(np.max(np.abs(loop.q() - np.array(pk.HOME))))
    ok = bool(m.get("ok")) and err < 0.05
    return dict(success=ok, failure_code=None if ok else "no_motion_plan",
                message=f"right arm home (max joint error {err:.4f} rad, {m.get('planner')})",
                joint_error_rad=round(err, 4), planner=m.get("planner"))


for _o, (_what, _grasp) in OBJECTS.items():
    register(_make_pick(_o, _what, _grasp))

register(Skill(
    name="go_home", description="Move the right arm to its home pose (collision-aware MoveIt plan) and close the gripper.",
    fn=go_home, parameters={"type": "object", "additionalProperties": False, "properties": {}},
    returns=_result_schema({"joint_error_rad": {"type": "number"}, "planner": {"type": "string"}}),
    preconditions=["the gripper holds nothing"], postconditions=["the right arm is at home, gripper closed"],
    failure_codes=["no_motion_plan", "execution_error"]))
