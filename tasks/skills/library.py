"""The registered skills (task S). Importing this module registers them in skills.registry.REGISTRY.

  pick_<object>_place_in_tub   (bowl, plate, cup) action: perceive -> plan -> pick -> dump into the tub ->
                               home -> verify by perception, with retries. Body = task 7's closed loop
                               (execution/table_clean_loop.Loop.run with order [object]); no sim ground truth.
  describe_scene               perception only: objects, poses, sizes, confidences, on_top_of relations.
  go_home                      action: right arm to the home pose (MoveIt), gripper closed.
  pick_vial_place_in_dish      (task D / V2) action: left arm picks a tube from the rack by the cap, hands it to the
                               right arm (perpendicular grasp of the body at its CoM), the right arm lays it flat on a
                               free dish (execution/vial_task.VialTask.run), verified by a fresh capture. describe_scene in the vial scene (ctx.scene "vials") reports tubes,
                               rack slots and dishes.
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
    "no motion plan": "no_motion_plan",
    "no motion plan (after an empty grasp)": "no_motion_plan",
    "no motion plan (after the release)": "no_motion_plan",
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
               loop_verdict=verdict,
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


# ------------------------------------------------------------------ task D: vials
VIAL_OUTCOME_CODES = {"no motion plan": "no_motion_plan", "grasp failed (empty jaws)": "grasp_failed",
                      "dropped during lift": "object_dropped", "dropped during carry": "object_dropped",
                      "dropped during handover": "object_dropped",
                      "handover failed (right jaws empty)": "handover_failed", "perception error": "perception_error",
                      "no free dish": "no_free_dish", "released in the dish": "drop_failed"}


def pick_vial(ctx, vial="next", dish="next", max_attempts=2):
    task = ctx.vial_task()
    d = ctx.call_dir("pick_vial_place_in_dish")
    ctx.say(f"pick_vial_place_in_dish: {vial} -> {dish} (trace {d})")
    s = task.run(vial, dish, max_attempts, out=d)
    outc = s["outcome"] or "execution_error"
    ok = outc == "released in the dish" and bool(s["verified"])
    if ok:
        code = None
    elif outc.startswith("no tube"):
        code = "not_detected"
    elif outc.startswith("dish ") or outc == "no free dish":
        code = "no_free_dish"
    else:
        code = VIAL_OUTCOME_CODES.get(outc, "execution_error")
    res = dict(success=ok, failure_code=code, vial=vial, dish=s.get("dish"), attempts=s["attempts"],
               retries=max(0, s["attempts"] - 1), outcome=outc,
               postcondition=dict(checked=s["verified"] is not None, holds=bool(s["verified"])),
               message=(f"tube lying flat on {s['dish']} (verified by a fresh capture)" if ok else
                        f"{outc}" + (" (not seen lying on the dish afterwards)" if outc == "released in the dish" else "")),
               scene_after=s.get("final"), trace_dir=d, timings=dict(wall_s=s["wall_s"]))
    with open(os.path.join(d, "skill_result.json"), "w") as f:
        json.dump(res, f, indent=1)
    ctx.say(f"pick_vial_place_in_dish: {'SUCCESS' if ok else 'FAILED ' + str(code)}: {res['message']}")
    return res


register(Skill(
    name="pick_vial_place_in_dish",
    description=("Take one tube (50 mL, blue cap) out of the yellow rack by its cap with the LEFT arm, hand it over to the "
                 "RIGHT arm in front of the robot (the right hand grasps the body across the tube, at its centre of mass), and "
                 "lay it flat on a free paper dish on the black tray (one tube per dish, centred, along the dish diagonal); "
                 "both arms return home and a fresh capture checks that the tube lies on that dish. vial: a tube name or "
                 "rack slot from describe_scene, or 'next'; dish: a dish name or 'next' (the first free dish the arms can "
                 "reach). Takes ~3-5 minutes in simulation."),
    fn=lambda ctx, vial="next", dish="next", max_attempts=2: pick_vial(ctx, vial, dish, max_attempts),
    parameters={"type": "object", "additionalProperties": False, "properties": {
        "vial": {"type": "string", "default": "next", "description": "tube name (e.g. vial_rack_far_left), rack slot, or next"},
        "dish": {"type": "string", "default": "next", "description": "dish name (e.g. dish_near_left) or next"},
        "max_attempts": {"type": "integer", "minimum": 1, "maximum": 3, "default": 2}}},
    returns=_result_schema({"vial": {"type": "string"}, "dish": {"type": ["string", "null"]},
                            "attempts": {"type": "integer"}, "retries": {"type": "integer"},
                            "outcome": {"type": "string"}, "postcondition": {"type": "object"},
                            "scene_after": {"type": ["object", "null"]}, "trace_dir": {"type": "string"}},
                           ("attempts", "postcondition")),
    preconditions=["the tube is in the rack (or on the table), visible", "a dish is free (no tube on it)",
                   "both arms are free, at home"],
    postconditions=["the tube lies flat on the dish (axis tilt from horizontal < 20 deg, perceived from the cap height "
                    "over the dish floor)", "the tube's centre is inside the dish's inner floor", "one tube per dish",
                    "both arms home, grippers closed"],
    failure_codes=["not_detected", "no_free_dish", "no_motion_plan", "grasp_failed", "object_dropped",
                   "handover_failed", "drop_failed", "perception_error", "execution_error"]))


def describe_vials(ctx, d, t0):
    from execution.vial_task import summarize
    from perception.service.client import perceive_vials
    try:
        cap = ctx.camera.capture(os.path.join(d, "cap"))
        t1 = time.time()
        r = perceive_vials(cap, cap)["results"]
    except Exception as e:  # noqa: BLE001
        return dict(success=False, failure_code="perception_error", message=f"{type(e).__name__}: {e}", objects=[],
                    relations=[], trace_dir=d)
    s = summarize(r)
    left = [v["name"] for v in s["vials"] if v["location"] != "dish"]
    free = [x["name"] for x in s["dishes"] if not x["occupied"]]
    objects = [dict(name=v["name"], detected=True, location=v["location"], slot=v["slot"], dish=v["dish"], pose=v["pose"],
                    skill="pick_vial_place_in_dish", pickable_now=v["location"] != "dish") for v in s["vials"]]
    out = dict(success=bool(s["rack"]["detected"] or s["vials"]), failure_code=None, objects=objects, relations=[],
               vials=s["vials"], rack=s["rack"], dishes=s["dishes"], tray=s["tray"], vials_to_place=left,
               free_dishes=free, trace_dir=d,
               message=(f"{len(s['vials'])} tube(s): " + ", ".join(f"{v['name']} ({v['location']})" for v in s["vials"])
                        + f"; free dishes: {', '.join(free) or 'none'}; rack slots free: "
                        + ", ".join(x["name"] for x in s["rack"]["slots"] if not x["occupied"])),
               timings=dict(wall_s=round(time.time() - t0, 2), perceive_s=round(time.time() - t1, 2)))
    if not out["success"]:
        out.update(failure_code="not_detected", message="neither the rack nor any tube detected")
    with open(os.path.join(d, "skill_result.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


# ------------------------------------------------------------------ describe_scene
def describe_scene(ctx):
    from execution.table_clean_loop import OBJECTS as PICKABLE, jsonable
    from perception.service.client import perceive
    t0 = time.time()
    if ctx.scene == "vials":
        while ctx.robot.state()["t"] < 1.5:
            time.sleep(0.05)
        return describe_vials(ctx, ctx.call_dir("describe_scene"), t0)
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
    "pose_confidence": {"type": "number"}, "location": {"type": "string", "enum": ["table", "bin", "rack", "dish"]},
    "slot": {"type": ["string", "null"]}, "dish": {"type": ["string", "null"]},
    "on_top_of": {"type": "array", "items": {"type": "string"}}, "supports": {"type": "array", "items": {"type": "string"}},
    "pickable_now": {"type": "boolean"}, "skill": {"type": "string"}, "drop_point": {"type": "array"}}}

register(Skill(
    name="describe_scene", kind="perception",
    description=("Look at the table with the cameras (no motion) and report every known object (plate, bowl, cup) "
                 "and the tub: detected or not, pose, size, confidences, whether it is on the table or already in "
                 "the tub, and support relations such as 'cup on_top_of plate' derived from the point clouds. "
                 "Use it to decide which pick skill to call next: an object with a non-empty 'supports' list has "
                 "something on top and must not be picked before that. In the vial scene it reports the tubes "
                 "(location rack / dish / table, rack slot or dish), the rack slots (occupied or free), the dishes "
                 "(occupied or free), vials_to_place and free_dishes."),
    fn=describe_scene,
    parameters={"type": "object", "additionalProperties": False, "properties": {}},
    returns=_result_schema({
        "objects": {"type": "array", "items": OBJ_ENTRY},
        "relations": {"type": "array", "items": {"type": "object", "properties": {
            "subject": {"type": "string"}, "relation": {"type": "string", "enum": ["on_top_of"]},
            "object": {"type": "string"}}}},
        "vials": {"type": "array"}, "rack": {"type": "object"}, "dishes": {"type": "array"}, "tray": {"type": "object"},
        "vials_to_place": {"type": "array", "items": {"type": "string"}},
        "free_dishes": {"type": "array", "items": {"type": "string"}},
        "trace_dir": {"type": "string"}}, ("objects", "relations")),
    preconditions=["the arms do not block the scene camera's view (e.g. at home)"],
    postconditions=["nothing in the scene has changed"],
    failure_codes=["bin_not_detected", "perception_error"],
))


# ------------------------------------------------------------------ go_home
def go_home(ctx):
    import numpy as np
    from planning import piperx_kin as pk
    loop = ctx.loop()
    m = loop.move("home", joints=pk.HOME)          # MoveIt (OMPL) only: no fallback
    loop.grip(0.0)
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
