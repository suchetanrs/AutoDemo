"""Deterministic stand-in for an LLM planner. It sees exactly what a real model sees: the system prompt, the
tool definitions and the messages list (goal, its own earlier tool_use blocks, the tool_result JSON). It never
reads the sim, layout names, seeds or files: its only input is `messages`.

Policy (the rules of the system prompt, made explicit):
  1. No tool call yet, or the last call was a pick (any outcome): call describe_scene.
  2. After describe_scene: the objects still on the table are those with detected=true and location "table"
     (the tub excluded). None left -> final text report (end_turn).
  3. Candidates = on the table, not given up. Given up = two failed pick calls (object_blocked does not count;
     a third object_blocked also gives up).
  4. Pickable now = candidates with pickable_now (empty 'supports'). If the last pick failed with object_blocked,
     its blocked_by objects go first.
  5. Ordering key, smallest first:
       (on_top_of non-empty ? 0 : 1)          stacked objects first (the cup on the plate),
       (ever supported something ? 1 : 0)     supports go last, also after what stood on them is gone,
       footprint area size_m[0] * size_m[1]   smaller first (it lands under the big flat ones in the tub),
       xy distance to the tub                 nearer first,
       name                                   deterministic tie-break.
  6. Nothing pickable but candidates remain (everything blocked by given-up objects) -> final report.
  describe_scene failing (perception_error / bin_not_detected) is retried twice, then the planner stops.
Vial scene (task D: the describe_scene result has "vials_to_place"): pick_vial_place_in_dish {"vial": "next",
"dish": "next"} (the skill tries the tubes and dishes in reach order until one plans), one call at a time,
describe_scene after each; stop when no tube is left to place, no dish is free, or after two failed calls in a row.
Perceive-only (describe_scene is the only tool offered): after the first successful describe_scene, a final report.
"""
from __future__ import annotations

import json
import math

MAX_PICK_FAILS = 2        # pick calls per object that may fail: the first try + one planner-level retry
MAX_BLOCKED = 3
MAX_DESCRIBE_FAILS = 3


def _history(messages):
    """[(name, input, result dict)] in call order, from the assistant tool_use and user tool_result blocks."""
    uses, out = {}, []
    for m in messages:
        if not isinstance(m.get("content"), list):
            continue
        for b in m["content"]:
            if b.get("type") == "tool_use":
                uses[b["id"]] = (b["name"], b.get("input") or {})
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                c = b.get("content")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if x.get("type") == "text")
                try:
                    r = json.loads(c)
                except (TypeError, ValueError):
                    r = {"success": False, "failure_code": "execution_error", "message": str(c)}
                name, inp = uses[b["tool_use_id"]]
                out.append((name, inp, r))
    return out


def _obj_of(skill):
    if skill.startswith("pick_") and skill.endswith("_place_in_tub"):
        return skill[len("pick_"):-len("_place_in_tub")]
    return None


class MockPlannerModel:
    name = "mock-planner"

    def __init__(self):
        self.n = 0

    def _tool(self, text, name, inp=None):
        self.n += 1
        return {"content": [{"type": "text", "text": text},
                            {"type": "tool_use", "id": f"toolu_mock_{self.n:03d}", "name": name, "input": inp or {}}],
                "stop_reason": "tool_use", "usage": None}

    @staticmethod
    def _final(text):
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": None}

    def create(self, system, tools, messages):
        known = {t["name"] for t in tools}
        hist = _history(messages)
        if not hist or hist[-1][0] != "describe_scene":
            why = "First I look at the table." if not hist else \
                f"{hist[-1][0]} returned {'success' if hist[-1][2].get('success') else hist[-1][2].get('failure_code')}; " \
                "I look at the table again before deciding the next step."
            return self._tool(why, "describe_scene")
        scene = hist[-1][2]
        if not scene.get("success"):
            fails = 0
            for name, _, r in reversed(hist):
                if name != "describe_scene" or r.get("success"):
                    break
                fails += 1
            if fails < MAX_DESCRIBE_FAILS:
                return self._tool(f"describe_scene failed ({scene.get('failure_code')}: {scene.get('message')}); "
                                  "trying again.", "describe_scene")
            return self._final(f"Stopping: describe_scene failed {fails} times in a row "
                               f"({scene.get('failure_code')}). The table may not be clear.\n" + self._report(hist, scene))

        if known == {"describe_scene"}:
            return self._final("Perceive-only: describe_scene done, no skills run. " + str(scene.get("message", "")) + "\n"
                               + self._report(hist, scene))
        if "vials_to_place" in scene:
            return self._vials(hist, scene, known)
        objs = {o["name"]: o for o in scene.get("objects", []) if o.get("name") != "bin"}
        tub = next((o for o in scene.get("objects", []) if o.get("name") == "bin" and o.get("detected")), None)
        on_table = [n for n, o in objs.items() if o.get("detected") and o.get("location") == "table"]
        if not on_table:
            return self._final("The table is clear: describe_scene shows nothing left on it.\n" + self._report(hist, scene))

        fails, blocked = {}, {}
        for name, _, r in hist:
            o = _obj_of(name)
            if o is None or r.get("success"):
                continue
            if r.get("failure_code") == "object_blocked":
                blocked[o] = blocked.get(o, 0) + 1
            else:
                fails[o] = fails.get(o, 0) + 1
        gave_up = {o for o in on_table if fails.get(o, 0) >= MAX_PICK_FAILS or blocked.get(o, 0) >= MAX_BLOCKED}
        supporters = {o["name"] for name, _, r in hist if name == "describe_scene"
                      for o in (r.get("objects") or []) if o.get("supports")}
        cands = [n for n in on_table if n not in gave_up]
        pickable = [n for n in cands if objs[n].get("pickable_now", not objs[n].get("supports"))
                    and f"pick_{n}_place_in_tub" in known]
        if not pickable:
            why = ("only objects I gave up on are left" if not cands else
                   "the remaining objects are blocked by objects I gave up on or have no pick skill")
            return self._final(f"Stopping: {why} ({', '.join(on_table)} still on the table).\n" + self._report(hist, scene))

        def key(n):
            o = objs[n]
            sz = o.get("size_m") or [1.0, 1.0]
            dist = 9.0
            if tub and o.get("pose") and tub.get("pose"):
                dist = math.hypot(o["pose"]["x"] - tub["pose"]["x"], o["pose"]["y"] - tub["pose"]["y"])
            return (0 if o.get("on_top_of") else 1, 1 if n in supporters else 0, round(sz[0] * sz[1], 4),
                    round(dist, 3), n)

        last_pick = next(((name, r) for name, _, r in reversed(hist) if _obj_of(name)), None)
        first = None
        if last_pick and last_pick[1].get("failure_code") == "object_blocked":
            bl = [b for b in last_pick[1].get("blocked_by") or [] if b in pickable]
            if bl:
                first = sorted(bl, key=key)[0]
        target = first or sorted(pickable, key=key)[0]
        o = objs[target]
        reasons = []
        if first:
            reasons.append(f"{_obj_of(last_pick[0])} was blocked by {target}, so {target} goes first")
        if o.get("on_top_of"):
            reasons.append(f"the {target} stands on the {', '.join(o['on_top_of'])}")
        held = [n for n in on_table if objs[n].get("supports")]
        if held:
            sup = "; ".join(h + " supports " + ", ".join(objs[h]["supports"]) for h in held)
            reasons.append(f"not picking {', '.join(held)} yet ({sup})")
        later = [n for n in pickable if n != target]
        if later and not first and not o.get("on_top_of"):
            reasons.append(f"{target} before {', '.join(sorted(later, key=key))}: "
                           + ("it never supported anything; " if any(n in supporters for n in later) else "")
                           + f"footprint {key(target)[2]:.3f} m2, {key(target)[3]:.2f} m from the tub")
        if fails.get(target):
            reasons.append(f"retrying the {target} once more after {fails[target]} failed call")
        if gave_up:
            reasons.append(f"given up: {', '.join(sorted(gave_up))}")
        on = ", ".join(on_table)
        return self._tool(f"On the table: {on}. Next: pick the {target}" + (" (" + "; ".join(reasons) + ")" if reasons else "")
                          + ".", f"pick_{target}_place_in_tub")

    def _vials(self, hist, scene, known):
        todo, free = scene.get("vials_to_place") or [], scene.get("free_dishes") or []
        streak = 0                      # failed pick calls in a row
        for name, _, r in hist:
            if name == "pick_vial_place_in_dish":
                streak = 0 if r.get("success") else streak + 1
        report = self._report(hist, scene)
        if not todo:
            return self._final("Every tube lies on a dish: nothing left to place.\n" + report)
        if not free:
            return self._final(f"Stopping: no free dish left ({', '.join(todo)} still to place).\n" + report)
        if streak >= MAX_PICK_FAILS or "pick_vial_place_in_dish" not in known:
            return self._final(f"Stopping: gave up ({streak} failed calls in a row; {', '.join(todo)} still to place).\n"
                               + report)
        why = (f"Tubes to place: {', '.join(todo)}; free dishes: {', '.join(free)}. Next: the next reachable tube into "
               "the next free dish" + (f" (retry after {streak} failed call)" if streak else ""))
        return self._tool(why + ".", "pick_vial_place_in_dish", {"vial": "next", "dish": "next"})

    @staticmethod
    def _report(hist, scene):
        picks = [(name, r) for name, _, r in hist if _obj_of(name) or name == "pick_vial_place_in_dish"]
        lines = [f"- {name}: {'success' if r.get('success') else 'FAILED ' + str(r.get('failure_code'))}"
                 f" (attempts {r.get('attempts')}): {r.get('message')}" for name, r in picks]
        state = "; ".join(f"{o['name']}: {o.get('location', 'not detected') if o.get('detected') else 'not detected'}"
                          for o in scene.get("objects", []))
        return "Pick calls:\n" + ("\n".join(lines) or "- none") + f"\nLast scene: {state}"
