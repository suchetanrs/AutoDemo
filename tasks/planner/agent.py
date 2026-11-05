"""The agent loop (Anthropic Messages format, manual tool-use loop), independent of the model behind it.

A model is any object with
    create(system: str, tools: list[dict], messages: list[dict]) -> {"content": [block dicts],
                                                                     "stop_reason": str, "usage": dict|None}
where blocks are Anthropic content blocks as plain dicts ({"type": "text", "text"}, {"type": "tool_use", "id",
"name", "input"}, thinking blocks, ...). MockPlannerModel and ClaudeModel both implement it; nothing else changes
when the backend is swapped.

    run_agent(model, tools, execute, ...) -> summary dict; the whole transcript (system, tools, messages,
    per-turn timings and the raw skill results) is rewritten to transcript_path after every turn.
"""
from __future__ import annotations

import json
import os
import time

from .prompts import GOAL, SYSTEM

# result fields only a human debugger needs; kept in the transcript's skill_results, not sent to the model
HEAVY = ("relation_evidence",)
ERROR_CODES = ("unknown_skill", "invalid_arguments", "execution_error")


def for_model(result: dict) -> str:
    r = {k: v for k, v in result.items() if k not in HEAVY}
    if "traceback" in r:
        r["traceback"] = r["traceback"][-600:]
    return json.dumps(r)


def run_agent(model, tools, execute, system=SYSTEM, goal=GOAL, max_turns=40, transcript_path=None, log=print,
              meta=None):
    """execute(name, input) -> result dict (skills.registry.call). Returns the summary (also in the transcript)."""
    messages = [{"role": "user", "content": goal}]
    turns, calls, skill_results = [], [], []
    stop, final_text = "max_turns", ""
    t_start = time.time()

    def dump():
        if transcript_path:
            os.makedirs(os.path.dirname(os.path.abspath(transcript_path)), exist_ok=True)
            tmp = transcript_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(meta=meta or {}, model=getattr(model, "name", type(model).__name__), system=system,
                               tools=tools, goal=goal, messages=messages, turns=turns, calls=calls,
                               skill_results=skill_results, stop=stop, final_text=final_text,
                               wall_s=round(time.time() - t_start, 1)), f, indent=1)
            os.replace(tmp, transcript_path)

    for turn in range(1, max_turns + 1):
        t0 = time.time()
        resp = model.create(system=system, tools=tools, messages=messages)
        model_s = time.time() - t0
        content = resp["content"]
        messages.append({"role": "assistant", "content": content})
        uses = [b for b in content if b.get("type") == "tool_use"]
        text = " ".join(b["text"] for b in content if b.get("type") == "text").strip()
        rec = dict(turn=turn, model_s=round(model_s, 3), stop_reason=resp.get("stop_reason"), text=text,
                   tool_calls=[dict(name=b["name"], input=b.get("input", {})) for b in uses], usage=resp.get("usage"))
        turns.append(rec)
        log(f"[planner] turn {turn}: {text[:300]}" + (f" -> {[u['name'] for u in uses]}" if uses else ""))
        if resp.get("stop_reason") == "pause_turn":
            dump()
            continue
        if not uses or resp.get("stop_reason") not in (None, "tool_use"):   # max_tokens / refusal: never run
            stop = resp.get("stop_reason") or "end_turn"
            final_text = text
            dump()
            break
        results = []
        for b in uses:
            t1 = time.time()
            r = execute(b["name"], b.get("input") or {})
            wall = time.time() - t1
            skill_results.append(dict(turn=turn, tool_use_id=b["id"], name=b["name"], result=r))
            calls.append(dict(turn=turn, name=b["name"], input=b.get("input") or {}, success=r.get("success"),
                              failure_code=r.get("failure_code"), message=r.get("message"),
                              attempts=r.get("attempts"), retries=r.get("retries"), wall_s=round(wall, 1)))
            log(f"[planner]   {b['name']} -> {'success' if r.get('success') else 'FAILED ' + str(r.get('failure_code'))}"
                f" ({wall:.0f} s): {str(r.get('message'))[:200]}")
            results.append({"type": "tool_result", "tool_use_id": b["id"], "content": for_model(r),
                            "is_error": r.get("failure_code") in ERROR_CODES})
        messages.append({"role": "user", "content": results})
        dump()
    dump()
    return dict(stop=stop, turns=len(turns), calls=calls, final_text=final_text, wall_s=round(time.time() - t_start, 1))
