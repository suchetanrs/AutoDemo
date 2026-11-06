"""Skill registry: named, schema-described robot skills a task planner (later an LLM through tool
calls) can list and call. Stdlib only: importable anywhere (host, MoveIt image) without ROS.

    from skills import registry
    registry.list_skills()                  # [Skill, ...]
    registry.tools()                        # LLM tool definitions [{name, description, input_schema}]
    res = registry.call("pick_cup_place_in_tub", {"max_attempts": 2}, ctx)   # -> result dict

A skill is a function fn(ctx, **args) -> dict plus its description: JSON-schema parameters and
returns, preconditions, postconditions and failure codes. call() validates the arguments, fills
defaults, times the call and always returns a dict with at least
{skill, success, failure_code, message, timings: {wall_s}} (exceptions become
failure_code "execution_error"; unknown names "unknown_skill"; bad arguments "invalid_arguments").
"""
from __future__ import annotations

import dataclasses
import time
import traceback
from typing import Callable

# failure codes shared by all skills (a skill lists the ones it can return)
FAILURE_CODES = {
    "not_detected": "the object was not found by perception in any camera",
    "bin_not_detected": "the tub (bin) was not found, so there is nowhere to place",
    "object_blocked": "precondition failed: another object is standing on the target (pick that one first)",
    "no_feasible_grasp": "no grasp candidate for the perceived object",
    "no_motion_plan": "MoveIt found no collision-free IK / path for any grasp + lift + drop candidate (or for home)",
    "grasp_failed": "the jaws closed on nothing (object missed)",
    "object_dropped": "the object slipped out of the jaws during the lift or carry",
    "drop_failed": "released over the tub but perception still sees the object on the table",
    "no_free_dish": "every detected dish already holds a tube (or the requested dish is not free)",
    "handover_failed": "the right hand closed on nothing when taking the tube from the left hand",
    "perception_error": "capture or perception service failed",
    "execution_error": "unexpected error while executing (see message)",
    "invalid_arguments": "arguments do not match the skill's parameter schema",
    "unknown_skill": "no skill with that name is registered",
}

RESULT_BASE = {
    "type": "object",
    "required": ["skill", "success", "failure_code", "message", "timings"],
    "properties": {
        "skill": {"type": "string"},
        "success": {"type": "boolean"},
        "failure_code": {"type": ["string", "null"], "enum": [None] + sorted(FAILURE_CODES)},
        "message": {"type": "string"},
        "timings": {"type": "object", "properties": {"wall_s": {"type": "number"}}, "required": ["wall_s"]},
    },
}


@dataclasses.dataclass
class Skill:
    name: str
    description: str
    fn: Callable[..., dict]
    parameters: dict = dataclasses.field(default_factory=lambda: {"type": "object", "properties": {}})
    returns: dict = dataclasses.field(default_factory=lambda: dict(RESULT_BASE))
    preconditions: list = dataclasses.field(default_factory=list)
    postconditions: list = dataclasses.field(default_factory=list)
    failure_codes: list = dataclasses.field(default_factory=list)
    kind: str = "action"            # "action" (moves the robot) | "perception" (read only)

    def spec(self) -> dict:
        """Full description (JSON-serialisable)."""
        return dict(name=self.name, kind=self.kind, description=self.description, parameters=self.parameters,
                    returns=self.returns, preconditions=self.preconditions, postconditions=self.postconditions,
                    failure_codes={c: FAILURE_CODES[c] for c in self.failure_codes})

    def tool(self) -> dict:
        """LLM tool definition (Anthropic Messages API `tools` entry; OpenAI-style function tools take
        the same name / description / JSON-schema parameters). Pre/postconditions, failure codes and the
        result fields go into the description: the tool format has no slot for them."""
        lines = [self.description]
        if self.preconditions:
            lines.append("Preconditions: " + "; ".join(self.preconditions) + ".")
        if self.postconditions:
            lines.append("Postconditions on success: " + "; ".join(self.postconditions) + ".")
        if self.failure_codes:
            lines.append("On failure, failure_code is one of: " + ", ".join(self.failure_codes) + ".")
        props = self.returns.get("properties", {})
        lines.append("Returns JSON with: " + ", ".join(props) + ".")
        return {"name": self.name, "description": "\n".join(lines), "input_schema": self.parameters}


class Registry:
    def __init__(self):
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill, replace=False) -> Skill:
        if skill.name in self._skills and not replace:
            raise ValueError(f"skill {skill.name!r} already registered")
        problems = check_schema(skill.parameters) + check_schema(skill.returns)
        bad = [c for c in skill.failure_codes if c not in FAILURE_CODES]
        if problems or bad:
            raise ValueError(f"skill {skill.name!r}: {problems + [f'unknown failure code {c}' for c in bad]}")
        self._skills[skill.name] = skill
        return skill

    def unregister(self, name):
        self._skills.pop(name, None)

    def list(self, kind=None) -> list:
        return [s for s in self._skills.values() if kind is None or s.kind == kind]

    def names(self) -> list:
        return list(self._skills)

    def get(self, name) -> Skill:
        if name not in self._skills:
            raise KeyError(f"unknown skill {name!r} (known: {', '.join(self._skills)})")
        return self._skills[name]

    def tools(self) -> list:
        return [s.tool() for s in self._skills.values()]

    def call(self, name, args=None, ctx=None) -> dict:
        t0 = time.time()

        def fail(code, msg):
            return dict(skill=name, success=False, failure_code=code, message=msg,
                        timings=dict(wall_s=round(time.time() - t0, 3)))
        if name not in self._skills:
            return fail("unknown_skill", f"unknown skill {name!r}; known: {', '.join(self._skills)}")
        sk = self._skills[name]
        args = dict(args or {})
        errs = validate(args, sk.parameters)
        if errs:
            return fail("invalid_arguments", "; ".join(errs))
        for k, p in sk.parameters.get("properties", {}).items():
            if k not in args and "default" in p:
                args[k] = p["default"]
        try:
            res = sk.fn(ctx, **args)
        except Exception as e:  # noqa: BLE001 - a tool call always returns a result
            r = fail("execution_error", f"{type(e).__name__}: {e}")
            r["traceback"] = traceback.format_exc()[-2000:]
            return r
        res = dict(res)
        res.setdefault("message", "")
        res.setdefault("failure_code", None if res.get("success") else "execution_error")
        res["skill"] = name
        res.setdefault("timings", {})["wall_s"] = round(time.time() - t0, 3)
        return res


# ------------------------------------------------------------------ minimal JSON-schema support
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
          "integer": int, "number": (int, float)}
_KEYS = {"type", "properties", "required", "items", "enum", "default", "description", "minimum", "maximum",
         "additionalProperties", "title", "examples"}


def _is(v, t):
    if t in ("integer", "number") and isinstance(v, bool):
        return False
    return isinstance(v, _TYPES[t])


def check_schema(s, path="$") -> list:
    """Structural check of the schema subset used here (draft-07 compatible)."""
    if not isinstance(s, dict):
        return [f"{path}: schema must be an object"]
    out = [f"{path}: unsupported keyword {k!r}" for k in s if k not in _KEYS]
    ts = s.get("type")
    for t in ts if isinstance(ts, list) else [ts] if ts else []:
        if t not in _TYPES:
            out.append(f"{path}: unknown type {t!r}")
    for k, sub in s.get("properties", {}).items():
        out += check_schema(sub, f"{path}.{k}")
    if isinstance(s.get("items"), dict):
        out += check_schema(s["items"], f"{path}[]")
    for r in s.get("required", []):
        if r not in s.get("properties", {}):
            out.append(f"{path}: required {r!r} not in properties")
    return out


def validate(v, s, path="$") -> list:
    """Errors of value v against schema s (subset: type, enum, required, properties,
    additionalProperties false, items, minimum, maximum)."""
    errs = []
    ts = s.get("type")
    if ts:
        tl = ts if isinstance(ts, list) else [ts]
        if not any(_is(v, t) for t in tl):
            return [f"{path}: expected {ts}, got {type(v).__name__}"]
    if "enum" in s and v not in s["enum"]:
        errs.append(f"{path}: {v!r} not in {s['enum']}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in s and v < s["minimum"]:
            errs.append(f"{path}: {v} < minimum {s['minimum']}")
        if "maximum" in s and v > s["maximum"]:
            errs.append(f"{path}: {v} > maximum {s['maximum']}")
    if isinstance(v, dict):
        props = s.get("properties", {})
        errs += [f"{path}: missing {r!r}" for r in s.get("required", []) if r not in v]
        for k, x in v.items():
            if k in props:
                errs += validate(x, props[k], f"{path}.{k}")
            elif s.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected {k!r}")
    if isinstance(v, list) and isinstance(s.get("items"), dict):
        for i, x in enumerate(v):
            errs += validate(x, s["items"], f"{path}[{i}]")
    return errs


# ------------------------------------------------------------------ default registry
REGISTRY = Registry()


def register(skill: Skill, replace=False) -> Skill:
    return REGISTRY.register(skill, replace)


def list_skills(kind=None) -> list:
    return REGISTRY.list(kind)


def get(name) -> Skill:
    return REGISTRY.get(name)


def call(name, args=None, ctx=None) -> dict:
    return REGISTRY.call(name, args, ctx)


def tools() -> list:
    return REGISTRY.tools()


def skill(name, description, **kw) -> Callable[[Callable[..., dict]], Callable[..., dict]]:
    """Decorator: @skill("go_home", "...", parameters={...}) def go_home(ctx): ..."""
    def deco(fn):
        register(Skill(name=name, description=description, fn=fn, **kw))
        return fn
    return deco


__all__ = ["Skill", "Registry", "REGISTRY", "FAILURE_CODES", "RESULT_BASE", "register", "list_skills", "get",
           "call", "tools", "skill", "validate", "check_schema"]
