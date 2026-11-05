"""Real-Claude backend (optional, `--backend claude`): the same create() interface as MockPlannerModel, backed
by the Anthropic Messages API. Needs the `anthropic` package (not in the MoveIt image: `pip install anthropic`)
and credentials the SDK resolves itself (ANTHROPIC_API_KEY, or a profile from `ant auth login`). No key is ever
read or stored here. Not used by the regression tiers (mock).
"""
from __future__ import annotations

import os

MODEL = os.environ.get("PLANNER_CLAUDE_MODEL", "claude-opus-5-5")


class ClaudeModel:
    def __init__(self, model=MODEL, effort=os.environ.get("PLANNER_CLAUDE_EFFORT", "medium"), max_tokens=16000):
        import anthropic            # lazy: only this backend needs the SDK
        self.client = anthropic.Anthropic()
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens

    def create(self, system, tools, messages):
        kw = dict(model=self.name, max_tokens=self.max_tokens, system=system, tools=tools, messages=messages,
                  thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        try:        # server-side refusal fallback (routed by refusal category)
            resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        except TypeError:           # older SDK without the `fallbacks` argument
            resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                    extra_body={"fallbacks": "default"}, **kw)
        # blocks go back unchanged (thinking blocks included) on the next request; dicts keep the transcript JSON
        content = [b.model_dump(exclude_none=True) for b in resp.content]
        stop = resp.stop_reason
        if stop == "refusal":
            content = content + [{"type": "text", "text": f"[refused: {getattr(resp, 'stop_details', None)}]"}]
        return {"content": content, "stop_reason": stop,
                "usage": resp.usage.model_dump(exclude_none=True) if resp.usage else None}
