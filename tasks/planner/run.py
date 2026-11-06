"""Planner episode (MoveIt image, next to a running sim + bridge + perception service):

  python3 -m tools.entry [--backend sim|real] planner [--backend mock|claude] [--out DIR] [--max-turns 40] [--no-unpause] [--goal TEXT]

One process for the whole episode: one SkillContext (one camera + robot backend, one MoveIt / Loop) serves every skill
call, so MoveIt starts once. Writes OUT/transcript.json (rewritten every turn), OUT/planner_summary.json and
OUT/skills/<NN>_<skill>/ (captures, traces); at the end releases a waiting scorer with LOOP_END (as
`skills.cli end`). Exit 0 when the planner finished with a final message.
"""
import argparse
import json
import os
import time

from tasks.skills import SkillContext, registry

from .agent import run_agent
from .prompts import GOAL, GOAL_VIALS, SYSTEM, SYSTEM_VIALS


def make_model(backend):
    if backend == "claude":
        from .claude_model import ClaudeModel
        return ClaudeModel()
    from .mock_model import MockPlannerModel
    return MockPlannerModel()


def main(argv, camera, robot):
    ap = argparse.ArgumentParser(prog="planner")
    ap.add_argument("--backend", choices=("mock", "claude"), default=os.environ.get("PLANNER_BACKEND", "mock"))
    ap.add_argument("--out", default=os.environ.get("PLANNER_OUT", "output/planner"))
    ap.add_argument("--max-turns", type=int, default=40)
    vials = os.environ.get("AUTODEMO_SCENE") == "vials"
    ap.add_argument("--goal", default=GOAL_VIALS if vials else GOAL)
    ap.add_argument("--no-unpause", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ctx = SkillContext(camera, robot, out_root=os.path.join(a.out, "skills"))
    model = make_model(a.backend)
    t0 = time.time()
    s = dict(stop="crashed")
    try:
        s = run_agent(model, registry.tools(), lambda name, inp: registry.call(name, inp, ctx), system=SYSTEM_VIALS if vials else SYSTEM,
                      goal=a.goal, max_turns=a.max_turns, transcript_path=os.path.join(a.out, "transcript.json"),
                      log=ctx.say, meta=dict(backend=a.backend))
    except Exception as e:  # noqa: BLE001 - always release the scorer
        s = dict(stop=f"crashed: {type(e).__name__}: {e}")
        raise
    finally:
        s["wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(a.out, "planner_summary.json"), "w") as f:
            json.dump(s, f, indent=1)
        for _ in range(3):          # the status topic is best effort: repeat
            robot.status("[loop] LOOP_END " + json.dumps({"verdict": f"planner: {s['stop']}"}))
            robot.sleep(0.3)
    print(json.dumps({k: s[k] for k in ("stop", "turns", "wall_s") if k in s}), flush=True)
    return 0 if s.get("stop") == "end_turn" else 1

