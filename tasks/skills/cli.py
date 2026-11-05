"""Skill CLI (`./run.sh skill ...`, runs in the MoveIt image against a running sim + bridge + perception
service, e.g. `./run.sh skill-sim`):

  python3 -m tasks.skills.cli list                    names, kinds, one-line descriptions
  python3 -m tasks.skills.cli specs                   full specs (parameters, returns, pre/postconditions) as JSON
  python3 -m tasks.skills.cli tools                   LLM tool definitions (Anthropic `tools` format) as JSON
  python3 -m tasks.skills.cli call NAME ['{"max_attempts": 2}'] [--out DIR] [--result FILE] [--no-unpause]
  python3 -m tasks.skills.cli end [--label TEXT]      tell a waiting scorer that the episode is over
                                                (status line "[loop] LOOP_END {...}", `./run.sh skill-test`)
call prints the result JSON (last stdout line) and exits 0 on success, 1 on failure.
"""
import argparse
import json
import os
import sys

from . import registry
from .context import SkillContext


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skills")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("specs")
    sub.add_parser("tools")
    c = sub.add_parser("call")
    c.add_argument("name")
    c.add_argument("args", nargs="?", default=os.environ.get("SKILL_ARGS") or "{}",
                   help="JSON object of arguments (default $SKILL_ARGS or {})")
    c.add_argument("--out", default=None, help="output root (default $SKILL_OUT or output/skills)")
    c.add_argument("--result", default=None, help="also write the result JSON here")
    c.add_argument("--no-unpause", action="store_true", help="never unpause the world (another process starts it)")
    e = sub.add_parser("end")
    e.add_argument("--label", default="skills")
    e.add_argument("--no-unpause", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for s in registry.list_skills():
            print(f"{s.name:28s} {s.kind:10s} {s.description.split('. ')[0]}")
        return 0
    if a.cmd == "specs":
        print(json.dumps([s.spec() for s in registry.list_skills()], indent=1))
        return 0
    if a.cmd == "tools":
        print(json.dumps(registry.tools(), indent=1))
        return 0
    ctx = SkillContext(out_root=getattr(a, "out", None), unpause=not a.no_unpause)
    if a.cmd == "end":
        ctx.say(f"{a.label}: done")
        b = ctx.bridge()
        for _ in range(3):          # the status topic is best effort: repeat
            b.send({"cmd": "status", "text": "[loop] LOOP_END " + json.dumps({"verdict": a.label})})
            b.wait_sim(0.3)
        return 0
    res = registry.call(a.name, json.loads(a.args), ctx)
    js = json.dumps(res)
    if a.result:
        os.makedirs(os.path.dirname(os.path.abspath(a.result)), exist_ok=True)
        with open(a.result, "w") as f:
            json.dump(res, f, indent=1)
    print(js, flush=True)
    return 0 if res.get("success") else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)        # rclpy / MoveItPy teardown can hang (as table_clean_loop)
