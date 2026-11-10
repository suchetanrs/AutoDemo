#!/usr/bin/env python3
"""Static layer check: perception/, planning/, execution/ and tasks/ must not import simulation/ or real_rig/
(the backend is picked at the entry point, tools/entry.py); perception/ must not import planning/ either (camera poses
come from tf); planning/ imports none of perception/, execution/, tasks/ (it talks ROS 2) and names no task or object
(no task words anywhere in planning/ except the rig's own description data, robot_description/). Parses every import
(also inside functions) and flags path strings naming those folders in code (comments and docstrings ignored).

  python3 tools/tests/check_layers.py        -> PASS/FAIL per file, exit 0 = clean
"""
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LAYERS = ("perception", "planning", "execution", "tasks")
FORBIDDEN = ("simulation", "real_rig")
EXTRA = {"perception": ("planning",), "planning": ("perception", "execution", "tasks")}
TASK_WORDS = re.compile(r"\b(vials?|dish(es)?|racks?|trays?|caps?|plates?|bowls?|cups?|tubs?|table_clean)\b", re.I)
TASK_WORDS_SKIP = ("planning/robot_description/",)


def task_words():
    """Task / object words in planning/ (any text file, comments included)."""
    out = []
    for p in sorted((ROOT / "planning").rglob("*")):
        rel = str(p.relative_to(ROOT))
        if not p.is_file() or rel.startswith(TASK_WORDS_SKIP) or "__pycache__" in rel or p.suffix not in (
                ".py", ".md", ".yaml", ".srdf", ".txt", ".msg", ".srv", ".action", ".json", ".xml", "") :
            continue
        for k, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            m = TASK_WORDS.search(line)
            if m:
                out.append(f"{rel}:{k}: '{m.group(0)}'")
    return out


def problems(path, forbidden=FORBIDDEN):
    tree = ast.parse(path.read_text())
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out = []
    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            mods = [n.module]
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("import_module", "__import__") \
                and n.args and isinstance(n.args[0], ast.Constant):
            mods = [str(n.args[0].value)]
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            if any((f"{f}/" in n.value and not n.value.startswith(f"/{f}/")) or f'"{f}"' in n.value  # /<name>/...: a ROS name
                   for f in forbidden):
                out.append(f"line {n.lineno}: path string {n.value[:60]!r}")
        out += [f"line {n.lineno}: imports {m}" for m in mods if m.split(".")[0] in forbidden]
    return out


def main():
    bad = n = 0
    for layer in LAYERS:
        for p in sorted((ROOT / layer).rglob("*.py")):
            n += 1
            pr = problems(p, FORBIDDEN + EXTRA.get(layer, ()))
            bad += bool(pr)
            if pr:
                print(f"FAIL  {p.relative_to(ROOT)}\n  " + "\n  ".join(pr))
    words = task_words()
    for w in words:
        print(f"FAIL  task word in planning/: {w}")
    print(f"LAYER_CHECK {'FAIL' if bad or words else 'PASS'} ({n - bad}/{n} files in {', '.join(LAYERS)} free of "
          f"{', '.join(FORBIDDEN)}; perception also of planning, planning of perception/execution/tasks; "
          f"{len(words)} task words in planning/)")
    return 1 if bad or words else 0


if __name__ == "__main__":
    sys.exit(main())
