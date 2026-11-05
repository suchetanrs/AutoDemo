#!/usr/bin/env python3
"""Task 7: the closed loop must not use sim ground truth. Fails (exit 1) if any given source file's
code (docstrings and comments stripped, string literals kept) mentions a sim GT / sim-state API:
pose topics, the scorer's files, label maps, the gz Python bindings or gz pose services.

  check_no_gt.py FILE...
"""
import ast
import re
import sys

PATTERNS = [r"dynamic_pose", r"pose/info", r"object_poses", r"\bgt/", r"[\"']gt[\"']", r"labels_map",
            r"(?<!perception\.)segmentation", r"set_pose", r"scene_state", r"table_clean_score", r"\bgz\.(msgs|transport)",
            r"from gz\b", r"import gz\b", r"\.pose\(", r"sim\.pose", r"/world/"]


def code_of(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return ast.unparse(tree)          # comments are gone too


def main():
    bad = 0
    for path in sys.argv[1:]:
        hits = []
        for i, line in enumerate(code_of(path).splitlines(), 1):
            for p in PATTERNS:
                if re.search(p, line):
                    hits.append(f"  {p!r}: {line.strip()[:120]}")
        print(f"{'FAIL' if hits else 'PASS'}  no sim GT API in {path}" + ("".join("\n" + h for h in hits)))
        bad += bool(hits)
    print(f"GT_CHECK {'FAIL' if bad else 'PASS'} ({len(sys.argv) - 1 - bad}/{len(sys.argv) - 1} files clean)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
