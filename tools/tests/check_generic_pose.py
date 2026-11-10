"""Static check (batch GP): the generic pose estimator has no object names and no per-object branches.

  python3 tools/tests/check_generic_pose.py

Fails if any objects.yaml key or model dir name (plate, bowl, vial, ...) appears as a word in perception/pose/estimator.py
(code and comments), i.e. a new asset needs only a model dir + an objects.yaml entry. Also checks that every objects.yaml
entry has a model dir with model.json and its visual mesh(es), and a known symmetry."""
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EST = os.path.join(ROOT, "perception", "pose", "estimator.py")
MODELS = os.path.join(ROOT, "perception", "object_models")


def main():
    y = yaml.safe_load(open(os.path.join(MODELS, "objects.yaml")))
    names, problems = set(), []
    for k, v in y["objects"].items():
        v = v or {}
        names |= {k, v.get("model", k)}
        d = os.path.join(MODELS, v.get("model", k))
        if not os.path.exists(os.path.join(d, "model.json")):
            problems.append(f"{k}: no {d}/model.json")
            continue
        meta = json.load(open(os.path.join(d, "model.json")))
        for part in meta.get("visuals") or [dict(mesh=meta.get("visual"))]:
            if not part.get("mesh") or not os.path.exists(os.path.join(d, part["mesh"])):
                problems.append(f"{k}: visual mesh {part.get('mesh')} missing")
        sym = v.get("symmetry", "none")
        if not (sym in ("none", "z_continuous") or (isinstance(sym, dict) and int(sym.get("z_discrete", 0)) >= 2)):
            problems.append(f"{k}: unknown symmetry {sym}")
    src = open(EST).read()
    for n in sorted(names):
        for i, ln in enumerate(src.splitlines(), 1):
            if re.search(rf"\b{re.escape(n)}s?\b", ln, re.IGNORECASE):
                problems.append(f"estimator.py:{i}: object name '{n}': {ln.strip()[:100]}")
    for p in problems:
        print("FAIL", p)
    print(f"check_generic_pose: {'PASS' if not problems else 'FAIL'} ({len(names)} object/model names, "
          f"{len(y['objects'])} objects.yaml entries, {len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
