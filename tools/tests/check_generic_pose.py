"""Static check (batch GP): step 1's estimator code has no object names and no per-object branches.

  python3 tools/tests/check_generic_pose.py

Fails if any objects.yaml key or model dir name (plate, bowl, vial, ...) appears as a word in GENERIC (estimator, capture
I/O, overlays, Rerun view; code and comments), i.e. a new asset needs only a model dir + an objects.yaml entry. Also
fails if a removed step-1 module (the old hand fits) is back. Also checks that every objects.yaml
entry has a model dir with model.json and its visual mesh(es), and a known symmetry."""
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENERIC = [os.path.join(ROOT, "perception", *p) for p in (("pose", "estimator.py"), ("pose", "rgbd.py"), ("pose", "overlay.py"), ("pose", "mask_check.py"),
                                                           ("pose", "rerun_view.py"), ("capture_io.py",))]
REMOVED = [os.path.join(ROOT, "perception", "pose", f) for f in ("grasp_pose.py", "vial_pose.py", "grasp_render.py")]
sys.path.insert(0, ROOT)
from assets import ASSETS  # noqa: E402
MODELS = str(ASSETS)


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
        pp = v.get("pose_part")
        if pp and (not pp.get("mesh") or not os.path.exists(os.path.join(d, pp["mesh"])) or not pp.get("prompt")):
            problems.append(f"{k}: pose_part needs an existing mesh in {d} and a prompt")
        sym = v.get("symmetry", "none")
        if not (sym in ("none", "z_continuous") or (isinstance(sym, dict) and int(sym.get("z_discrete", 0)) >= 2)):
            problems.append(f"{k}: unknown symmetry {sym}")
    for f in GENERIC:
        src = open(f).read()
        for n in sorted(names):
            for i, ln in enumerate(src.splitlines(), 1):
                if re.search(rf"\b{re.escape(n)}s?\b", ln, re.IGNORECASE):
                    problems.append(f"{os.path.relpath(f, ROOT)}:{i}: object name '{n}': {ln.strip()[:100]}")
    problems += [f"removed step-1 module is back: {os.path.relpath(f, ROOT)}" for f in REMOVED if os.path.exists(f)]
    for p in problems:
        print("FAIL", p)
    print(f"check_generic_pose: {'PASS' if not problems else 'FAIL'} ({len(names)} object/model names in {len(GENERIC)} files, "
          f"{len(y['objects'])} objects.yaml entries, {len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
