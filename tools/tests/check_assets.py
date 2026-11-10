#!/usr/bin/env python3
"""Static check (quick tier): assets/ is what assets/gen_assets.py makes from assets/specs.yaml. Regenerates every object
into a temp dir and compares each file byte for byte with the committed one (and flags committed meshes / model.json the
generator no longer writes), then checks that every objects.yaml grasps file was made from the current mesh
(meta mesh_sha256). Needs trimesh: run it in the gz image (tools/run.sh test-quick does):

  docker run --rm -v "$PWD":/demo:ro -w /demo -e PYTHONPATH=/demo gz-kura-mujoco:latest python3 tools/tests/check_assets.py
"""
import filecmp
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from assets import ASSETS  # noqa: E402
from planning.grasps.candidates import mesh_sha256  # noqa: E402

A = str(ASSETS)
bad = []
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, os.path.join(A, "gen_assets.py"), "--out", tmp], check=True, stdout=subprocess.DEVNULL)
    made = sorted(os.path.relpath(os.path.join(d, f), tmp) for d, _, fs in os.walk(tmp) for f in fs)
    bad += [f"differs: {f}" for f in made if not os.path.exists(os.path.join(A, f))
            or not filecmp.cmp(os.path.join(tmp, f), os.path.join(A, f), shallow=False)]
    objs = {f.split(os.sep)[0] for f in made}
    committed = sorted(os.path.relpath(os.path.join(d, f), A) for o in objs for d, _, fs in os.walk(os.path.join(A, o))
                       for f in fs if f.endswith(".obj") or f == "model.json")
    bad += [f"not generated: {f}" for f in committed if f not in made]
y = yaml.safe_load(open(os.path.join(A, "objects.yaml")))["objects"]
for k, e in y.items():
    if e.get("grasps"):
        d = os.path.join(A, e.get("model", k))
        meta = json.loads(str(np.load(os.path.join(d, e["grasps"]))["meta"]))
        visual = json.load(open(os.path.join(d, "model.json")))["visual"]
        if meta.get("mesh_sha256") != mesh_sha256(os.path.join(d, visual)):
            bad.append(f"stale grasps: {k} {e['grasps']} (mesh_sha256 is not {visual}'s)")
print("\n".join(bad))
print(f"ASSETS_CHECK {'FAIL' if bad else 'PASS'} ({len(made)} generated files compared, {len(objs)} objects, "
      f"{sum(bool(e.get('grasps')) for e in y.values())} grasp files, {len(bad)} problems)")
sys.exit(1 if bad else 0)
