"""GraspGen-X grasps for one object model mesh -> grasps .npz in OUR TCP convention (run in the GraspGen-X venv, GPU).

Input: an object model dir (assets/<model>/, mesh = model.json "visual") or an objects.yaml key, and a
GraspGen-X gripper dir (planning/grasps/graspgenx_gripper.py). Diffusion sampler of GraspGen-X's mesh demo
(scripts/demo_object_mesh.py: surface samples centred on their mean, GraspGenXSampler.run_inference), `--passes` passes of
`--num_grasps` candidates each, ALL candidates kept with their discriminator score (no threshold, no top-k).

Output .npz (sorted by score, best first):
  T_obj_tcp (N,4,4)  TCP pose in the object mesh frame: X = jaw opening, Y = Z x X, Z = approach; the tips are 18 mm
                     past the TCP (planning/robot_description piper_x tcp)
  score (N,)         GraspGen-X discriminator confidence 0..1
  width (N,)         jaw gap at contact [m] (planning/grasps/geometry.py; GraspGen-X predicts no width), NaN = nothing
                     between the jaws
  meta               JSON string: method, gripper, mesh, commits, parameters

  cd ~/autodemo && ThirdParty/graspgenx/src/.venv/bin/python -m planning.grasps.graspgenx_generate --object <key> \
      --gripper_dir ~/graspgenx_out/x_grippers/piperx --out ~/graspgenx_out/grasps_graspgenx.npz
  (GraspGen-X checkout + venv: ThirdParty/graspgenx/MANIFEST, `ThirdParty/fetch.sh graspgenx`)
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import trimesh
import yaml

from assets import ASSETS
from planning.grasps.candidates import mesh_sha256
from planning.grasps.geometry import GraspGeometry, load_model
from planning.grasps.gripper import ParallelGripper

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = str(ASSETS)


def model_dir_of(obj):
    cfg = yaml.safe_load(open(os.path.join(MODELS, "objects.yaml")))["objects"]
    return os.path.join(MODELS, (cfg.get(obj) or {}).get("model", obj))


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model_dir")
    src.add_argument("--object", help="key in assets/objects.yaml")
    ap.add_argument("--gripper_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graspgenx", default=os.path.join(REPO, "ThirdParty", "graspgenx", "src"),
                    help="GraspGen-X checkout (ThirdParty/fetch.sh graspgenx)")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--num_grasps", type=int, default=400, help="diffusion candidates per pass")
    ap.add_argument("--num_points", type=int, default=3500, help="mesh surface samples (the demo's default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tcp_z", type=float, default=None,
                    help="gripper dir without our 'autodemo' key (e.g. GraspGen-X's piper_hand): our TCP this far along its "
                         "approach axis (= its fingertip - 0.018)")
    a = ap.parse_args()

    import torch
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.x_grippers import get_gripper_info
    import sys
    sys.path.insert(0, os.path.join(a.graspgenx, "scripts"))
    from demo_object_pc import _resolve_default_checkpoints, load_model_cfg

    mdir = os.path.abspath(a.model_dir or model_dir_of(a.object))
    meta_obj = json.load(open(os.path.join(mdir, "model.json")))
    mesh_path = os.path.join(mdir, meta_obj["visual"])
    mesh = trimesh.load(mesh_path, force="mesh")
    gdir = os.path.abspath(os.path.expanduser(a.gripper_dir))
    gcfg = json.load(open(os.path.join(gdir, "config.json")))
    T_ct = np.array(gcfg.get("autodemo", {}).get("T_canonical_tcp", np.eye(4)))
    if a.tcp_z is not None:
        T_ct = np.eye(4)
        T_ct[2, 3] = a.tcp_z

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ck = _resolve_default_checkpoints()
    cfg = load_model_cfg(os.path.join(ck, "gen"), os.path.join(ck, "dis"), None, None)
    ginfo = get_gripper_info(os.path.dirname(gdir), os.path.basename(gdir))
    sampler = GraspGenXSampler(cfg, gripper_info=ginfo)
    G, S = [], []
    t0 = time.time()
    for k in range(a.passes):
        xyz, _ = trimesh.sample.sample_surface(mesh, a.num_points, seed=a.seed + k)
        c = xyz.mean(0)
        g, s = GraspGenXSampler.run_inference(xyz - c, sampler, grasp_threshold=0.0, num_grasps=a.num_grasps,
                                              topk_num_grasps=-1, min_grasps=1, max_tries=1, remove_outliers=False)
        g, s = g.cpu().numpy().astype(float), s.cpu().numpy().astype(float)
        g[:, 3, :] = [0, 0, 0, 1]
        g[:, :3, 3] += c
        G.append(g)
        S.append(s)
    dt = time.time() - t0
    G, S = np.concatenate(G), np.concatenate(S)
    T = G @ T_ct                                                    # canonical-frame pose -> TCP pose
    o = np.argsort(-S)
    T, S = T[o], S[o]
    geo = GraspGeometry(ParallelGripper(), mesh, load_model(mdir)[2])
    W = np.array([np.nan if (j := geo.jaw(t))["width"] is None else j["width"] for t in T])
    meta = dict(method="graspgenx", sampler="diffusion (demo_object_mesh)", passes=a.passes, num_grasps=a.num_grasps,
                num_points=a.num_points, seed=a.seed, inference_s=round(dt, 2),
                graspgenx_commit=git_head(a.graspgenx),
                checkpoint=os.path.relpath(ck, a.graspgenx), checkpoint_commit=git_head(os.path.dirname(ck)),
                gripper=os.path.basename(gdir), gripper_config=gcfg, T_canonical_tcp=T_ct.tolist(), mesh=os.path.relpath(mesh_path, REPO),
                mesh_sha256=mesh_sha256(mesh_path),
                frame="object mesh frame (model.json frame); T = TCP pose: X jaw opening, Z approach, tips 18 mm past TCP",
                width="jaw gap at contact [m], planning/grasps/geometry.py; NaN = nothing between the jaws")
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, T_obj_tcp=T.astype(np.float32), score=S.astype(np.float32), width=W.astype(np.float32),
                        meta=json.dumps(meta))
    print(f"{len(S)} grasps in {dt:.1f} s, score {S.min():.3f}..{S.max():.3f} (median {np.median(S):.3f}), "
          f"width nan {int(np.isnan(W).sum())} -> {out}")


if __name__ == "__main__":
    main()
