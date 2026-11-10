"""Grasp candidates at run time (step 2): an object's offline grasps -> world TCP poses at its step-1 pose -> task rule
-> ranked list for MoveIt (IK, planning-scene collisions and paths are MoveIt's). numpy + yaml only (MoveIt image).

The grasp file of an object is `grasps:` of its assets/objects.yaml entry, in its model dir (format:
README.md "Grasps .npz format"; TCP pose in the mesh frame); a file whose meta `mesh_sha256` is not the model's
visual mesh is refused (stale grasps after a mesh change). A rule is a dict, every key optional:
  z          (lo, hi)  pad centre height along the object's z axis [m, object frame]
  com        max distance of the pad centre from model.json `com` [m] (also ranks by that distance)
  axis_deg   (lo, hi)  angle between the approach and the object's z axis [deg]
  jaw_deg    min angle between the jaw (closing) axis and the object's z axis [deg]
  elev_deg   (lo, hi)  approach angle below the horizontal, world [deg] (90 = straight down)
  heading_max  max |approach heading - heading from the arm base to the object|, world [deg]
  reach_elev preferred approach: from the arm base toward the object, this far below the horizontal [deg]
  max        keep the best N;  twins: also the same grasp turned 180 deg about the approach (symmetric jaws)
Rank (low first): (1 - score) + angle to the preferred approach / 90 deg [+ pad centre to CoM / 5 cm with `com`].

  for c in candidates("<objects.yaml key>", T_obj, dict(com=0.01, axis_deg=(70, 110)), arm="right"):
      c["T"], c["width"], c["label"], c["z"]
"""
import functools
import hashlib
import json
import math
import os

import numpy as np
import yaml

from assets import ASSETS
from planning import piperx_kin as pk

MODELS = str(ASSETS)
PAD_Z = pk.Rig().finger_pad("left")["z_mid"]        # pad centre along the approach, TCP frame (same finger both arms)
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])               # 180 deg about the approach (TCP z)


@functools.lru_cache(maxsize=None)
def objects_yaml():
    with open(os.path.join(MODELS, "objects.yaml")) as f:
        return yaml.safe_load(f)


def graspable(scene):
    """objects.yaml keys of a scene that have a grasps file (the pickable ones), in the scene's order."""
    y = objects_yaml()
    return tuple(o for o in y["scenes"][scene] if y["objects"][o].get("grasps"))


def mesh_sha256(path):
    """sha256 of a mesh file without its comment lines (an OBJ header naming a path does not change it)."""
    with open(path, "rb") as f:
        return hashlib.sha256(b"".join(ln for ln in f if not ln.startswith(b"#"))).hexdigest()


@functools.lru_cache(maxsize=None)
def load(obj):
    """(T_obj_tcp (N,4,4), score (N,), width (N,), pad centres (N,3), com (3,) or None) of an objects.yaml key."""
    e = objects_yaml()["objects"][obj]
    d = os.path.join(MODELS, e.get("model", obj))
    g = np.load(os.path.join(d, e["grasps"]))
    with open(os.path.join(d, "model.json")) as f:
        model = json.load(f)
    com = model.get("com")
    if json.loads(str(g["meta"])).get("mesh_sha256") != mesh_sha256(os.path.join(d, model["visual"])):
        raise ValueError(f"{obj}: {e['grasps']} was not made from {model['visual']} (mesh_sha256): regenerate the grasps")
    T = g["T_obj_tcp"].astype(float)
    return T, g["score"].astype(float), g["width"].astype(float), T[:, :3, 3] + PAD_Z * T[:, :3, 2], \
        None if com is None else np.array(com, float)


def _deg(c):
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def candidates(obj, T_obj, rule, arm=None):
    """World grasps of obj at pose T_obj (4x4) passing `rule`, best first: [dict(label, T, width, score, z, cost)]."""
    T, score, width, pc, com = load(obj)
    T_obj = np.asarray(T_obj, float)
    Tw = T_obj @ T
    app, jaw = Tw[:, :3, 2], Tw[:, :3, 0]
    ax = T_obj[:3, 2]
    ok = np.isfinite(width)
    if "z" in rule:
        ok &= (pc[:, 2] >= rule["z"][0]) & (pc[:, 2] <= rule["z"][1])
    cost = 1.0 - score
    if "com" in rule and com is not None:
        d_com = np.linalg.norm(pc - com, axis=1)
        ok &= d_com <= rule["com"]
        cost = cost + d_com / 0.05
    if "axis_deg" in rule:
        a = _deg(app @ ax)
        ok &= (a >= rule["axis_deg"][0]) & (a <= rule["axis_deg"][1])
    if "jaw_deg" in rule:
        a = _deg(np.abs(jaw @ ax))
        ok &= a >= rule["jaw_deg"]
    elev = np.degrees(np.arcsin(np.clip(-app[:, 2], -1, 1)))
    if "elev_deg" in rule:
        ok &= (elev >= rule["elev_deg"][0]) & (elev <= rule["elev_deg"][1])
    if arm is not None:
        to = T_obj[:2, 3] - np.asarray(pk.GEOMETRY["arm_base"][arm][:2])
        h0 = math.atan2(to[1], to[0])
        if "heading_max" in rule:
            dh = np.degrees(np.abs((np.arctan2(app[:, 1], app[:, 0]) - h0 + math.pi) % (2 * math.pi) - math.pi))
            ok &= (dh <= rule["heading_max"]) | (np.hypot(app[:, 0], app[:, 1]) < 1e-6)
        if "reach_elev" in rule:
            e = math.radians(rule["reach_elev"])
            pref = np.array([math.cos(e) * math.cos(h0), math.cos(e) * math.sin(h0), -math.sin(e)])
            cost = cost + _deg(app @ pref) / 90.0
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(cost[idx], kind="stable")][:rule.get("max")]
    out = []
    for i in idx:
        c = dict(label=f"g{i}", T=Tw[i], width=float(width[i]), score=float(score[i]), z=float(pc[i, 2]),
                 cost=round(float(cost[i]), 3))
        out.append(c)
        if rule.get("twins"):
            out.append(dict(c, label=f"g{i}_flipped", T=Tw[i] @ FLIP))
    return out
