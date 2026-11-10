"""Planning-scene objects from perception (numpy only): each detected object = its asset's convex collision pieces
(assets/<class>/model.json "collision", object frame) at the detected pose; the table = a box whose top is the
perceived table height, over the lightbox's inner area (planning/robot_description/rig_geometry.json)."""
import functools
import json
import statistics

import numpy as np

from assets import ASSETS
from planning.piperx_kin import GEOMETRY

TABLE_ID = "table"
TABLE_THICKNESS = 0.02


def load_obj(path):
    """Triangle mesh (V (N, 3), F (M, 3)) of an OBJ file (polygons fanned into triangles)."""
    V, F = [], []
    for line in open(path):
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(x) for x in s[1:4]])
        elif s[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in s[1:]]
            F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F, int)


@functools.lru_cache(maxsize=None)
def asset_meshes(cls):
    """Collision pieces [(V, F)] of the asset `cls` (model dir assets/<cls>/)."""
    d = ASSETS / cls
    meta = json.loads((d / "model.json").read_text())
    return tuple(load_obj(d / c) for c in meta["collision"])


def table_z(facts):
    """Table height from the perception scene facts: results.table_z, else the median of the per-object table_z values;
    None if neither is there."""
    res = (facts or {}).get("results") or {}
    if isinstance(res.get("table_z"), (int, float)):
        return float(res["table_z"])
    zs = [float(v["table_z"]) for v in res.values() if isinstance(v, dict) and isinstance(v.get("table_z"), (int, float))]
    return statistics.median(zs) if zs else None


def table_box(z):
    """(pose, size) of the table box with its top at z."""
    x, y = GEOMETRY["lightbox_inner"]["x"], GEOMETRY["lightbox_inner"]["y"]
    centre = (float(np.mean(x)), float(np.mean(y)), z - TABLE_THICKNESS / 2)
    return centre + (1.0, 0.0, 0.0, 0.0), (x[1] - x[0], y[1] - y[0], TABLE_THICKNESS)


def detections(msg):
    """vision_msgs/Detection3DArray -> [(id, class, pose (x, y, z, qw, qx, qy, qz))]."""
    out = []
    for d in msg.detections:
        if not d.results:
            continue
        h = d.results[0]
        p = h.pose.pose
        out.append((d.id, h.hypothesis.class_id, (p.position.x, p.position.y, p.position.z,
                                                  p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)))
    return out
