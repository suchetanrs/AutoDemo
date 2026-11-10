"""3D view of one perception call as a Rerun recording (.rrd), in the WORLD frame (rig base, z up, metres).

Generic: driven only by the estimator output (perception/pose/estimator.estimate_capture: instance key -> {ok, object,
model, T_obj, score, ...}) and the model dirs named in objects.yaml; no object names in this file. Logged entities:
  world/table                  the fitted table plane (estimate "_meta.floor") over the lightbox footprint
  world/objects/<key>          the posed mesh (model.json visuals, their colours) + a labelled box "<key> <score>"
  world/clouds/<cam>           each camera's depth cloud in world (coloured from its image, subsampled)
  world/cameras/<cam>          camera pose; .../image = pinhole with rgb + instance masks (segmentation ids)
  summary                      markdown table of every instance (pose, tilt, score, views) and the misses
Needs rerun-sdk (pinned in perception/docker/Dockerfile.pose, RERUN_VERSION; open the file with the SAME viewer version:
`pip install rerun-sdk==<version>` then `rerun file.rrd`).

  python -m perception.pose.rerun_view CAPTURE [--perception CAPTURE/perception.json] [--out CAPTURE/perceive.rrd]
re-creates the recording of an earlier perceive (its perception.json holds the "estimate"; masks in <dir>/masks).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image

from perception.pose import estimator as est
from perception.pose import grasp_pose as gp

MAX_CLOUD_PTS = 120000          # per camera (keeps a 3-camera .rrd at a few MB)


def _vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _u8(c):
    return np.clip(np.asarray(c, float) * 255, 0, 255).astype(np.uint8)


def write(capture, estimate, out_path, masks=None, specs=None, app_id="autodemo_perceive", title=None):
    """estimate: estimate_capture() output (or perception.json "estimate"); masks: <dir>/<cam>/<key>_mask.png (optional).
    -> out_path (written)."""
    import rerun as rr

    specs = specs or est.load_specs()[0]
    meta = estimate.get("_meta") or {}
    items = [(k, r) for k, r in estimate.items() if not k.startswith("_")]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rec = rr.RecordingStream(app_id, recording_id=os.path.basename(os.path.dirname(os.path.abspath(out_path))) or None)
    rec.save(out_path)
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # table plane over the lightbox footprint
    fl = meta.get("floor")
    L = gp.LIGHTBOX
    if fl:
        nx, ny, nz = fl["normal"]
        d = fl["d"]
        corners = [(x, y) for x, y in ((L["x"][0], L["y"][0]), (L["x"][1], L["y"][0]), (L["x"][1], L["y"][1]),
                                       (L["x"][0], L["y"][1]))]
        V = np.array([[x, y, -(d + nx * x + ny * y) / nz] for x, y in corners])
        rec.log("world/table", rr.Mesh3D(vertex_positions=V, triangle_indices=np.array([[0, 1, 2], [0, 2, 3]]),
                                         vertex_normals=np.tile([nx, ny, nz], (4, 1)),
                                         albedo_factor=[200, 200, 200, 90]), static=True)

    # posed meshes, one entity per instance
    for k, r in items:
        if not r.get("ok"):
            continue
        mdl = est.mesh(r.get("model") or specs[r["object"]]["model"])
        T = np.asarray(r["T_obj"], float)
        e = f"world/objects/{k}"
        rec.log(e, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), static=True)
        rec.log(f"{e}/mesh", rr.Mesh3D(vertex_positions=mdl.V, triangle_indices=mdl.F, vertex_normals=_vertex_normals(mdl.V, mdl.F),
                                       vertex_colors=_u8(mdl.C)), static=True)
        rec.log(f"{e}/box", rr.Boxes3D(centers=[mdl.centre], half_sizes=[mdl.size / 2], colors=[(255, 255, 0)],
                                       labels=[f"{k} {r.get('score', 0):.2f}"]), static=True)
    # mask class ids = objects.yaml order (colour = the model colour)
    classes = list(specs)
    ann = [rr.AnnotationInfo(id=0, label="background", color=(0, 0, 0, 0))]
    for i, k in enumerate(classes, 1):
        try:
            col = tuple(int(c) for c in _u8(est.mesh(specs[k]["model"]).C.mean(0)))
        except (OSError, KeyError, ValueError):
            col = (255, 0, 255)
        ann.append(rr.AnnotationInfo(id=i, label=k, color=col))
    rec.log("world/cameras", rr.AnnotationContext(ann), static=True)

    # cameras: pose, pinhole + image + masks, and their clouds in world
    for cam in meta.get("views") or gp.capture_cams(capture):
        c = gp.load_cam(capture, cam)
        h, w = c["color_hw"]
        T = c["T_world_color"]
        e = f"world/cameras/{cam}"
        rec.log(e, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), static=True)
        rec.log(f"{e}/image", rr.Pinhole(image_from_camera=np.asarray(c["Kc"], float), resolution=[w, h],
                                         camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.08), static=True)
        rgb = np.array(Image.open(os.path.join(capture, cam, "color.png")).convert("RGB"))
        rec.log(f"{e}/image/rgb", rr.Image(rgb), static=True)
        if masks and os.path.isdir(os.path.join(masks, cam)):
            ms = est.exclusive(est.load_masks(masks, cam))
            ids = np.zeros((h, w), np.uint16)
            for k, m in ms.items():
                cls = est.key_class(k, specs)
                if m.shape == (h, w) and cls in classes:
                    ids[m] = classes.index(cls) + 1
            rec.log(f"{e}/image/masks", rr.SegmentationImage(ids, opacity=0.5), static=True)
        P, uv = gp.depth_points(c)
        if len(P):
            sel = np.arange(len(P))[:: max(1, len(P) // MAX_CLOUD_PTS)]
            Pw = gp.to_world(c, P[sel])
            rec.log(f"world/clouds/{cam}", rr.Points3D(Pw, colors=rgb[uv[sel, 1], uv[sel, 0]], radii=0.0015), static=True)

    # summary
    rows = ["| instance | ok | x | y | z | yaw deg | tilt deg | score | views |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in items:
        p = r.get("pose") or {}
        rows.append(f"| {k} | {bool(r.get('ok'))} | {p.get('x', '')} | {p.get('y', '')} | {p.get('z', '')} | "
                    f"{p.get('yaw_deg', '')} | {r.get('tilt_deg', '')} | {r.get('score', '')} | "
                    f"{', '.join(v.split(':')[0] for v in r.get('views') or [])} |" + (f" {r['error']}" if r.get("error") else ""))
    head = f"# {title or 'perceive'}\n\ncapture `{capture}`, backend {meta.get('backend')}, estimate {meta.get('total_s')} s\n\n"
    rec.log("summary", rr.TextDocument(head + "\n".join(rows), media_type=rr.MediaType.MARKDOWN), static=True)
    rec.flush(blocking=True)
    rec.disconnect()
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--perception", help="perception.json with an 'estimate' (default CAPTURE/perception.json)")
    ap.add_argument("--masks", help="mask dir (default: <perception.json dir>/masks)")
    ap.add_argument("--out", help="default CAPTURE/perceive.rrd")
    a = ap.parse_args()
    pj = a.perception or os.path.join(a.capture, "perception.json")
    js = json.load(open(pj))
    estimate = js.get("estimate") or js
    print(write(a.capture, estimate, a.out or os.path.join(a.capture, "perceive.rrd"),
                masks=a.masks or os.path.join(os.path.dirname(pj), "masks")))


if __name__ == "__main__":
    main()
