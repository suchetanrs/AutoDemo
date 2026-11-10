"""HTTP perception service (stdlib only on top of the segmenter). One model, one request at a time.

  python -m perception.service.server [--model gdino-base+sam2.1-large+siglip] [--port 47200]

GET  /health                -> {"model", "device", "ok"}
POST /segment               {"rgb_npy_b64" | "rgb_png_b64", "prompts"?: {obj: [phrases]}}
                            -> {"objects": {obj: {"mask_npy_b64" (np.packbits of the HxW mask, see client.py),
                                "shape", "score", "mask_score", "box", "phrase"}}, "timings", "model"}
POST /segment_capture       {"capture_dir", "out_dir", "cams"?, "prompts"?} (paths as seen in this container,
                            /demo = repo root) -> writes <out>/<cam>/{<obj>_mask.png,detections.json,
                            overlay.png} and returns the detections (no masks inline)
POST /perceive              (task 7; needs the grasp image, autodemo-perception-grasp) {"capture_dir", "out_dir",
                            "render"?: true} -> segments into <out>/masks, estimates poses / grasps / bin drop
                            point (grasp_pose.estimate_all, no IK check) + "in_bin", "supported_by", "supports" per
                            plate / bowl / cup, writes <out>/perception.json (+ renders) and returns
                            {"results", "relations" (task S: on_top_of), "detections", "timings"}
POST /perceive_vials        (task D; grasp image) {"capture_dir", "out_dir", "zoom"?} -> segments with the vial prompts (cap / dish
                            instances) into <out>/masks, estimates tubes, rack slots, dishes, tray (perception/pose/vial_pose.py),
                            writes <out>/perception.json, returns {"results", "detections", "timings"}
POST /estimate              (batch GP; pose image) one view, one object: {"rgb_png_b64", "depth_npy_b64" (HxW float32 m,
                            registered to rgb), "K", "mask_png_b64", "mesh" (model dir or objects.yaml key), "T_world_cam"?,
                            "backend"?} -> perception/pose/estimator.estimate_pose result (T_obj, score, hypotheses, ...)
Pose backend of /perceive and /perceive_vials: "backend" in the request, else $AUTODEMO_POSE_BACKEND, else "foundationpose"
in the pose image (DEFAULT since GP2) / "legacy" (the hand fits above) in an image without FoundationPose. Any other value (foundationpose | cpu) = the generic path: segment with perception/object_models/
objects.yaml prompts -> perception/pose/estimator.estimate_capture (every instance, any mesh) -> perception/pose/relations
(table_results / vials_results: the SAME result dicts) + overlays of the posed meshes (<out>/overlay_<cam>.png) + a Rerun
recording <out>/perceive.rrd (perception/pose/rerun_view.py; "rerun": false or AUTODEMO_RERUN=0 skips it; path in "rerun").
"""
import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from perception.capture_io import segment_capture
from perception.segmentation.segmenter import make_segmenter

LOCK = threading.Lock()
SEG = None
# Pose backend (GP2: the generic estimator is the DEFAULT): $AUTODEMO_POSE_BACKEND, else "foundationpose" when the
# FoundationPose image is running (FOUNDATIONPOSE_DIR exists), else "legacy" (hand fits; the laptop's grasp image)
BACKEND = os.environ.get("AUTODEMO_POSE_BACKEND") or (
    "foundationpose" if os.path.isdir(os.environ.get("FOUNDATIONPOSE_DIR", "/opt/FoundationPose")) else "legacy")
RERUN = os.environ.get("AUTODEMO_RERUN", "1") == "1"     # generic path: <out>/perceive.rrd per call (rerun-sdk)


def decode_rgb(req):
    if "rgb_npy_b64" in req:
        return np.load(io.BytesIO(base64.b64decode(req["rgb_npy_b64"])), allow_pickle=False)
    return np.array(Image.open(io.BytesIO(base64.b64decode(req["rgb_png_b64"]))).convert("RGB"))


def dets_of(seg):
    return {cam: {o: {k: d[k] for k in ("score", "pixels", "box")} for o, d in r["objects"].items()} for cam, r in seg.items()}


def perceive_generic(req, scene, backend):
    """segment (objects.yaml) -> estimate_capture -> relations adapter; same dicts as the legacy endpoints."""
    from perception.capture_io import segment_objects
    from perception.pose import estimator, relations
    from perception.pose.overlay import render_capture
    t0 = time.time()
    cap, out = req["capture_dir"], req["out_dir"]
    specs, scenes = estimator.load_specs()
    objs = scenes[scene]
    masks = os.path.join(out, "masks")
    seg = segment_objects(SEG, cap, masks, objs, specs, req.get("cams"), zoom=bool(req.get("zoom")))
    t1 = time.time()
    est = estimator.estimate_capture(cap, masks, objs, specs, backend_name=backend)
    fl = est["_meta"].get("floor")
    if scene == "vials":
        res, rel = relations.vials_results(est, specs, objs, fl), None
    else:
        res, rel = relations.table_results(est, specs, objs, fl)
        res["_meta"] = est["_meta"]
    t2 = time.time()
    if req.get("render", True):
        render_capture(cap, est, out, specs)
    t3 = time.time()
    rrd = None
    if req.get("rerun", RERUN):           # 3D view (world frame) of this call; never fails the perception
        try:
            from perception.pose import rerun_view
            rrd = rerun_view.write(cap, est, os.path.join(out, "perceive.rrd"), masks=masks, specs=specs,
                                   title=f"perceive {scene} ({backend})")
        except Exception as e:  # noqa: BLE001
            rrd = f"not written: {type(e).__name__}: {e}"
            print(f"[perception] rerun: {rrd}", flush=True)
    js = dict(results=res, detections=dets_of(seg), model=SEG.name, backend=backend, estimate=est,
              timings=dict(segment_s=round(t1 - t0, 3), estimate_s=round(t2 - t1, 3), render_s=round(t3 - t2, 3),
                           rerun_s=round(time.time() - t3, 3), per_object=est["_meta"]["per_object"]))
    if rrd:
        js["rerun"] = rrd
    if rel is not None:
        js["relations"] = rel
    with open(os.path.join(out, "perception.json"), "w") as fh:
        json.dump(js, fh, indent=1, default=float)
    return js


def estimate_one(req):
    from perception.pose import estimator
    specs, _ = estimator.load_specs()
    sp = specs.get(req["mesh"], {})
    rgb = decode_rgb(req)
    depth = np.load(io.BytesIO(base64.b64decode(req["depth_npy_b64"])), allow_pickle=False).astype(np.float64)
    mask = np.array(Image.open(io.BytesIO(base64.b64decode(req["mask_png_b64"]))).convert("L")) > 127
    r = estimator.estimate_pose(rgb, depth, np.array(req["K"], float), mask, sp.get("model", req["mesh"]),
                                T_world_cam=req.get("T_world_cam"), sym=req.get("symmetry", sp.get("symmetry")),
                                backend_name=req.get("backend") or (BACKEND if BACKEND != "legacy" else "foundationpose"))
    if r.get("ok"):
        r["T_obj"] = np.asarray(r["T_obj"]).round(6).tolist()
    return r


def perceive(req):
    backend = req.get("backend") or BACKEND
    if backend != "legacy":
        return perceive_generic(req, "table", backend)
    from perception.pose.grasp_pose import PICKABLE, estimate_all, in_bin, relations   # Open3D: grasp image only
    t0 = time.time()
    cap, out = req["capture_dir"], req["out_dir"]
    masks = os.path.join(out, "masks")
    seg = segment_capture(SEG, cap, masks, req.get("prompts"), req.get("cams"))
    t1 = time.time()
    res, sc = estimate_all(cap, masks)
    for obj in PICKABLE:
        res[obj]["in_bin"] = in_bin(sc, res, obj)
    rel = relations(sc, res)          # task S: e.g. cup on_top_of plate
    for obj in PICKABLE:
        res[obj]["supported_by"] = [r["object"] for r in rel if r["subject"] == obj]
        res[obj]["supports"] = [r["subject"] for r in rel if r["object"] == obj]
    t2 = time.time()
    if req.get("render", True):
        from perception.pose.grasp_render import render_all
        render_all(sc, res, out)
    dets = {cam: {o: {k: d[k] for k in ("score", "pixels", "box")} for o, d in r["objects"].items()}
            for cam, r in seg.items()}
    timings = dict(segment_s=round(t1 - t0, 3), estimate_s=round(t2 - t1, 3), render_s=round(time.time() - t2, 3),
                   segment_per_cam={cam: r["timings"] for cam, r in seg.items()})
    js = dict(results=res, relations=rel, detections=dets, timings=timings, model=SEG.name)
    with open(os.path.join(out, "perception.json"), "w") as fh:
        json.dump(js, fh, indent=1)
    return js


def perceive_vials(req):
    backend = req.get("backend") or BACKEND
    if backend != "legacy":
        return perceive_generic(req, "vials", backend)
    from perception.pose import vial_pose
    t0 = time.time()
    cap, out = req["capture_dir"], req["out_dir"]
    masks = os.path.join(out, "masks")
    seg = segment_capture(SEG, cap, masks, vial_pose.PROMPTS, req.get("cams"), instances=vial_pose.INSTANCES,
                          zoom=vial_pose.ZOOM if req.get("zoom") else ())
    t1 = time.time()
    res = vial_pose.estimate(cap, masks)
    dets = {cam: {o: {k: d[k] for k in ("score", "pixels", "box")} for o, d in r["objects"].items()}
            for cam, r in seg.items()}
    js = dict(results=res, detections=dets, model=SEG.name,
              timings=dict(segment_s=round(t1 - t0, 3), estimate_s=round(time.time() - t1, 3)))
    with open(os.path.join(out, "perception.json"), "w") as fh:
        json.dump(js, fh, indent=1)
    return js


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        body = json.dumps(obj, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True, "model": SEG.name, "device": SEG.device, "pose_backend": BACKEND})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with LOCK:
                if self.path == "/segment":
                    dets = SEG.segment(decode_rgb(req), req.get("prompts"))
                    objs = {o: {"mask_npy_b64": base64.b64encode(np.packbits(d.mask).tobytes()).decode(),
                                "shape": list(d.mask.shape), "score": d.score, "mask_score": d.mask_score,
                                "box": list(d.box), "phrase": d.phrase} for o, d in dets.items()}
                    return self.reply(200, {"objects": objs, "timings": SEG.timings, "model": SEG.name})
                if self.path == "/segment_capture":
                    res = segment_capture(SEG, req["capture_dir"], req["out_dir"], req.get("prompts"), req.get("cams"))
                    return self.reply(200, {"cams": res, "model": SEG.name})
                if self.path == "/perceive":
                    return self.reply(200, perceive(req))
                if self.path == "/perceive_vials":
                    return self.reply(200, perceive_vials(req))
                if self.path == "/estimate":
                    return self.reply(200, estimate_one(req))
            self.reply(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001 - report to the client
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        print("[perception]", fmt % args, flush=True)


def main():
    global SEG
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gdino-base+sam2.1-large+siglip")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47200)
    a = ap.parse_args()
    SEG = make_segmenter(a.model)
    SEG.segment(np.zeros((480, 640, 3), np.uint8))   # warm-up
    print(f"perception service: {SEG.name} on {SEG.device}, http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
