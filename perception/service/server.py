"""HTTP perception service (stdlib only on top of the segmenter). One model, one request at a time.

  python -m perception.service.server [--model gdino-base+sam2.1-large+siglip] [--port 47200]

GET  /health                -> {"model", "device", "ok"}
POST /segment               {"rgb_npy_b64" | "rgb_png_b64", "prompts"?: {obj: [phrases]}, "scene"?}
                            -> {"objects": {obj: {"mask_npy_b64" (np.packbits of the HxW mask, see client.py),
                                "shape", "score", "mask_score", "box", "phrase"}}, "timings", "model"}
POST /segment_capture       {"capture_dir", "out_dir", "cams"?, "prompts"?, "scene"?} (paths as seen in this container,
                            /demo = repo root) -> writes <out>/<cam>/{<obj>_mask.png,detections.json,
                            overlay.png} and returns the detections (no masks inline)
                            (no "prompts": the objects.yaml prompts of "scene", default table)
POST /perceive              {"capture_dir", "out_dir", "render"?: true, "rerun"?: true, "backend"?} -> step 1 for the
                            objects.yaml scene "table": segment (objects.yaml prompts) into <out>/masks ->
                            perception/pose/estimator.estimate_capture (every instance, any mesh) ->
                            perception/pose/relations.table_results (pose, drop point of the container, "in_bin",
                            "supported_by", "supports") -> {"results", "relations" (on_top_of), "detections", "timings",
                            "estimate", "rerun"}
POST /perceive_vials        {"capture_dir", "out_dir", "zoom"?} -> the same for the objects.yaml scene "vials"
                            (relations.vials_results: tubes, rack slots, dishes, tray) -> {"results", "detections", ...}
POST /estimate              one view, one object: {"rgb_png_b64", "depth_npy_b64" (HxW float32 m, registered to rgb), "K",
                            "mask_png_b64", "mesh" (model dir or objects.yaml key), "T_world_cam"?, "backend"?}
                            -> perception/pose/estimator.estimate_pose result (T_obj, score, hypotheses, ...)
Every perceive writes <out>/perception.json, overlays of the posed meshes (<out>/overlay_<cam>.png) and a Rerun recording
<out>/perceive.rrd (perception/pose/rerun_view.py; "rerun": false or AUTODEMO_RERUN=0 skips it; path in "rerun").
Pose backend: "backend" in the request, else $AUTODEMO_POSE_BACKEND, else foundationpose (pose image); cpu = the
no-GPU geometric fallback of the same estimator.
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
BACKEND = os.environ.get("AUTODEMO_POSE_BACKEND") or "foundationpose"   # foundationpose | cpu
RERUN = os.environ.get("AUTODEMO_RERUN", "1") == "1"     # <out>/perceive.rrd per perceive call (rerun-sdk)


def decode_rgb(req):
    if "rgb_npy_b64" in req:
        return np.load(io.BytesIO(base64.b64decode(req["rgb_npy_b64"])), allow_pickle=False)
    return np.array(Image.open(io.BytesIO(base64.b64decode(req["rgb_png_b64"]))).convert("RGB"))


def dets_of(seg):
    return {cam: {o: {k: d[k] for k in ("score", "pixels", "box")} for o, d in r["objects"].items()} for cam, r in seg.items()}


def yaml_prompts(req):
    """The request's prompts, else the objects.yaml prompts of its scene (default table)."""
    if req.get("prompts"):
        return req["prompts"]
    from perception.pose import estimator
    specs, scenes = estimator.load_specs()
    return {o: list(specs[o]["prompt"]) for o in scenes[req.get("scene", "table")]}


def perceive(req, scene):
    """segment (objects.yaml) -> estimate_capture -> relations adapter."""
    backend = req.get("backend") or BACKEND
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
                                backend_name=req.get("backend") or BACKEND)
    if r.get("ok"):
        r["T_obj"] = np.asarray(r["T_obj"]).round(6).tolist()
    return r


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
                    dets = SEG.segment(decode_rgb(req), yaml_prompts(req))
                    objs = {o: {"mask_npy_b64": base64.b64encode(np.packbits(d.mask).tobytes()).decode(),
                                "shape": list(d.mask.shape), "score": d.score, "mask_score": d.mask_score,
                                "box": list(d.box), "phrase": d.phrase} for o, d in dets.items()}
                    return self.reply(200, {"objects": objs, "timings": SEG.timings, "model": SEG.name})
                if self.path == "/segment_capture":
                    res = segment_capture(SEG, req["capture_dir"], req["out_dir"], yaml_prompts(req), req.get("cams"))
                    return self.reply(200, {"cams": res, "model": SEG.name})
                if self.path == "/perceive":
                    return self.reply(200, perceive(req, "table"))
                if self.path == "/perceive_vials":
                    return self.reply(200, perceive(req, "vials"))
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
    SEG.segment(np.zeros((480, 640, 3), np.uint8), yaml_prompts({}))   # warm-up
    print(f"perception service: {SEG.name} on {SEG.device}, http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
