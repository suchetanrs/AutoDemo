"""HTTP perception service (stdlib only on top of the segmenter). One model, one request at a time.

  python -m autodemo_perception.server [--model gdino-base+sam2.1-large+siglip] [--port 47200]

GET  /health                -> {"model", "device", "ok"}
POST /segment               {"rgb_npy_b64" | "rgb_png_b64", "prompts"?: {obj: [phrases]}}
                            -> {"objects": {obj: {"mask_npy_b64" (np.packbits of the HxW mask, see client.py),
                                "shape", "score", "mask_score", "box", "phrase"}}, "timings", "model"}
POST /segment_capture       {"capture_dir", "out_dir", "cams"?, "prompts"?} (paths as seen in this container,
                            /demo = gz_mujoco_demo) -> writes <out>/<cam>/{<obj>_mask.png,detections.json,
                            overlay.png} and returns the detections (no masks inline)
"""
import argparse
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from .capture_io import segment_capture
from .segmenter import make_segmenter

LOCK = threading.Lock()
SEG = None


def decode_rgb(req):
    if "rgb_npy_b64" in req:
        return np.load(io.BytesIO(base64.b64decode(req["rgb_npy_b64"])), allow_pickle=False)
    return np.array(Image.open(io.BytesIO(base64.b64decode(req["rgb_png_b64"]))).convert("RGB"))


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True, "model": SEG.name, "device": SEG.device})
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
