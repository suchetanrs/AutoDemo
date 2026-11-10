"""Client for the perception service; needs only numpy + stdlib (works in the gz and MoveIt images).

    from perception.service.client import segment     # or copy this file
    dets = segment(rgb, {"plate": ["beige plate", "plate"]})   # {obj: {"mask": HxW bool, "score", "box", ...}}
"""
import base64
import io
import json
import os
import urllib.request

import numpy as np

URL = "http://127.0.0.1:47200"


def _post(path, obj, url, timeout):
    req = urllib.request.Request(url + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def segment(rgb, prompts=None, url=URL, timeout=60):
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(rgb, dtype=np.uint8))
    req = {"rgb_npy_b64": base64.b64encode(buf.getvalue()).decode()}
    if prompts:
        req["prompts"] = prompts
    res = _post("/segment", req, url, timeout)
    if "error" in res:
        raise RuntimeError(res["error"])
    out = {}
    for o, d in res["objects"].items():
        h, w = d.pop("shape")
        bits = np.frombuffer(base64.b64decode(d.pop("mask_npy_b64")), np.uint8)
        d["mask"] = np.unpackbits(bits)[: h * w].reshape(h, w).astype(bool)
        out[o] = d
    return out


def segment_capture(capture_dir, out_dir, cams=None, prompts=None, url=URL, timeout=120):
    """Paths as the service container sees them (/demo = repo root)."""
    req = {"capture_dir": capture_dir, "out_dir": out_dir}
    if cams:
        req["cams"] = cams
    if prompts:
        req["prompts"] = prompts
    return _post("/segment_capture", req, url, timeout)


def perceive(capture_dir, out_dir, render=True, url=URL, timeout=300):
    """Step 1 for the objects.yaml scene "table": segment + 6D poses + drop point + relations of a capture (service in
    the pose image). Paths as the service container sees them (/demo = repo root)."""
    import urllib.error
    try:
        res = _post("/perceive", {"capture_dir": capture_dir, "out_dir": out_dir, "render": render}, url, timeout)
    except urllib.error.HTTPError as e:     # the service reports exceptions as HTTP 500 + {"error"}
        res = json.loads(e.read() or b'{"error": "HTTP error"}')
    if "error" in res:
        raise RuntimeError(res["error"])
    return res


def perceive_vials(capture_dir, out_dir, url=URL, timeout=300, zoom=None):
    """Step 1 for the objects.yaml scene "vials": tubes, rack slots, dishes, tray of a capture (service in the pose
    image). zoom (default $VIAL_ZOOM=1): the objects.yaml `zoom` crops (real scene camera)."""
    zoom = os.environ.get("VIAL_ZOOM") == "1" if zoom is None else zoom
    import urllib.error
    try:
        res = _post("/perceive_vials", {"capture_dir": capture_dir, "out_dir": out_dir, "zoom": zoom}, url, timeout)
    except urllib.error.HTTPError as e:
        res = json.loads(e.read() or b'{"error": "HTTP error"}')
    if "error" in res:
        raise RuntimeError(res["error"])
    return res


def health(url=URL, timeout=5):
    with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
        return json.loads(r.read())
