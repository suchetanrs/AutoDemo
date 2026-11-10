"""The rig's compressed depth encoding (numpy only): compressed_depth_image_transport 'rvl' + the raw 16UC1 unit per
camera. Used by simulation/ros/sim_rig.py (live topics) and system_tests/capture_frames.py (fixtures in topic form).
The decoder lives in perception/ros_capture.py (perception reads the topics itself)."""
import numpy as np

DEPTH_UNIT = {"cam_335lg": 1e-3, "cam_305g": 1e-4, "cam_305g_b": 1e-4}   # the rig's raw 16UC1 unit [m]


def rvl_encode(d):
    """uint16 HxW -> compressed_depth_image_transport 'rvl' payload: 12-byte ConfigHeader (unused for rvl), int32 cols,
    rows, then the RVL stream (run lengths of zeros / non-zeros, zig-zag deltas, 3-bit nibbles, 8 per uint32)."""
    rows, cols = d.shape
    a = d.ravel().astype(np.int64)
    nz = a != 0
    starts = np.concatenate([[0], np.flatnonzero(np.diff(nz.astype(np.int8))) + 1]) if a.size else np.zeros(0, int)
    lens = np.diff(np.concatenate([starts, [a.size]]))
    runs = list(zip(nz[starts], lens))
    if runs and runs[0][0]:
        runs.insert(0, (False, 0))
    if runs and not runs[-1][0]:
        runs.append((True, 0))
    zl = np.array([n for v, n in runs[0::2]], np.int64)
    nzl = np.array([n for v, n in runs[1::2]], np.int64)
    v = a[nz]
    delta = np.diff(np.concatenate([[0], v]))
    zz = (delta << 1) ^ (delta >> 63)
    off = 2 * np.arange(len(zl)) + np.concatenate([[0], np.cumsum(nzl)[:-1]]).astype(np.int64)
    seq = np.empty(2 * len(zl) + len(v), np.int64)
    keep = np.ones(len(seq), bool)
    seq[off], seq[off + 1] = zl, nzl
    keep[off] = keep[off + 1] = False
    seq[keep] = zz
    c = 1 + sum(((seq >> (3 * j)) > 0).astype(np.int64) for j in range(1, 12))     # nibbles per value
    first = np.concatenate([[0], np.cumsum(c)[:-1]])
    idx = np.repeat(np.arange(len(seq)), c)
    i = np.arange(int(c.sum())) - first[idx]
    nib = ((seq[idx] >> (3 * i)) & 7) | ((i < c[idx] - 1).astype(np.int64) << 3)
    nib = np.concatenate([nib, np.zeros(-len(nib) % 8, np.int64)]).reshape(-1, 8)
    words = (nib << np.array([28, 24, 20, 16, 12, 8, 4, 0])).sum(1).astype("<u4")
    return bytes(12) + np.array([cols, rows], "<i4").tobytes() + words.tobytes()


def depth_raw(d, cam):
    """float depth [m] (0 / non-finite = invalid) -> the rig's raw uint16 of that camera."""
    return np.where(np.isfinite(d) & (d > 0), np.round(d / DEPTH_UNIT[cam]), 0).clip(0, 65535).astype(np.uint16)
