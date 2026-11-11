"""Shared by the vial skills (not a skill): the tube model, grip constants, where the pads sit on the tube."""
import json

import numpy as np

from assets import ASSETS
from planning.grasps.candidates import PAD_Z

VIAL = json.loads((ASSETS / "vial" / "model.json").read_text())
GRIP_EFFORT = 2.0       # N per finger: the sim's 10 N sank the fingers ~7 mm into the 12.5 g tube and it slipped out
CLOSE_SPEED = 0.02      # m/s: slow closes (a step close pushes light objects)
OPEN_W = 0.055          # body approach / release opening (body 29 mm)
HOLD_CAP, HOLD_BODY = 0.02, 0.015     # jaw opening [m] above which the tube is between the fingers (cap / body grasp)
PRE = 0.06              # pre-grasp / retreat distance [m]


def pad_fit(T_tcp, T_v):
    """Where the pad centre sits on the tube: distance from the axis [mm] and height along it [mm]."""
    p = T_tcp[:3, 3] + PAD_Z * T_tcp[:3, 2] - T_v[:3, 3]
    a = T_v[:3, 2]
    return dict(axis_mm=round(float(np.linalg.norm(p - (p @ a) * a)) * 1000, 1), height_mm=round(float(p @ a) * 1000, 1))
