"""place_vial_in_tray(arm, rec, vid, T_tcp, dishes, support): lay the tube held by its body on the first free dish (on the
tray) with a plan: choose_grasp over lying places (tube centre over the dish centre, axis horizontal along a diagonal,
hand rolled about the axis) -> carry to 8 cm before it, straight down, open, retreat (may touch the tray: `support`),
home. -> the dish used (one of `dishes`: {name, id, T})."""
import json
import math

import numpy as np

from assets import ASSETS
from execution.skills.base import Fail, Skill, up
from execution.skills.vial_common import CLOSE_SPEED, HOLD_BODY, OPEN_W, PRE, VIAL
from planning.piperx_kin import axis_angle
from planning.poses import back, matrix

PLACE_PRE = 0.08        # pre-place distance [m]
PLACE_CLEAR = (0.015, 0.020)    # lowest point of the lying tube over the dish floor (fingertips reach 2.6 mm past it)
PLACE_PSI = (45, 135, -45, -135, 30, 60, 120, 150, -30, -60, -120, -150)   # tube axis in the dish frame [deg]
PLACE_ROLL, PLACE_TILT_MAX = 15, 65     # hand roll step about the tube axis; approach at most 65 deg from straight down
DISH_FLOOR = json.loads((ASSETS / "dish" / "model.json").read_text())["floor"]


def rot(k, deg):
    return axis_angle(k, math.radians(deg))[:3, :3]


def lying_places(T_dish, T_tcp_v, clear):
    """TCP poses laying the held tube (tube in the TCP frame T_tcp_v) on the dish: centre over the dish centre, axis
    horizontal along PLACE_PSI, lowest point `clear` over the floor, hand rolled about the axis (approach within
    PLACE_TILT_MAX of straight down); ordered by approach tilt in 20-deg bands, then PLACE_PSI."""
    u = T_tcp_v[:3, 2]                                      # tube axis in the TCP frame
    ctr = (T_dish @ np.array([0, 0, DISH_FLOOR + VIAL["cap_radius"] + clear, 1.0]))[:3]
    yaw = math.atan2(T_dish[1, 0], T_dish[0, 0])
    out = []
    for i, psi in enumerate(PLACE_PSI):
        w = np.array([math.cos(yaw + math.radians(psi)), math.sin(yaw + math.radians(psi)), 0.0])
        v = np.cross(u, w)                                  # smallest rotation taking u to w (u is never -w here: the
        R0 = rot(v, math.degrees(math.atan2(np.linalg.norm(v), u @ w))) if np.linalg.norm(v) > 1e-9 else np.eye(3)
        for roll in range(0, 360, PLACE_ROLL):             # body grasp is perpendicular to the axis)
            R = rot(w, roll) @ R0
            tilt = math.degrees(math.acos(float(np.clip(-R[2, 2], -1, 1))))
            if tilt <= PLACE_TILT_MAX:
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = ctr - R @ (T_tcp_v[:3, 3] + T_tcp_v[:3, :3] @ [0, 0, VIAL["length"] / 2])
                out.append((int(tilt // 20), i, tilt, T))
    return [o[3] for o in sorted(out, key=lambda o: o[:3])]


class PlaceVialInTray(Skill):
    def __call__(self, arm, rec, vid, T_tcp, dishes, support=()):
        T_tcp_v = np.linalg.inv(T_tcp) @ self.pc.object_pose(vid)["T"]
        w = rec["jaws"].get(f"{arm}_after_handover", self.ctx.jaw.get(arm, 0.0))
        for d in dishes:
            poses = [T for clear in PLACE_CLEAR for T in lying_places(d["T"], T_tcp_v, clear)]
            g = self.choose(rec, f"lying place {d['name']}", arm, d["id"], poses, widths=[w] * len(poses),
                            pre_distance=PLACE_PRE, pre_width=w, check_approach=True, timeout=40.0)
            if g["ok"]:
                break
        else:
            raise Fail("no motion plan: lying place on a free dish")
        self.move(rec, f"{arm}_carry", self.pc.move_joints(arm, g["pre_grasp_joints"], speed="carry"))
        self.holding(rec, arm, f"{arm}_at_dish", HOLD_BODY, "tube lost")
        r = self.move(rec, f"{arm}_down", self.pc.move_ee(arm, g["grasp"], linear=True, speed="approach",
                                                          touch=[d["id"]]))
        self.ctx.sleep(0.5)
        self.grip(rec, arm, OPEN_W, speed=CLOSE_SPEED, key=f"{arm}_released")
        self.ctx.sleep(1.0)
        self.pc.detach(vid, arm)
        T = matrix(r["final_poses"][arm])
        self.move(rec, f"{arm}_retreat", self.retreat(arm, [vid, d["id"]] + list(support), (back(T, PRE), up(T, 0.06))))
        self.move(rec, f"{arm}_home", self.pc.home(arm))
        self.grip(rec, arm, 0.0)
        return d
