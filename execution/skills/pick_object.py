"""pick_object(arm, rec, obj, T_obj, table_z, under=(), away_from=None): a table object (plate, bowl, cup) off the table.
choose_grasp over its generated grasps (GRASP_RULE, planning/grasps/candidates.py; the table box out of the scene
for the choice) -> open, free move to the pre-grasp, straight approach, slow close (per object), attach, straight lift
(up, else up + away from the point `away_from`). -> the TCP at the lift end."""
import numpy as np

from execution.skills.base import Fail, Skill
from planning.grasps.candidates import candidates
from planning.piperx_kin import GEOMETRY
from planning.poses import matrix

# approach at least 20 deg down, within 90 deg of the base -> object heading, preferred 60 deg down; 30 best + twins
GRASP_RULE = dict(elev_deg=(20, 90), heading_max=90, reach_elev=60, max=30, twins=True)
# per object: the plate's best-scored grasps pinch its rim 10 cm off the CoM and it twists out of the jaws at the start
# of the carry (e2e cop601 3 of 4); pads within 6 cm of the CoM, nearest first = its dividers (task T4's grasp)
GRASP_RULES = {"plate": dict(GRASP_RULE, com=0.06)}
PRE = (0.08, 0.05)              # pre-grasp distances tried (a top-down plate pinch 8 cm up can be out of reach)
OPEN_MARGIN, MAX_OPEN = 0.03, 0.07      # approach opening = grasp width + 3 cm (<= 7 cm), else + 1 cm
# slow closes: a step close tunnels a thin wall / pushes the plate divider aside (task C)
CLOSE_SPEED = {"cup": 0.04, "bowl": 0.04, "plate": 0.02}
HOLD_MIN = 0.0025               # jaw opening [m] above which something is between the fingers
LIFTS = ((0.10, 0.0), (0.06, 0.0), (0.06, 0.05))    # (up, away) [m]: straight up, then up + away


class PickObject(Skill):
    def __call__(self, arm, rec, obj, T_obj, table_z, under=(), away_from=None):
        cands = candidates(obj, T_obj, GRASP_RULES.get(obj, GRASP_RULE), arm=arm)
        # the grasp choice without the table box: the fingertips of a low pinch (plate divider, bowl wall) sit on the
        # table (choose_grasp lets the hand touch the object only); every move below has the table again
        self.pc.remove("table")
        try:
            for d in PRE:
                g = self.choose(rec, f"grasp (pre {d})", arm, obj, cands, pre_distance=d, check_approach=True)
                if g["ok"]:
                    break
        finally:
            x, y = GEOMETRY["lightbox_inner"]["x"], GEOMETRY["lightbox_inner"]["y"]
            self.pc.add_box("table", (np.mean(x), np.mean(y), table_z - 0.01, 1.0, 0.0, 0.0, 0.0),
                            (x[1] - x[0], y[1] - y[0], 0.02))
        if not g["ok"]:
            raise Fail(f"no motion plan: grasp: {g['message'][:200]}")
        touch = [obj, "table"]
        w_open = min(g["width"] + OPEN_MARGIN, MAX_OPEN)
        self.grip(rec, arm, w_open)
        self.move(rec, "to_pregrasp", self.pc.move_joints(arm, g["pre_grasp_joints"], speed="transit"))
        for w in (w_open, g["width"] + 0.01):
            if w != w_open:
                self.grip(rec, arm, w)
            r = self.pc.move_ee(arm, g["grasp"], linear=True, speed="approach", touch=touch, jaw_width=w)
            if r["ok"]:
                break
        self.move(rec, "approach", r)
        rec["jaws"]["closed"] = round(self.pc.close(arm, speed=CLOSE_SPEED.get(obj, 0.02)) or 0.0, 4)
        if rec["jaws"]["closed"] < HOLD_MIN:
            self.grip(rec, arm, w)
            self.pc.move_ee(arm, g["pre_grasp"], linear=True, speed="retreat", touch=touch)
            raise Fail("grasp failed (empty jaws)")
        self.pc.attach(arm, obj)
        T_g = matrix(r["final_poses"][arm])
        away = np.zeros(2)
        if away_from is not None:
            away = T_g[:2, 3] - np.asarray(away_from, float)[:2]
            away /= max(np.linalg.norm(away), 1e-9)
        for lift, d in LIFTS:
            T = T_g.copy()
            T[2, 3] += lift
            T[:2, 3] += d * away
            r = self.pc.move_ee(arm, T, linear=True, speed="lift", touch=["table"] + list(under))
            if r["ok"]:
                break
        self.move(rec, "lift", r)
        self.holding(rec, arm, "after_lift", HOLD_MIN)
        return matrix(r["final_poses"][arm])
