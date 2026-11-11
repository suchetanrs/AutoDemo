"""pick_vial_from_rack(arm, rec, vid, T_v, rack): cap grasp from the rack, lift.
choose_grasp over the vial's generated cap grasps (CAP_RULE) -> pre-grasp, straight approach (narrower openings when a
neighbour's cap stops it), close (2 N), attach, straight lift out of the rack. -> (cap grasp width, TCP at the lift end).
"""
from execution.skills.base import Fail, Skill
from execution.skills.vial_common import CLOSE_SPEED, GRIP_EFFORT, HOLD_CAP, PRE, pad_fit
from planning.grasps.candidates import candidates
from planning.poses import matrix

# the cap (centre 111 mm up +- 6), approach 30-60 deg down toward the arm's base, jaws across the axis
CAP_RULE = dict(z=(0.105, 0.117), jaw_deg=70, elev_deg=(30, 60), heading_max=60, reach_elev=45, twins=True)
OPEN_CAP = 0.010        # approach opening: cap grasp width + 5 mm a side (clears the neighbour caps)
OPEN_CAPS = (OPEN_CAP, 0.006, 0.003)    # narrower openings when that approach has no plan (a neighbour cap)
LIFT = 0.11             # lift out of the 75 mm hole [m]


class PickVialFromRack(Skill):
    def cap_grasps(self, arm, T_v):
        return candidates("vial", T_v, CAP_RULE, arm=arm)

    def __call__(self, arm, rec, vid, T_v, rack=None):
        g = self.choose(rec, "cap grasp", arm, vid, self.cap_grasps(arm, T_v), pre_distance=PRE, check_approach=True)
        if not g["ok"]:
            raise Fail(f"no motion plan: cap grasp: {g['message'][:200]}")
        w = g["width"]
        rec["fit"]["cap"] = pad_fit(matrix(g["grasp"]), T_v)
        self.grip(rec, arm, w + OPEN_CAP)
        self.move(rec, f"{arm}_to_pregrasp", self.pc.move_joints(arm, g["pre_grasp_joints"], speed="transit"))
        for o in OPEN_CAPS:     # a neighbour's cap next to a finger: the widest opening whose approach plans
            if o != OPEN_CAP:
                self.grip(rec, arm, w + o)
            r = self.pc.move_ee(arm, g["grasp"], linear=True, speed="approach", touch=[vid], jaw_width=w + o)
            if r["ok"]:
                break
        rec["jaws"][f"{arm}_approach_open"] = round(w + o, 4)
        self.move(rec, f"{arm}_approach", r)
        if self.grip(rec, arm, 0.0, GRIP_EFFORT, CLOSE_SPEED, f"{arm}_closed") < HOLD_CAP:
            self.grip(rec, arm, w + OPEN_CAP)
            self.pc.move_ee(arm, g["pre_grasp"], linear=True, speed="retreat", touch=[vid])
            raise Fail("grasp failed (empty jaws)")
        self.pc.attach(arm, vid)
        T = matrix(r["final_poses"][arm])
        T[2, 3] += LIFT
        r = self.move(rec, f"{arm}_lift", self.pc.move_ee(arm, T, linear=True, speed="lift", touch=[rack] if rack else []))
        self.holding(rec, arm, f"{arm}_after_lift", HOLD_CAP, "tube lost")
        return w, matrix(r["final_poses"][arm])
