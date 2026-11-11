"""transfer_vial_to_other_arm(rec, vid, w_cap, T_tcp) (dual-arm, no arm input): the arm holding the tube by its cap (the scene's
attached_to; w_cap its cap grasp width, T_tcp its TCP) hands it to the other arm, which grasps the body at the CoM.
  giver: a reachable handover pose (centre x heading turn x tilt about k = axis x giver jaw, smallest giver rotation
  first; k stays horizontal so the tube cannot swing in the cap pinch);
  taker: choose_grasp over the body grasps at the CoM (BODY_RULE) on the tube there, checked with the giver at that
  pose -> both arms to the rendezvous in one trajectory, settle, taker straight approach, close, tube moved to the
  taker, giver opens, retreats, home. -> (taker arm, taker TCP holding the tube).
"""
import math
import time

import numpy as np

from execution.skills.base import WRIST_CAM, Fail, Skill, other, shift, up
from execution.skills.vial_common import CLOSE_SPEED, GRIP_EFFORT, HOLD_BODY, HOLD_CAP, OPEN_W, PRE, VIAL, pad_fit
from planning.grasps.candidates import candidates
from planning.piperx_kin import GEOMETRY, axis_angle, rot_err_deg
from planning.poses import back, matrix

# the body at the CoM (a pinch is a hinge about the jaw axis: off the CoM the empty tube swings), approach and jaws
# perpendicular to the axis, not from below
BODY_RULE = dict(com=0.010, axis_deg=(70, 110), jaw_deg=70, elev_deg=(-17, 90), reach_elev=30, max=12, twins=True)
RELEASE_CAP = 0.005     # the giver lets go of the cap: grasp width + 2.5 mm a side
SETTLE_S = 2.0          # robot time after the giver reaches the handover pose (the tube stops swinging)
HANDOVER_CENTRES = [(x, y, z) for z in (0.14, 0.17, 0.21) for x in (0.35, 0.40, 0.45) for y in (-0.06, 0.0, 0.06)]
HANDOVER_TURNS = (-60, -40, -20, 0, 20)     # giver heading offsets [deg] for a LEFT giver (toward -y leaves room for
# the right hand; mirrored for a right giver)
HANDOVER_TILTS = (-60, -75, -45, -90, -30, 30, 45, 60, 75, 90, 0)   # tube tilt about k [deg]
HANDOVER_S = 60.0       # handover search budget (giver pose x taker body grasp checks, nothing moves)
BASE = {a: np.array(GEOMETRY["arm_base"][a][:2]) for a in ("left", "right")}


def rot(k, deg):
    return axis_angle(k, math.radians(deg))[:3, :3]


def handover_poses(giver, T_v, T_v_tcp):
    """Giver TCP poses holding the tube (TCP in the tube frame T_v_tcp) with its centre at each HANDOVER_CENTRE: upright,
    turned so the approach heads base -> centre + turn, tilted about k = axis x jaw through the centre; ordered by the
    hand's rotation from now (30-deg bands: a big turn swings the tube in the pinch)."""
    T_now = T_v @ T_v_tcp
    h_now = math.atan2(T_now[1, 2], T_now[0, 2])
    sign = 1 if giver == "left" else -1
    out = []
    for c in HANDOVER_CENTRES:
        c = np.array(c)
        h0 = math.atan2(c[1] - BASE[giver][1], c[0] - BASE[giver][0])
        for turn in HANDOVER_TURNS:
            T_up = np.eye(4)
            T_up[:3, :3] = rot([0, 0, 1], math.degrees(h0 - h_now) + sign * turn) @ T_v[:3, :3]
            T_up[:3, 3] = c - T_up[:3, 2] * VIAL["length"] / 2
            k = np.cross(T_up[:3, 2], (T_up @ T_v_tcp)[:3, 0])
            for tilt in HANDOVER_TILTS:
                R = rot(k, tilt)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R @ T_up[:3, :3], c + R @ (T_up[:3, 3] - c)
                T_tcp = T @ T_v_tcp
                out.append((int(rot_err_deg(T_now[:3, :3], T_tcp[:3, :3]) // 30), len(out), T_tcp))
    return [o[2] for o in sorted(out, key=lambda o: o[:2])]


class TransferVialToOtherArm(Skill):
    def __call__(self, rec, vid, w_cap, T_tcp):
        giver = self.pc.object_pose(vid).get("attached_to")
        if giver not in ("left", "right"):
            raise Fail(f"handover: {vid} is not held")
        taker = other(giver)
        T_v = self.pc.object_pose(vid)["T"]
        T_v_tcp = np.linalg.inv(T_v) @ T_tcp
        poses = handover_poses(giver, T_v, T_v_tcp)
        w_held = rec["jaws"].get(f"{giver}_after_lift", self.ctx.jaw.get(giver, 0.0))
        i0, gr, t_end = 0, None, time.time() + HANDOVER_S
        while time.time() < t_end:
            rest = poses[i0:]
            gl = self.choose(rec, f"{giver} handover pose", giver, "", rest, widths=[w_held] * len(rest),
                             pre_distance=-1.0, check_approach=False, timeout=30.0)
            if not gl["ok"]:
                break
            i0 += gl["index"] + 1
            T_vh = matrix(gl["grasp"]) @ np.linalg.inv(T_v_tcp)       # the tube there (planned)
            gr = self.choose(rec, "body grasp", taker, vid, candidates("vial", T_vh, BODY_RULE, arm=taker),
                             pre_distance=PRE, pre_width=OPEN_W, check_approach=True, timeout=15.0,
                             assume=(giver, gl["grasp_joints"]))
            if gr["ok"]:
                break
        if not gr or not gr["ok"]:
            raise Fail("no motion plan: handover" + (f": {gr['message'][:200]}" if gr else ""))
        self.grip(rec, taker, OPEN_W)
        q = {giver: gl["grasp_joints"], taker: gr["pre_grasp_joints"]}
        r = self.move(rec, "both_rendezvous", self.pc.move_both(q["left"], q["right"], speed="carry"))
        T_g = matrix(r["final_poses"][giver])
        self.ctx.sleep(SETTLE_S)
        self.holding(rec, giver, f"{giver}_at_handover", HOLD_CAP, "tube lost")
        r = self.move(rec, f"{taker}_approach", self.pc.move_ee(taker, gr["grasp"], linear=True, speed="approach",
                                                                touch=[vid], jaw_width=OPEN_W))
        T_t = matrix(r["final_poses"][taker])
        rec["fit"]["body"] = pad_fit(T_t, self.pc.object_pose(vid)["T"])
        if self.grip(rec, taker, 0.0, GRIP_EFFORT, CLOSE_SPEED, f"{taker}_closed") < HOLD_BODY:
            raise Fail(f"handover failed ({taker} jaws empty)")
        self.pc.detach(vid, giver)
        self.pc.attach(taker, vid)
        self.grip(rec, giver, w_cap + RELEASE_CAP, key=f"{giver}_released")
        self.ctx.sleep(0.5)
        away = T_g[:3, 3] - T_t[:3, 3]                     # from the taker's hand to the giver's
        away /= np.linalg.norm(away)
        # the giver's hand may touch the taker's fingers ~3 cm away on the tube and its wrist camera just above them
        # (the padded check fails the first cm of any retreat; executed path is checked unpadded and reported)
        hand = [f"{taker}_gripper_link1", f"{taker}_gripper_link2", f"{taker}_gripper_base", WRIST_CAM[taker]]
        self.move(rec, f"{giver}_retreat", self.retreat(giver, [vid] + hand, (
            back(T_g, PRE), shift(T_g, away * PRE), shift(back(T_g, 0.03), away * 0.03), back(T_g, 0.03), up(T_g, 0.05))))
        self.move(rec, f"{giver}_home", self.pc.home(giver))
        self.grip(rec, giver, 0.0)
        self.holding(rec, taker, f"{taker}_after_handover", HOLD_BODY, "tube lost")
        return taker, T_t
