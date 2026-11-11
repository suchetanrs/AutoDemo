"""place_object_in_bin(arm, rec, obj, T_tcp, T_bin, avoid=()): drop the held table object into the bin.
choose_grasp over drop poses over the bin (the object wholly over the opening, also when it swings in the pinch,
tilted about the TCP y axis; drops near the xy points `avoid` (objects already in the bin) last) -> straight carry
to the pre-drop pose (free when the line does not plan), straight to the drop pose, open, detach, remove from the
scene, straight retreat, home, close."""
import itertools
import json
import math

import numpy as np

from assets import ASSETS
from execution.skills.base import Fail, Skill
from planning.piperx_kin import Rig
from planning.poses import back, matrix

MAX_OPEN = 0.07
HOLD_MIN = 0.0025               # jaw opening [m] above which something is between the fingers
CARRY_SPEED = {"plate": "lift"}     # the plate divider pinch slips in a fast carry (the slower lift scaling for it)
RETREAT = 0.06
DROP_UP = (-0.08, -0.04, 0.03, 0.05)    # object's lowest point vs the rim [m] (< 0: lowered into the bin, preferred: the
# high drops above the rim are at the edge of the reach and their carries swing the object off)
SWING_DEG = 12.0                # a pinched object hinges about the jaw axis: it stays over the opening over +- this
DROP_SPREAD = 0.12              # drops within this of an object already in the bin come last
DROP_MAX = 300                  # drop poses offered to choose_grasp
CARRY_TRIES = 4
DROP_PRE = 0.08                 # the carry ends this far back along the approach; then straight to the drop pose
BIN = json.loads((ASSETS / "bin" / "model.json").read_text())
_SHOULDER = {}


def shoulder(arm):
    if arm not in _SHOULDER:
        _SHOULDER[arm] = Rig().fk()[f"{arm}_link2"][:3, 3]
    return _SHOULDER[arm]


def hull_points(name, n=400):
    """Collision-mesh vertices of an asset (object frame), thinned to ~n."""
    d = ASSETS / name
    pts = []
    for c in json.loads((d / "model.json").read_text())["collision"]:
        pts += [[float(v) for v in ln.split()[1:4]] for ln in open(d / c) if ln.startswith("v ")]
    pts = np.array(pts)
    return pts[:: max(1, len(pts) // n)]


def over_opening(P, T_bin, margin=0.015):
    L = (P - T_bin[:3, 3]) @ T_bin[:3, :3]
    return (np.abs(L[:, 0]) < BIN["inner_top"][0] / 2 - margin) & (np.abs(L[:, 1]) < BIN["inner_top"][1] / 2 - margin)


def swings(T_to, tip=0.018):
    """Object-in-TCP poses turned -SWING_DEG, 0, +SWING_DEG about the jaw (x) axis through the fingertips (18 mm past the
    TCP): where a pinched object hinges (task 7: a centre-held plate swung ~20 deg and hit the rim)."""
    out = []
    for a in np.radians((-SWING_DEG, 0.0, SWING_DEG)):
        R, P = np.eye(4), np.eye(4)
        R[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        P[2, 3] = tip
        out.append(P @ R @ np.linalg.inv(P) @ T_to)
    return out


def drops(arm, name, T_g, T_to, T_bin, avoid=()):
    """TCP drop poses, best first: the grasp orientation tilted phi about the TCP y axis (the jaw axis stays in the tilt
    plane: a centre-held plate does not swing) and turned about world z until the approach heads `head`, the whole
    object over the opening, its lowest point DROP_UP from the rim; nearer the shoulder and lower first (the bin is
    reachable only ~20-35 deg below horizontal); drops next to objects already in the bin last."""
    pts = hull_points(name)
    cx, cy = T_bin[0, 3], T_bin[1, 3]
    rim = T_bin[2, 3] + BIN["rim_height"]
    out = []
    for phi, head in itertools.product((40, 50, 30, 60), (-45, -30, -60, -15)):
        Rs = []
        for a in (math.radians(phi), -math.radians(phi)):
            R = T_g[:3, :3] @ np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            b = math.radians(head) - math.atan2(R[1, 2], R[0, 2])
            Rs.append(np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1.0]]) @ R)
        flat = min(-R[2, 2] for R in Rs)
        for R in Rs:
            if -R[2, 2] > flat + 0.03:      # the direction that flattens the approach (both if equal)
                continue
            Qs = [(pts @ Ts[:3, :3].T + Ts[:3, 3]) @ R.T for Ts in swings(T_to)]   # object, TCP at the origin
            Q = Qs[1]
            c = Q.mean(axis=0)
            for up, dx, dy in itertools.product(DROP_UP, (0.0, -0.04, -0.08, -0.12), (0.0, 0.02, 0.04, 0.06)):
                p = np.array([cx + dx - c[0], cy + dy - c[1], rim + up - Q[:, 2].min()])
                if not all(over_opening(Qi + p, T_bin).all() for Qi in Qs):
                    continue
                near = any(np.hypot(*(c[:2] + p[:2] - np.asarray(a))) < DROP_SPREAD for a in avoid)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p
                out.append((float(near) + float(np.linalg.norm(p - shoulder(arm))) + 0.001 * phi + 0.5 * up, len(out), T))
    return [o[2] for o in sorted(out, key=lambda o: o[:2])]


class PlaceObjectInBin(Skill):
    def log(self, rec, name, r, plan=True):
        rec["moves"].append(dict(move=name, ok=r["ok"], duration_s=round(r.get("duration", 0.0), 2),
                                 message=r.get("message", "")[:200],
                                 **(dict(plan_s=round(r.get("plan_time", 0.0), 2), collisions=r.get("executed_collisions"))
                                    if plan else {})))

    def __call__(self, arm, rec, obj, T_tcp, T_bin, avoid=()):
        T_to = np.linalg.inv(T_tcp) @ self.pc.object_pose(obj)["T"]
        poses = drops(arm, obj, T_tcp, T_to, T_bin, avoid)[:DROP_MAX]
        rec["drop_poses"] = len(poses)
        i0, w_held = 0, rec["jaws"].get("after_lift", self.ctx.jaw.get(arm, 0.0))
        for _ in range(CARRY_TRIES):
            rest = poses[i0:]
            gd = self.choose(rec, "drop pose", arm, "", rest, widths=[w_held] * len(rest), pre_distance=DROP_PRE,
                             pre_width=w_held, check_approach=True, timeout=30.0)
            if not gd["ok"]:
                break
            i0 += gd["index"] + 1
            sp = CARRY_SPEED.get(obj, "carry")      # a straight carry (no OMPL swings of the pinched object), else free
            r = self.pc.move_ee(arm, gd["pre_grasp"], linear=True, speed=sp)
            if not r["ok"]:
                r = self.pc.move_joints(arm, gd["pre_grasp_joints"], speed=sp)
            self.log(rec, "carry", r)
            if r["ok"]:
                self.holding(rec, arm, "over_bin", HOLD_MIN)
                r = self.pc.move_ee(arm, gd["grasp"], linear=True, speed=sp)
                self.log(rec, "to_drop", r, plan=False)
                if r["ok"]:         # else (choose's line check passed, the move's did not): the next drop pose
                    break
        else:
            r = dict(ok=False)
        if not r["ok"]:
            raise Fail("no motion plan: carry to a drop pose over the bin")
        self.holding(rec, arm, "at_drop", HOLD_MIN)
        self.grip(rec, arm, MAX_OPEN)
        self.ctx.sleep(1.0)             # let it fall before the hand moves
        self.pc.detach(obj, arm)
        self.pc.remove(obj)             # in the bin now: the next perception call sees it there
        T = matrix(r["final_poses"][arm])
        T_up = T.copy()
        T_up[2, 3] += RETREAT
        for T_r in (back(T, RETREAT), T_up):
            r = self.pc.move_ee(arm, T_r, linear=True, speed="retreat", touch=["bin"])
            if r["ok"]:
                self.log(rec, "retreat", r, plan=False)
                break
        self.move(rec, "home", self.pc.move_joints(arm, "home", touch=["bin"]))
        self.pc.close(arm)
