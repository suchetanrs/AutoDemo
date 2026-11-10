#!/usr/bin/env python3
"""Task 7: closed-loop table cleaning from perception only (no sim ground truth in the loop).

Runs in the MoveIt image (piperx-moveit-jazzy) with a CameraSource and a RobotExecutor (execution/interfaces.py;
sim backend = ROS 2 client of the sim's rig interface, real backend = DDS to the rig, picked by tools/entry.py) next to:
  - the perception node (pose image, `./run.sh perception`, /perception/perceive/table): step 1 = masks,
    object poses, bin drop point and "in_bin" per object.
This process never talks to Gazebo: it sees the world only through camera captures, the arm's
joint state and the gripper opening (what the real rig has).

Loop: capture -> perceive -> pick the first object of ORDER that is detected outside the bin ->
planning scene from perception (table slab at the fitted plane; tub and objects as their model meshes at the
estimated poses) -> plan the whole pick with MoveIt before moving. Grasp candidates = the object's generated grasps
(objects.yaml `grasps`) at its estimated pose, GRASP_RULE + ranking (planning/grasps/candidates.py); pre-grasp, lift
and drop candidates from execution/pick_planner.py. Per grasp candidate (and its 180-deg twin): collision-aware IK
for the grasp (fingers allowed to touch the target, ACM) and the pre-grasp, OMPL to the pre-grasp, Pilz LIN
approach, object attached (touch_links = the hand), Pilz LIN lift, IK of drop candidates with the object attached,
OMPL carry -> execute:
  open | pre-grasp | approach | close (gripper command) | lift | carry | open | Pilz LIN retreat (planned then) |
  OMPL home | close (wrist cameras see the scene as at the start)
-> re-capture. Every arm motion is a MoveIt trajectory, time-parameterised by MoveIt with the profile's scaling
(planning/config/profiles.yaml); there is no scripted fallback: a MoveIt failure ends the attempt ("no motion plan").
Grasp failure = the jaws close (nearly) fully, i.e. nothing between the fingers (after closing, after the lift,
before opening over the bin); then MoveIt backs off to the pre-grasp, goes home, re-perceives and retries (at most
MAX_ATTEMPTS per object). Done when no object of ORDER is detected outside the bin. An object something stands
on (perception "supports", e.g. the plate under a cup) is skipped until that is gone. Loop.run(order=[obj]) is
also the body of the pick_<obj>_place_in_tub skills (tasks/skills/).

  python3 -m tools.entry --backend sim loop --out /demo/output/table_clean/ep1
Writes OUT/trace.json (every iteration: masks dir, estimates, plan, moves, jaws, timings, outcome),
OUT/loop_summary.json and OUT/cap<k>/ (capture + perception masks / renders); sends
"LOOP_END {json}" on the status topic (the scorer, tools/table_clean_score.py, waits for it).
"""
import argparse
import json
import math
import os
import time

import numpy as np

from execution import pick_planner as pp
from perception.service.client import perceive
from planning import piperx_kin as pk
from planning.grasps.candidates import candidates, graspable
from planning.piperx_moveit.api import STATIC_LINKS, PiperXMoveIt, pose7

ARM = pp.ARM
OBJECTS = graspable("table")    # pickable = objects.yaml table objects with a grasps file (plate, bowl, cup)
# grasp selection on the generated grasps (planning/grasps/candidates.py): approach at least 20 deg down, within 90 deg of
# the base -> object heading, preferred 60 deg down toward the object; the 30 best (+ 180-deg twins)
GRASP_RULE = dict(elev_deg=(20, 90), heading_max=90, reach_elev=60, max=30, twins=True)
OPEN_MARGIN = 0.03          # approach opening = grasp width + 3 cm (<= MAX_OPEN)
MAX_OPEN = 0.07
MAX_ATTEMPTS = int(os.environ.get("LOOP_MAX_ATTEMPTS", 3))      # 1 + 2 retries per object
HOLD_MIN = 0.0025           # jaw opening [m] above which something is between the fingers
# jaw closing speed [m/s] (a gripper-command parameter; task S: a step close to 0 hits a small curved cup wall at up
# to ~1 m/s and the inner finger tunnels through it). Task C: the step close also failed on the bowl (wall tunnelled,
# bowl thrown 35 cm, cop611) and the plate (the first finger pushed the divider 3 cm aside, cop612)
CLOSE_SPEED = {"cup": 0.04, "bowl": 0.04, "plate": 0.02}
NO_PLAN = "no motion plan"
PLAN_BUDGET_S = 90.0        # MoveIt search over grasp x lift x drop candidates for one attempt
GRASP_BUDGET_S = 30.0       # per grasp candidate
CARRY_TRIES = 6             # OMPL carries tried per grasp (drop candidates with a collision-free IK)
SEARCH_PLAN_S = 2.0         # OMPL planning time per candidate during the search
TABLE = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}   # lightbox floor (generated)
# failure-injection probe (not used by the DoD runs): "plate:0.03,0.02" shifts the plate's estimated
# pose by (dx, dy) m on its FIRST attempt only, to exercise grasp-failure detection and retries
INJECT = os.environ.get("LOOP_INJECT", "")
# diagnosis probe: LOOP_PROBE_CAPTURE=1 also captures every camera right before and after closing the jaws
PROBE_CAPTURE = os.environ.get("LOOP_PROBE_CAPTURE", "") == "1"


class NoPlan(Exception):
    pass


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.round(5).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def scene_sig(res, obj):
    """What the planner sees for obj: its pose, the bin pose, which other objects are on the table."""
    def pose(o):
        p = res[o].get("pose") or {}
        return (p.get("x"), p.get("y"), p.get("yaw_deg"))
    return dict(obj=pose(obj), bin=pose("bin"),
                others=sorted(o for o in on_table(res) if o != obj))


def on_table(res):
    """Objects perception sees outside the bin."""
    return [o for o in OBJECTS if res.get(o, {}).get("ok") and res[o].get("in_bin") is False]


def same_scene(a, b, tol_xy=0.005, tol_yaw=3.0):
    """Same planner input within perception noise (T6: ~1-2 mm, < 1 deg between captures)."""
    if a["others"] != b["others"]:
        return False
    for k, txy in (("obj", tol_xy), ("bin", 2 * tol_xy)):
        (x1, y1, w1), (x2, y2, w2) = a[k], b[k]
        if None in (x1, y1, w1, x2, y2, w2):
            return False
        if math.hypot(x1 - x2, y1 - y2) > txy or abs((w1 - w2 + 180) % 360 - 180) > tol_yaw:
            return False
    return True


class Loop:
    def __init__(self, out, order, max_iters, camera, robot, node_name="table_clean_loop"):
        """camera, robot: execution/interfaces.py backends (sim or real, chosen by the entry point)."""
        self.out = out
        self.order = order
        self.max_iters = max_iters
        self.max_attempts = MAX_ATTEMPTS
        self.camera, self.robot = camera, robot
        self.rig = PiperXMoveIt(robot, node_name=node_name)
        self.geo = pp.TaskGeometry()
        self.trace = []
        self.scene_ids = []
        self.dropped = []           # xy where this process released objects into the tub (drop candidates spread)

    # ------------------------------------------------------------ io
    def say(self, text):
        self.robot.status(f"[loop] {text}")

    def st(self):
        return self.robot.state()

    def q(self):
        return np.array(self.st()["arms"][ARM]["q"])

    def jaw(self):
        return float(self.st()["arms"][ARM]["grip"])

    def grip(self, w, speed=None, settle=0.0):
        """Gripper command (direct, not a planned motion), then 1 s of robot time (plus the travel at speed, plus
        settle) before the opening is read: a step close on a thin wall reads ~0 for a moment (the fingers dip into
        the soft contact) before it settles at the wall's width, so an early read calls a good grasp empty."""
        t = 1.0 + (abs(w - self.jaw()) / speed if speed else 0.0) + settle
        self.rig.gripper(ARM, w, speed=speed, wait=False)
        self.robot.sleep(t)
        return self.jaw()

    def capture(self, k):
        t0 = time.time()
        return self.camera.capture(os.path.join(self.out, f"cap{k}")), time.time() - t0

    def T(self, q):
        """4x4 TCP pose of the right arm at joints q (MoveIt FK)."""
        p = self.rig.fk(ARM, q)
        T = pp.pose_matrix(p[:3], pp.q2R(*p[3:]))
        return T

    # ------------------------------------------------------------ motion (MoveIt only)
    def run_traj(self, name, traj, info):
        """Play a planned MoveIt trajectory unchanged; the move record for the trace."""
        r = self.rig.execute(traj, record=False)
        return dict(move=name, planner=info.get("planner"), ok=True, plan_s=info.get("plan_s"),
                    duration_s=round(float(traj.duration), 2), exec_wall_s=r["exec_wall_s"],
                    final_err=round(float(r["final_joint_err"]), 4))

    def move(self, name, goal=None, joints=None, planner="ompl", kind="transit"):
        """Plan from the robot's state now and execute; no fallback."""
        traj, info = self.rig.plan(ARM, goal, joints, planner=planner, kind=kind)
        if traj is None:
            self.say(f"{name}: MoveIt failed ({info['error']})")
            return dict(move=name, planner=info["planner"], ok=False, plan_s=info["plan_s"], error=info["error"])
        return self.run_traj(name, traj, info)

    def go_home(self, moves, obj=None):
        """MoveIt (OMPL) home, then close the gripper. The target may be in the hand / bin / near the hand now:
        not an obstacle on the way home."""
        if obj:
            self.rig.remove_object(obj)
        m = self.move("home", joints=pk.HOME)
        moves.append(m)
        self.grip(0.0)
        return m["ok"]

    # ------------------------------------------------------------ planning scene (perception)
    def set_scene(self, table_z, T_bin, objs):
        for i in self.scene_ids:
            self.rig.remove_object(i)
        self.scene_ids = []
        cx, cy = np.mean(TABLE["x"]), np.mean(TABLE["y"])
        self.rig.add_box("table", (cx, cy, table_z - 0.01), (TABLE["x"][1] - TABLE["x"][0], TABLE["y"][1] - TABLE["y"][0], 0.02))
        self.scene_ids.append("table")
        for n, T in {**({"bin": T_bin} if T_bin is not None else {}), **objs}.items():
            self.rig.add_meshes(n, pose7(T), self.geo.models[n].meshes)
            self.scene_ids.append(n)

    # ------------------------------------------------------------ planning (MoveIt search over task candidates)
    def plan_pick(self, obj, T_obj, T_bin, exclude=()):
        """MoveIt plans for one pick: dict(label, T_g, T_to, T_d, trajs {to_pregrasp, approach, lift, carry} with infos,
        tried) or NoPlan(reason). The planning scene holds the table, tub and objects; the robot state is the start."""
        rig, g = self.rig, self.geo
        hand = rig.hand_links(ARM)
        tips = hand[:2]                     # the fingers: may touch the target and the table under it (ACM)

        def contact(on):
            rig.allow(obj, hand, on)
            rig.allow("table", tips, on)
        t_end = time.time() + PLAN_BUDGET_S
        st = self.st()
        tried, n_ik = [], 0
        for c in candidates(obj, T_obj, GRASP_RULE, arm=ARM):
            label, T_g = c["label"], c["T"]
            if label.replace("_flipped", "") in exclude:
                tried.append(f"{label}: excluded")
                continue
            if time.time() > t_end:
                tried.append("plan budget")
                break
            rig.set_state(st)
            contact(True)
            q_g = rig.ik(ARM, pose7(T_g))
            contact(False)
            n_ik += 1
            if q_g is None:
                tried.append(f"{label}: no IK")
                continue
            for d_pre in pp.PRE:
                q_pre = rig.ik(ARM, pose7(g.pre_grasp(T_g, d_pre)), seed=q_g)
                if q_pre is not None:
                    break
            if q_pre is None:
                tried.append(f"{label}: no pre-grasp IK")
                continue
            to_pre = rig.plan(ARM, joints=q_pre, kind="transit", start=st, planning_time=SEARCH_PLAN_S)
            if to_pre[0] is None:
                tried.append(f"{label}: no OMPL path to the pre-grasp")
                continue
            contact(True)
            approach = rig.plan(ARM, pose7(T_g), planner="lin", kind="approach", start={ARM: q_pre})
            if approach[0] is None:
                contact(False)
                tried.append(f"{label}: no LIN approach")
                continue
            q_g = rig.end_q(approach[0], ARM)
            T_g = self.T(q_g)
            T_to = np.linalg.inv(T_g) @ T_obj                  # object in the TCP frame (rigid carry)
            rig.set_state(None, {ARM: q_g})
            rig.attach(obj, ARM, meshes=[(V, F, pose7(Ts)) for Ts in g.swings(T_to) for V, F in g.models[obj].meshes])
            rests_on = [n for n in self.scene_ids if n not in ("bin", obj)] + list(STATIC_LINKS)
            rig.allow(obj, rests_on)                           # it rests on the table (or plate) until lifted
            why = []
            try:
                res = self._plan_carry(obj, T_g, T_to, T_bin, q_g, min(time.time() + GRASP_BUDGET_S, t_end), why, rests_on)
            finally:
                rig.detach(obj, ARM, remove=True)
                rig.allow(obj, rests_on, False)
                contact(False)
                rig.add_meshes(obj, pose7(T_obj), g.models[obj].meshes)
            if res is not None:
                if tried:
                    self.say(f"{obj}: skipped " + "; ".join(tried[-10:]))
                return dict(label=label, T_g=T_g, T_to=T_to, d_pre=d_pre, width=c["width"], to_pregrasp=to_pre,
                            approach=approach, n_ik=n_ik, tried=tried, **res)
            tried.append(f"{label}: {', '.join(why)}")
        raise NoPlan(f"{obj}: " + ("; ".join(tried[:10]) or "no grasp passes the rule"))

    def _plan_carry(self, obj, T_g, T_to, T_bin, q_g, t_end, why, rests_on):
        """Lift (Pilz LIN) + drop pose (IK with the object attached) + carry (OMPL) from the grasp state."""
        rig, g = self.rig, self.geo
        lift = None
        for key, T_l in g.lifts(T_g, T_bin):
            lift = rig.plan(ARM, pose7(T_l), planner="lin", kind="lift", start="scene")
            if lift[0] is not None:
                break
            rig.set_state(None, {ARM: q_g})
        if lift is None or lift[0] is None:
            why.append("no LIN lift")
            return None
        rig.allow(obj, rests_on + list(STATIC_LINKS), False)      # lifted: the carried object must clear everything
        rig.allow("table", rig.hand_links(ARM)[:2], False)
        q_l = rig.end_q(lift[0], ARM)
        n_drop = n_carry = 0
        for T_d0 in g.drop_candidates(obj, T_g, T_to, T_bin, avoid=self.dropped):
            if time.time() > t_end or n_carry >= CARRY_TRIES:
                break
            for T_d in (T_d0, pp.flip(T_d0)):
                if T_d is not T_d0 and not g.drop_ok(obj, T_d, T_to, T_bin):
                    continue
                rig.set_state(None, {ARM: q_l})
                q_d = rig.ik(ARM, pose7(T_d), seed=q_l)
                if q_d is None:
                    continue
                n_drop += 1
                n_carry += 1
                carry = rig.plan(ARM, joints=q_d, kind="carry", start="scene", planning_time=SEARCH_PLAN_S)
                if carry[0] is not None:
                    return dict(lift=lift, carry=carry, T_d=self.T(q_d), lift_key=key, drop_xy=g.drop_xy(obj, T_d, T_to),
                                drop_stats=dict(ik_ok=n_drop, carries_tried=n_carry))
                break
        why.append(f"no carry ({n_drop} drop poses with IK, {n_carry} OMPL carries failed)")
        return None

    # ------------------------------------------------------------ one pick attempt
    def attempt(self, obj, perc, rec, exclude=()):
        """Plan (MoveIt) + execute one pick of obj from the perception result (grasp labels in exclude not used).
        Returns an outcome string."""
        res = perc["results"]
        T_obj = np.array(res[obj]["T_obj"])
        if INJECT.startswith(obj + ":") and rec.get("attempt") == 1:
            d = [float(v) for v in INJECT.split(":")[1].split(",")]
            T_obj[:2, 3] += d[:2] if len(d) > 1 else [d[0], 0.0]
            rec["injected_offset"] = d
            self.say(f"{obj}: PROBE: estimate shifted by {d} m (LOOP_INJECT)")
        T_bin = np.array(res["bin"]["T_obj"])
        others = {o: np.array(res[o]["T_obj"]) for o in on_table(res) if o != obj}
        table_z = res[obj].get("table_z", 0.0)
        t0 = time.time()
        self.set_scene(table_z, T_bin, {obj: T_obj, **others})
        rec["scene_s"] = round(time.time() - t0, 3)
        try:
            p = self.plan_pick(obj, T_obj, T_bin, exclude=exclude)
        except NoPlan as e:
            rec["plan"] = dict(ok=False, error=str(e)[:800], plan_s=round(time.time() - t0, 3))
            self.say(f"{obj}: {NO_PLAN}: {str(e)[:300]}")
            return NO_PLAN
        rec["plan"] = dict(ok=True, grasp=p["label"], grasp_tcp=p["T_g"][:3, 3], drop_tcp=p["T_d"][:3, 3],
                           lift=p["lift_key"], drop_stats=p["drop_stats"], ik_calls_grasp=p["n_ik"],
                           plan_s=round(time.time() - t0, 3),
                           segments_plan_s={k: p[k][1]["plan_s"] for k in ("to_pregrasp", "approach", "lift", "carry")})
        self.say(f"{obj}: grasp {p['label']} at {np.round(p['T_g'][:3, 3], 3).tolist()}, drop TCP "
                 f"{np.round(p['T_d'][:3, 3], 3).tolist()} (planned in {rec['plan']['plan_s']} s)")
        moves = rec["moves"] = []
        jaws = rec["jaws"] = {}
        hand = self.rig.hand_links(ARM)
        open_w = min(p["width"] + OPEN_MARGIN, MAX_OPEN)
        self.grip(open_w)
        moves.append(self.run_traj("to_pregrasp", *p["to_pregrasp"]))
        moves.append(self.run_traj("approach", *p["approach"]))
        if PROBE_CAPTURE:
            self.camera.capture(os.path.join(self.out, f"cap{rec['iter']}_before_close"))
        jaws["closed"] = round(self.grip(0.0, speed=CLOSE_SPEED.get(obj)), 4)
        if PROBE_CAPTURE:
            self.camera.capture(os.path.join(self.out, f"cap{rec['iter']}_after_close"))
            rec["probe_state"] = {k: self.st()["arms"][ARM].get(k) for k in ("q", "grip", "fingers", "tcp")}
        if jaws["closed"] < HOLD_MIN:
            self.say(f"{obj}: jaws closed to {jaws['closed'] * 1000:.1f} mm: nothing grasped, backing off")
            self.grip(open_w)
            self.rig.allow(obj, hand)
            self.rig.allow("table", hand[:2])
            m = self.move("back_off", pose7(self.geo.pre_grasp(p["T_g"], p["d_pre"])), planner="lin", kind="retreat")
            self.rig.allow(obj, hand, False)
            self.rig.allow("table", hand[:2], False)
            moves.append(m)
            if not m["ok"] or not self.go_home(moves, obj):
                return NO_PLAN + " (after an empty grasp)"
            return "grasp failed (empty jaws)"
        moves.append(self.run_traj("lift", *p["lift"]))
        jaws["after_lift"] = round(self.jaw(), 4)
        if jaws["after_lift"] < HOLD_MIN:
            self.say(f"{obj}: lost during the lift (jaws {jaws['after_lift'] * 1000:.1f} mm)")
            self.go_home(moves, obj)
            return "dropped during lift"
        moves.append(self.run_traj("carry_to_drop", *p["carry"]))
        jaws["at_drop"] = round(self.jaw(), 4)
        if jaws["at_drop"] < HOLD_MIN:
            self.say(f"{obj}: lost during the carry (jaws {jaws['at_drop'] * 1000:.1f} mm)")
            self.go_home(moves, obj)
            return "dropped during carry"
        self.grip(0.07, settle=1.0)            # let it fall before the hand moves
        self.dropped.append(p["drop_xy"])
        self.rig.remove_object(obj)            # released: in the tub now, not part of the scene any more
        # Pilz LIN back along the approach, else straight up; if neither line is feasible, OMPL home goes from here
        T_now = self.T(self.q())
        T_up = T_now.copy()
        T_up[2, 3] += pp.RETREAT
        for T_r in (self.geo.retreat(T_now), T_up):
            m = self.move("retreat", pose7(T_r), planner="lin", kind="retreat")
            moves.append(m)
            if m["ok"]:
                break
        if not self.go_home(moves):
            return NO_PLAN + " (after the release)"
        return "released over the bin"

    # ------------------------------------------------------------ main loop
    def run(self, order=None, out=None):
        """Clear the objects of order (default self.order) into the bin; out: new output dir (trace,
        captures) for this run. Returns the summary (verdict "clean" = none of them left on the table)."""
        if order is not None:
            self.order = list(order)
        if out is not None:
            self.out = out
            os.makedirs(out, exist_ok=True)
        self.trace = []
        t_start = time.time()
        while self.st()["t"] < 1.5:          # objects settle after the unpause
            time.sleep(0.05)
        sim_t0 = self.st()["t"]
        attempts = {o: 0 for o in OBJECTS}
        outcome = {o: None for o in OBJECTS}
        cleared_seen = set()
        history = {o: [] for o in OBJECTS}      # per object: scene signature, grasp and outcome of each attempt
        gave_up = {}
        first, last, relations = None, None, []
        k = 0
        verdict = "max iterations"
        while k < self.max_iters:
            k += 1
            rec = dict(iter=k, sim_t=round(self.st()["t"], 2))
            self.trace.append(rec)
            cap, t_cap = self.capture(k)
            rec.update(capture=cap, capture_s=round(t_cap, 2))
            t0 = time.time()
            try:
                perc = perceive(cap, cap)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"perception: {e}"
                self.say(rec["error"])
                verdict = "perception error"
                break
            rec["perceive_s"] = round(time.time() - t0, 2)
            rec["perception_timings"] = perc["timings"]
            res = perc["results"]
            est = {}
            for o in OBJECTS + ("bin",):
                r = res.get(o, {})
                est[o] = dict(ok=r.get("ok"), pose=r.get("pose"), confidence=r.get("confidence"),
                              n_points=r.get("n_points"), views=r.get("views"), in_bin=r.get("in_bin"),
                              drop_point=r.get("drop_point"),
                              supported_by=r.get("supported_by"), supports=r.get("supports"),
                              error=r.get("error"))
            rec["estimates"] = est
            relations = perc.get("relations", [])
            rec["relations"] = [f"{r['subject']} {r['relation']} {r['object']}" for r in relations]
            first, last = first or est, est
            rec["masks"] = os.path.join(cap, "masks")
            self.say(f"iter {k}: " + "; ".join(
                f"{o} {'-' if not e['ok'] else ('IN BIN' if e['in_bin'] else ('' if o == 'bin' else 'table'))} "
                f"{'' if not e['ok'] else (e['pose']['x'], e['pose']['y'], e['pose']['yaw_deg'])}"
                for o, e in est.items() if e["ok"] or o in self.order + ["bin"]) + f" (perceive {rec['perceive_s']} s)"
                + (f"; {rec['relations']}" if relations else ""))
            if not res["bin"].get("ok"):
                rec["decision"] = "bin not found"
                verdict = "bin not found"
                break
            for o in OBJECTS:
                if res.get(o, {}).get("in_bin") or not res.get(o, {}).get("ok"):
                    if attempts[o] and o not in cleared_seen:
                        cleared_seen.add(o)
                        outcome[o] = "cleared" if res[o].get("in_bin") else "cleared (not detected any more)"
            todo = [o for o in self.order if o in on_table(res)]
            # an unchanged scene would get the identical plan again (task 7b: 3x the same infeasible plan):
            # leave out grasps already tried on this very scene, give up on an object whose plan failed on it
            exclude = {}
            for o in todo:
                same = [h for h in history[o] if same_scene(h["sig"], scene_sig(res, o))]
                exclude[o] = sorted({h["grasp"].replace("_flipped", "") for h in same if h["grasp"]})
                if attempts[o] < self.max_attempts and same and same[-1]["outcome"] == NO_PLAN:
                    attempts[o] = self.max_attempts
                    gave_up[o] = (f"no feasible plan and the scene is unchanged since attempt {same[-1]['attempt']}"
                                  f" (excluded grasps: {exclude[o] or 'none'})")
                    self.say(f"{o}: giving up: {gave_up[o]}")
            todo_ok = [o for o in todo if attempts[o] < self.max_attempts]
            # task S: never pick an object something stands on (e.g. the plate under the cup)
            blocked = {o: res[o].get("supports") for o in todo_ok if res[o].get("supports")}
            todo_ok = [o for o in todo_ok if o not in blocked]
            if blocked:
                rec["blocked"] = blocked
            if not todo:
                rec["decision"] = "nothing left outside the bin"
                verdict = "clean"
                break
            if not todo_ok and blocked:
                rec["decision"] = "blocked: " + "; ".join(f"{o} has {v} on top" for o, v in blocked.items())
                verdict = "blocked"
                for o, v in blocked.items():
                    outcome[o] = f"blocked: {', '.join(v)} on top"
                break
            if not todo_ok:
                rec["decision"] = f"gave up on {todo}: " + "; ".join(
                    f"{o}: {gave_up.get(o, f'{self.max_attempts} attempts')}" for o in todo)
                verdict = "gave up"
                for o in todo:
                    outcome[o] = "failed: " + gave_up.get(o, f"{self.max_attempts} attempts")
                break
            obj = todo_ok[0]
            attempts[obj] += 1
            rec.update(decision=f"pick {obj}", object=obj, attempt=attempts[obj])
            if exclude[obj]:
                rec["excluded_grasps"] = exclude[obj]
            self.say(f"pick {obj} (attempt {attempts[obj]}/{self.max_attempts})"
                     + (f", scene unchanged: not again {exclude[obj]}" if exclude[obj] else ""))
            t0 = time.time()
            s0 = self.st()["t"]
            try:
                rec["outcome"] = self.attempt(obj, perc, rec, exclude=exclude[obj])
            except (TimeoutError, RuntimeError) as e:
                rec["outcome"] = f"error: {e}"
            history[obj].append(dict(sig=scene_sig(res, obj), attempt=attempts[obj], outcome=rec["outcome"],
                                     grasp=(rec.get("plan") or {}).get("grasp")))
            rec.update(attempt_wall_s=round(time.time() - t0, 1), attempt_sim_s=round(self.st()["t"] - s0, 1))
            self.say(f"{obj}: {rec['outcome']} ({rec['attempt_wall_s']} s wall)")
            self.dump()
        retries = {o: max(0, a - 1) for o, a in attempts.items()}
        summary = dict(verdict=verdict, iterations=k, attempts=attempts, retries=retries,
                       retries_total=sum(retries.values()), outcome=outcome, order=self.order,
                       initial_estimates=first, final_estimates=last, final_relations=relations,
                       attempt_outcomes={o: [h["outcome"] for h in history[o]] for o in OBJECTS if history[o]},
                       wall_s=round(time.time() - t_start, 1), sim_s=round(self.st()["t"] - sim_t0, 1),
                       timings=self.timing_summary())
        self.dump(summary)
        return summary

    def timing_summary(self):
        acc = {}

        def add(k, v):
            if v is not None:
                acc.setdefault(k, []).append(float(v))
        for r in self.trace:
            add("capture_s", r.get("capture_s"))
            add("perceive_s", r.get("perceive_s"))
            pt = r.get("perception_timings") or {}
            add("segment_s", pt.get("segment_s"))
            add("estimate_s", pt.get("estimate_s"))
            add("pick_plan_s", (r.get("plan") or {}).get("plan_s"))
            for k, v in ((r.get("plan") or {}).get("segments_plan_s") or {}).items():
                add(f"{k}_plan_s", v)
            add("attempt_wall_s", r.get("attempt_wall_s"))
            for m in r.get("moves", []):
                if m["move"] in ("retreat", "home", "back_off"):       # planned when executed
                    add(f"{m['move']}_plan_s", m.get("plan_s"))
                add(f"{m['move']}_exec_wall_s", m.get("exec_wall_s"))
        return {k: dict(n=len(v), mean=round(float(np.mean(v)), 2), max=round(float(np.max(v)), 2)) for k, v in acc.items()}

    def dump(self, summary=None):
        with open(os.path.join(self.out, "trace.json"), "w") as f:
            json.dump(jsonable(self.trace), f, indent=1)
        if summary is not None:
            with open(os.path.join(self.out, "loop_summary.json"), "w") as f:
                json.dump(jsonable(summary), f, indent=1)


def main(argv, camera, robot):
    ap = argparse.ArgumentParser(prog="loop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default=os.environ.get("LOOP_ORDER") or "cup,bowl,plate")
    ap.add_argument("--max-iters", type=int, default=10)
    ap.add_argument("--no-unpause", action="store_true", help="read by tools/entry.py (sim backend)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    loop = Loop(a.out, a.order.split(","), a.max_iters, camera, robot)
    try:
        s = loop.run()
    except Exception as e:  # noqa: BLE001 - always release the scorer
        loop.dump(dict(verdict=f"crashed: {type(e).__name__}: {e}"))
        loop.say("LOOP_END " + json.dumps({"verdict": f"crashed: {type(e).__name__}: {e}"}))
        raise
    loop.say("LOOP_END " + json.dumps(jsonable({k: s[k] for k in ("verdict", "attempts", "retries")})))
    print(json.dumps(jsonable(s), indent=1), flush=True)
    return 0 if s["verdict"] == "clean" else 1

