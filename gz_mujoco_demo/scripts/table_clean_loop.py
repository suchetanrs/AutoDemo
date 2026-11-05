#!/usr/bin/env python3
"""Task 7: closed-loop table cleaning from perception only (no sim ground truth in the loop).

Runs in the MoveIt image (piperx-moveit-jazzy, cwd /demo/moveit) next to:
  - the sim + scripts/piperx_bridge.py (gz image): joint trajectories, gripper, state, camera
    captures ({"cmd": "capture"}) and status lines, all over the UDP bridge;
  - the perception service (grasp image, `./run.sh seg-serve`-like, POST /perceive): masks (task 5),
    object poses / grasps / bin drop point (task 6) and "in_bin" per object.
This process never talks to Gazebo: it sees the world only through camera captures, the arm's
joint state and the gripper opening (what the real rig has).

Loop: capture -> perceive -> pick the first object of ORDER that is detected outside the bin ->
planning scene from perception (table plane, bin walls from the bin estimate, the other objects as
boxes) -> task 4's Planner (scripts/pick_planner.py) on the estimated poses picks the grasp, the
drop pose and the scripted segments -> execute:
  open, MoveIt (OMPL) to the pre-grasp | scripted line approach | close | scripted line lift |
  MoveIt carry to the drop pose (checked with the carried object vs the bin) | open | scripted
  retreat | MoveIt home | close (wrist cameras see the scene as at the start)
-> re-capture. Grasp failure = the jaws close (nearly) fully, i.e. nothing between the fingers
(after closing, after the lift, before opening over the bin); then back off, go home, re-perceive
and retry (at most MAX_ATTEMPTS per object). Done when no object of ORDER is detected outside the bin.
An object something stands on (perception "supports", e.g. the plate under a cup) is skipped until
that is gone. A MoveIt failure (planning / validation) falls back to task 4's checked scripted path
(counted). Loop.run(order=[obj]) is also the body of the pick_<obj>_place_in_tub skills (skills/).

  python3 /demo/scripts/table_clean_loop.py --out /demo/output/table_clean/ep1
Writes OUT/trace.json (every iteration: masks dir, estimates, plan, moves, jaws, timings, outcome),
OUT/loop_summary.json and OUT/cap<k>/ (capture + perception masks / renders); sends
"LOOP_END {json}" on the status topic (the scorer, scripts/table_clean_score.py, waits for it).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "moveit"), os.path.join(ROOT, "perception")):
    sys.path.insert(0, p)
import piperx_kin as pk  # noqa: E402
import pick_planner as pp  # noqa: E402
from autodemo_perception.client import perceive  # noqa: E402
from piperx_ik import joint_path  # noqa: E402
from piperx_moveit.api import BridgeClient, PiperXMoveIt, quat_from_matrix  # noqa: E402

ARM = pp.ARM
OBJECTS = ("plate", "bowl", "cup")      # pickable objects the perception service reports
MAX_ATTEMPTS = int(os.environ.get("LOOP_MAX_ATTEMPTS", 3))      # 1 + 2 retries per object
HOLD_MIN = 0.0025           # jaw opening [m] above which something is between the fingers
# jaws closed as a ramp of this many small steps over CLOSE_RAMP_S sim s (task S: a step command to 0 hits a
# small curved cup wall at up to ~1 m/s and the inner finger tunnels through it; the plate / bowl keep the step)
CLOSE_RAMP = {"cup": 20}
CLOSE_RAMP_S = 1.0
CARRY_SLOW = float(os.environ.get("LOOP_CARRY_SLOW", 2.0))       # min time stretch of MoveIt carry moves
CARRY_VMAX = float(os.environ.get("LOOP_CARRY_VMAX", 0.35))      # rad/s peak joint speed while carrying
MOVEIT_TRIES = 4
SWING_CLEAR = float(os.environ.get("LOOP_SWING_CLEAR", 0.0))   # m, swung object vs the bin wall band
SWING_DEG = float(os.environ.get("LOOP_SWING_DEG", 10.0))   # carried object may turn this much about the jaw axis (T4 saw ~20 deg after the lift)
PLAN_BUDGET_S = 90.0         # wall budget of task 4's grasp + drop search (an unreachable object takes minutes)
TABLE = {k: tuple(v) for k, v in pk.GEOMETRY["lightbox_inner"].items() if k in "xy"}   # lightbox floor (generated)
# failure-injection probe (not used by the DoD runs): "plate:0.03,0.02" shifts the plate's estimated
# pose by (dx, dy) m on its FIRST attempt only, to exercise grasp-failure detection and retries
INJECT = os.environ.get("LOOP_INJECT", "")
# diagnosis probe: LOOP_PROBE_CAPTURE=1 also captures every camera right before and after closing the jaws
PROBE_CAPTURE = os.environ.get("LOOP_PROBE_CAPTURE", "") == "1"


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


def capture_via(bridge, d, timeout=180):
    """One synchronized capture of every rig camera into d through the bridge -> (d, wall s)."""
    done = os.path.join(d, "capture_done.json")
    if os.path.exists(done):
        os.remove(done)
    t0 = time.time()
    bridge.send({"cmd": "capture", "out": d})
    while not os.path.exists(done):
        if time.time() - t0 > timeout:
            raise TimeoutError("capture did not finish")
        time.sleep(0.1)
    time.sleep(0.05)
    r = json.load(open(done))
    if not r["ok"]:
        raise RuntimeError(f"capture failed: {r['message']}")
    return d, time.time() - t0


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
    def __init__(self, out, order, max_iters, bridge=None, node_name="table_clean_loop"):
        self.out = out
        self.order = order
        self.max_iters = max_iters
        self.max_attempts = MAX_ATTEMPTS
        # the world starts paused (sim_test.py starts the MP4, then unpauses) and publishes no
        # state until then: wait for it here, MoveItPy's own wait is short
        if bridge is None:
            bridge = BridgeClient()
            bridge.wait(timeout=600)
        self.rig = PiperXMoveIt(node_name=node_name, bridge=bridge, unpause=False)
        self.planner = pp.Planner(say=self.say)
        self.planner.planned_moves = True       # MoveIt plans pre-grasp / carry: a blocked scripted path is no veto
        self.trace = []
        self.scene_ids = []
        self.tid = int(time.time()) % 100000 * 10 + 5

    # ------------------------------------------------------------ io
    def say(self, text):
        print(f"[loop] {text}", flush=True)
        try:
            self.rig.bridge.send({"cmd": "status", "text": f"[loop] {text}"[:8000]})
        except Exception:  # noqa: BLE001 - status lines are best effort
            pass

    def st(self):
        return self.rig.sim_state()

    def q(self):
        return np.array(self.st()["arms"][ARM]["q"])

    def jaw(self):
        return float(self.st()["arms"][ARM]["grip"])

    def wait_sim(self, dt):
        self.rig.bridge.wait_sim(dt)

    def grip(self, w, dt=1.0):
        self.rig.bridge.send({"cmd": "grip", "arm": ARM, "w": float(w)})
        self.wait_sim(dt)
        return self.jaw()

    def close_jaws(self, obj, w_open):
        """Close the jaws (target 0) and return the opening: one step, or a ramp for CLOSE_RAMP objects."""
        n = CLOSE_RAMP.get(obj, 0)
        for i in range(1, n):
            self.rig.bridge.send({"cmd": "grip", "arm": ARM, "w": float(w_open * (1 - i / n))})
            self.wait_sim(CLOSE_RAMP_S / n)
        return self.grip(0.0, 1.0)

    def capture(self, k):
        return capture_via(self.rig.bridge, os.path.join(self.out, f"cap{k}"))

    # ------------------------------------------------------------ execution
    def exec_tq(self, ts, qs, slow=1.0, settle_tol=0.01, settle_timeout=3.0):
        """Play a joint trajectory (t, q) of the right arm in the sim (one /piperx/joint_traj via
        the bridge), wait for the end + settling. -> (final joint error, wall s)."""
        ts, qs = np.asarray(ts, float) * slow, np.asarray(qs, float)
        n = max(2, min(200, len(ts)))
        tt = np.linspace(0, ts[-1], n) if len(ts) > n else ts
        qq = np.stack([np.interp(tt, ts, qs[:, k]) for k in range(6)], 1)
        self.tid += 1
        tid = self.tid
        t0 = time.time()
        b = self.rig.bridge
        b.send({"cmd": "traj", "id": tid, "arms": {ARM: {"t": np.round(tt, 4).tolist(), "q": np.round(qq, 5).tolist()}}})
        b.wait(lambda s: s.get("traj", {}).get("id") == tid, timeout=10)
        s = b.wait(lambda s: s["traj"]["id"] == tid and s["traj"]["done"], timeout=60 + 20 * float(tt[-1]))
        err = lambda s: float(np.max(np.abs(np.array(s["arms"][ARM]["q"]) - qq[-1])))  # noqa: E731
        t_done = s["t"]
        s = b.wait(lambda s: err(s) < settle_tol or s["t"] > t_done + settle_timeout, timeout=60 + 20 * settle_timeout)
        return err(s), time.time() - t0

    def traj_tq(self, traj):
        msg = traj.get_robot_trajectory_msg().joint_trajectory
        names = list(msg.joint_names)
        idx = [names.index(f"{ARM}_joint{i}") for i in range(1, 7)]
        ts = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points])
        qs = np.array([list(p.positions) for p in msg.points])[:, idx]
        return ts, qs

    def plan_from_current(self, goal_q, tries=3):
        """OMPL plan of the right arm from the planning scene's current state (set to the sim state
        here), so an attached (carried) object is part of the collision checks; the api's plan()
        starts from a fresh RobotState, which drops attached bodies."""
        from moveit.planning import PlanRequestParameters
        st = self.st()
        with self.rig.psm.read_write() as sc:
            cs = sc.current_state
            for a in ("left", "right"):
                cs.set_joint_group_positions(f"{a}_arm", np.array(st["arms"][a]["q"], float))
                cs.set_joint_group_positions(f"{a}_gripper", np.array([float(np.clip(st["arms"][a]["grip"], 0, 0.1))]))
            cs.update()
            sc.current_state = cs
        pc = self.rig.moveit.get_planning_component(f"{ARM}_arm")
        pc.set_start_state_to_current_state()
        pc.set_goal_state(robot_state=self.rig.robot_state(st, override={ARM: goal_q}))
        params = PlanRequestParameters(self.rig.moveit, "ompl_rrtc")
        for _ in range(tries):
            r = pc.plan(single_plan_parameters=params)
            if r:
                return r.trajectory, {"error": None}
        return None, {"error": "planner failed (with the carried object)"}

    def attach(self, obj, T_to, swing=True):
        """Carried object as a box attached to the TCP (pose from the planned grasp, T_to = object in
        the TCP frame), allowed to touch the gripper."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        from shape_msgs.msg import SolidPrimitive
        # box = TCP-frame bounds of the object over its swing about the jaw axis, + 1 cm
        # (swing=False: the rigid object + 5 mm, the second half of the carry tries)
        P = np.vstack([(Ts @ np.c_[self.planner.models[obj].pts, np.ones(len(self.planner.models[obj].pts))].T).T[:, :3]
                       for Ts in (self.swings(T_to) if swing else [T_to])])
        pad = 0.01 if swing else 0.005
        lo, hi = P.min(0) - pad, P.max(0) + pad
        c = (lo + hi) / 2
        aco = AttachedCollisionObject()
        aco.link_name = f"{ARM}_tcp"
        aco.touch_links = [f"{ARM}_gripper_link1", f"{ARM}_gripper_link2", f"{ARM}_gripper_base", f"{ARM}_tcp"]
        co = aco.object
        co.header.frame_id, co.id, co.operation = f"{ARM}_tcp", "held", CollisionObject.ADD
        co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in hi - lo]))
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, c)
        p.orientation.w = 1.0
        co.primitive_poses.append(p)
        with self.rig.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)

    @staticmethod
    def swings(T_to):
        """Object-in-TCP transforms for a turn of -SWING..+SWING about the jaw (x) axis through the fingertips."""
        out = []
        for a in (-SWING_DEG, 0.0, SWING_DEG):
            c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.eye(4)
            R[1:3, 1:3] = [[c, -s_], [s_, c]]
            P = np.eye(4)
            P[2, 3] = pp.TIP
            out.append(P @ R @ np.linalg.inv(P) @ T_to)
        return out

    def carry_problems(self, qs, obj, T_to, T_bin, others):
        """Task 4's rigid check of the carried object + the object swung +-SWING_DEG in the jaws must stay
        out of the bin's wall band (outer footprint + SWING_CLEAR minus the opening) below rim + SWING_CLEAR."""
        pr = self.planner.path_problems(qs, T_bin, others, (obj, T_to), grip=0.0)
        if pr:
            return pr
        m = self.planner.bin_meta
        mdl = self.planner.models[obj]
        rim = m["rim_height"] + SWING_CLEAR
        n = len(qs)
        for k in range(0, n, max(1, n // 60)):
            T = self.planner.kin.fk(qs[k])
            for Ts in self.swings(T_to):
                Pl = (mdl.world_pts(T @ Ts) - T_bin[:3, 3]) @ T_bin[:3, :3]
                outer = (np.abs(Pl[:, 0]) < m["size"][0] / 2 + SWING_CLEAR) & (np.abs(Pl[:, 1]) < m["size"][1] / 2 + SWING_CLEAR)
                inner = (np.abs(Pl[:, 0]) < m["inner_top"][0] / 2 - 0.005) & (np.abs(Pl[:, 1]) < m["inner_top"][1] / 2 - 0.005)
                if (outer & ~inner & (Pl[:, 2] < rim)).any():
                    return [f"{obj} (swung in the jaws) crosses the bin wall at sample {k}"]
                if (Pl[:, 2] + T_bin[2, 3] < -0.002).any():
                    return [f"{obj} (swung) drags on the floor at sample {k}"]
        return []

    def detach(self):
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        aco = AttachedCollisionObject()
        aco.link_name = f"{ARM}_tcp"
        aco.object.id, aco.object.operation = "held", CollisionObject.REMOVE
        with self.rig.psm.read_write() as sc:
            sc.process_attached_collision_object(aco)
        self.rig.remove_object("held")

    def move(self, name, goal_q, fallback=None, check=None, slow=1.0, carrying=False, vmax=None, on_half=None):
        """MoveIt (OMPL, collision-aware, current perception scene) to joint goal_q; check(qs) -> list of
        problems (extra validation, e.g. the carried object vs the bin) triggers a re-plan; after
        MOVEIT_TRIES failures the scripted fallback (ts, qs) is played (it starts at the planner's
        assumed start, the current state within a few mrad)."""
        rec = dict(move=name, planner="moveit", tries=0, problems=[])
        t0 = time.time()
        tq = None
        for k in range(MOVEIT_TRIES * (2 if carrying else 1)):
            rec["tries"] = k + 1
            if on_half and k == MOVEIT_TRIES:
                on_half()
                rec["problems"].append("-> rigid attached box")
            if carrying:
                traj, info = self.plan_from_current(np.asarray(goal_q, float))
            else:
                traj, info = self.rig.plan(ARM, joints=list(map(float, goal_q)))
            if traj is None:
                rec["problems"].append(info["error"])
                if info["error"] in ("goal state in collision", "no collision-free IK solution"):
                    break
                continue
            ts, qs = self.traj_tq(traj)
            pr = check(qs) if check else []
            if pr:
                rec["problems"].append(pr[0])
                continue
            tq = (ts, qs)
            if vmax:        # stretch so that no joint exceeds vmax (TOTG plans at 1 rad/s)
                peak = float(np.max(np.abs(np.diff(qs, axis=0)) / np.maximum(np.diff(ts), 1e-6)[:, None]))
                slow = max(slow, peak / vmax)
                rec["slow"] = round(slow, 2)
            break
        rec["plan_s"] = round(time.time() - t0, 3)
        if tq is None:
            if fallback is None:
                rec.update(ok=False)
                self.say(f"{name}: MoveIt failed ({rec['problems'][-3:]}), no fallback")
                return rec
            rec["planner"] = "scripted-fallback"
            tq, slow = fallback, 1.0
            self.say(f"{name}: MoveIt failed ({rec['problems'][-3:]}), task 4 scripted path instead")
        err, wall = self.exec_tq(*tq, slow=slow)
        idx = np.linspace(0, len(tq[1]) - 1, min(12, len(tq[1]))).round().astype(int)
        rec.update(ok=True, duration_s=round(float(tq[0][-1]) * slow, 2), exec_wall_s=round(wall, 2),
                   final_err=round(err, 4), path_q=np.asarray(tq[1])[idx].round(3))   # for diagnosis
        return rec

    def scripted(self, name, tq, slow=1.0):
        err, wall = self.exec_tq(*tq, slow=slow)
        return dict(move=name, planner="scripted", ok=True, duration_s=round(float(tq[0][-1]) * slow, 2),
                    exec_wall_s=round(wall, 2), final_err=round(err, 4))

    # ------------------------------------------------------------ planning scene (perception)
    def set_scene(self, table_z, T_bin, objs):
        for i in self.scene_ids:
            self.rig.remove_object(i)
        self.scene_ids = []

        def box(name, T, centre_l, size):
            c = T[:3, :3] @ np.asarray(centre_l) + T[:3, 3]
            self.rig.add_box(name, c, size, quat_from_matrix(T[:3, :3]))
            self.scene_ids.append(name)
        cx, cy = np.mean(TABLE["x"]), np.mean(TABLE["y"])
        box("table", np.eye(4), (cx, cy, table_z - 0.01), (TABLE["x"][1] - TABLE["x"][0], TABLE["y"][1] - TABLE["y"][0], 0.02))
        if T_bin is not None:
            m = self.planner.bin_meta
            L, W, H = m["size"]
            t = 0.01                        # walls modelled 1 cm thick (real 4 mm + lip)
            box("bin_floor", T_bin, (0, 0, 0.005), (L, W, 0.01))
            box("bin_wall_xp", T_bin, (L / 2 - t / 2, 0, H / 2), (t, W, H))
            box("bin_wall_xn", T_bin, (-L / 2 + t / 2, 0, H / 2), (t, W, H))
            box("bin_wall_yp", T_bin, (0, W / 2 - t / 2, H / 2), (L, t, H))
            box("bin_wall_yn", T_bin, (0, -W / 2 + t / 2, H / 2), (L, t, H))
        for n, T in objs.items():
            meta = self.planner.models[n].meta
            lo, hi = np.array(meta["bbox_min"]), np.array(meta["bbox_max"])
            box(n, T, (lo + hi) / 2, hi - lo)

    # ------------------------------------------------------------ one pick attempt
    def attempt(self, obj, perc, rec, exclude=()):
        """Plan + execute one pick of obj from the perception result (grasp labels in exclude not used).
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
        try:
            self.planner.deadline = time.time() + PLAN_BUDGET_S
            p = self.planner.plan_object(obj, T_obj, T_bin, others, self.q(), exclude=exclude)
        except RuntimeError as e:
            rec["plan"] = dict(ok=False, error=str(e)[:500], plan_s=round(time.time() - t0, 3))
            return "no feasible grasp/drop plan"
        rec["plan"] = dict(ok=True, grasp=p["label"], grasp_tcp=p["T_g"][:3, 3], drop_tcp=p["T_d"][:3, 3],
                           desc=p["desc"], plan_s=round(time.time() - t0, 3),
                           scripted_to_pre=p["to_pre"] is not None, scripted_transit=p["transit"] is not None)
        moves = rec["moves"] = []
        jaws = rec["jaws"] = {}
        t1 = time.time()
        self.set_scene(table_z, T_bin, {obj: T_obj, **others})
        rec["scene_s"] = round(time.time() - t1, 3)
        self.grip(pp.OPEN_W[obj], 0.3)
        q_pre = p["q_pre"]
        m = self.move("to_pregrasp", q_pre, fallback=p["to_pre"])
        moves.append(m)
        if not m["ok"]:
            return "no path to the pre-grasp"
        moves.append(self.scripted("approach", p["approach"]))
        if PROBE_CAPTURE:
            capture_via(self.rig.bridge, os.path.join(self.out, f"cap{rec['iter']}_before_close"))
        jaws["closed"] = round(self.close_jaws(obj, pp.OPEN_W[obj]), 4)
        if PROBE_CAPTURE:
            capture_via(self.rig.bridge, os.path.join(self.out, f"cap{rec['iter']}_after_close"))
            rec["probe_state"] = {k: self.st()["arms"][ARM].get(k) for k in ("q", "grip", "fingers", "tcp")}
        if jaws["closed"] < HOLD_MIN:
            self.say(f"{obj}: jaws closed to {jaws['closed'] * 1000:.1f} mm: nothing grasped, backing off")
            self.grip(pp.OPEN_W[obj], 0.5)
            ts, qs = p["approach"]
            moves.append(self.scripted("back_off", (ts, qs[::-1])))
            self.go_home(moves, obj)
            return "grasp failed (empty jaws)"
        moves.append(self.scripted("lift", p["lift"]))
        jaws["after_lift"] = round(self.jaw(), 4)
        if jaws["after_lift"] < HOLD_MIN:
            self.say(f"{obj}: lost during the lift (jaws {jaws['after_lift'] * 1000:.1f} mm)")
            self.go_home(moves, obj)
            return "dropped during lift"
        # carry: the target is in the hand now (attached to the TCP instead of a world obstacle)
        self.rig.remove_object(obj)
        self.attach(obj, p["T_to"])

        def check(qs):
            return self.carry_problems(qs, obj, p["T_to"], T_bin, others)
        if p["transit"] is not None:
            rec["fallback_carry_problems"] = check(p["transit"][1])
        q_d = p["q_d"]
        def rigid():
            self.detach()
            self.attach(obj, p["T_to"], swing=False)
        m = self.move("carry_to_drop", q_d, fallback=p["transit"], check=check, slow=CARRY_SLOW, carrying=True,
                      vmax=CARRY_VMAX, on_half=rigid)
        self.detach()
        moves.append(m)
        if not m["ok"]:
            return "no carry path"
        jaws["at_drop"] = round(self.jaw(), 4)
        if jaws["at_drop"] < HOLD_MIN:
            self.say(f"{obj}: lost during the carry (jaws {jaws['at_drop'] * 1000:.1f} mm)")
            self.go_home(moves, obj)
            return "dropped during carry"
        self.grip(0.07, 1.5)
        ts, qs = joint_path(self.q(), p["q_up"], vmax=0.5)
        moves.append(self.scripted("retreat", (ts, qs)))
        self.go_home(moves, obj)
        return "released over the bin"

    def go_home(self, moves, obj):
        # the target may be in the hand / bin / anywhere near the hand now: not an obstacle on the way home
        self.rig.remove_object(obj)
        m = self.move("home", pk.HOME, fallback=joint_path(self.q(), pk.HOME, vmax=pp.JOINT_VMAX))
        moves.append(m)
        self.grip(0.0, 0.5)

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
                              grasp=(r.get("grasp") or {}).get("label"), drop_point=r.get("drop_point"),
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
                exclude[o] = sorted({h["grasp"] for h in same if h["grasp"]})
                if attempts[o] < self.max_attempts and same and same[-1]["outcome"] == "no feasible grasp/drop plan":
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
                       timings=self.timing_summary(),
                       moveit_fallbacks=sum(m["planner"] == "scripted-fallback" for r in self.trace for m in r.get("moves", [])))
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
            add("grasp_drop_plan_s", (r.get("plan") or {}).get("plan_s"))
            add("attempt_wall_s", r.get("attempt_wall_s"))
            for m in r.get("moves", []):
                add(f"{m['move']}_plan_s", m.get("plan_s"))
                add(f"{m['move']}_exec_wall_s", m.get("exec_wall_s"))
        return {k: dict(n=len(v), mean=round(float(np.mean(v)), 2), max=round(float(np.max(v)), 2)) for k, v in acc.items()}

    def dump(self, summary=None):
        with open(os.path.join(self.out, "trace.json"), "w") as f:
            json.dump(jsonable(self.trace), f, indent=1)
        if summary is not None:
            with open(os.path.join(self.out, "loop_summary.json"), "w") as f:
                json.dump(jsonable(summary), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default=os.environ.get("LOOP_ORDER") or "cup,bowl,plate")
    ap.add_argument("--max-iters", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    loop = Loop(a.out, a.order.split(","), a.max_iters)
    try:
        s = loop.run()
    except Exception as e:  # noqa: BLE001 - always release the scorer
        loop.dump(dict(verdict=f"crashed: {type(e).__name__}: {e}"))
        loop.say("LOOP_END " + json.dumps({"verdict": f"crashed: {type(e).__name__}: {e}"}))
        raise
    loop.say("LOOP_END " + json.dumps(jsonable({k: s[k] for k in ("verdict", "attempts", "retries")})))
    print(json.dumps(jsonable(s), indent=1), flush=True)
    return 0 if s["verdict"] == "clean" else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)            # rclpy / MoveItPy teardown can hang
