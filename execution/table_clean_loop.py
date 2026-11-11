#!/usr/bin/env python3
"""Table clean (T7 / S / N): every table object into the bin with the RIGHT arm, from perception only.

ROS 2 only: perception node (/perception/perceive/table -> /perception/scene facts: objects, in_bin, supports) and
planning node (planning/client.py PlannerClient). No MoveIt here; works the same against the sim or the rig.

  loop: perceive -> load_scene -> the first object of ORDER on the table that nothing stands on (the cup before the
  plate it stands on) ->
    choose_grasp over its generated grasps (GRASP_RULE, planning/grasps/candidates.py) -> open, free move to the
    pre-grasp, straight approach, slow close (per object), attach, straight lift -> choose_grasp over drop poses over
    the bin (DROP: the object wholly over the opening, tilted about the TCP y axis) -> free carry, open, detach,
    straight retreat, home, close
  -> perceive again; stop when no object is left on the table (or every one left gave up) ->
  "[loop] LOOP_END {...}" on the status topic (the scorer, tools/table_clean_score.py, waits for it).

  python3 -m execution.table_clean_loop --out DIR [--order cup,bowl,plate]      (MoveIt image: rclpy + planning_interfaces)
Writes OUT/loop_summary.json (every iteration: perception, choices, moves, jaws, outcome) and OUT/perceive_<k>/.
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np

from assets import ASSETS
from planning.client import PlannerClient
from planning.grasps.candidates import candidates, graspable
from planning.piperx_kin import GEOMETRY, Rig
from planning.poses import back, matrix

ARM = "right"                   # only the right arm reaches the bin
OBJECTS = graspable("table")    # pickable = objects.yaml table objects with a grasps file (plate, bowl, cup)
# approach at least 20 deg down, within 90 deg of the base -> object heading, preferred 60 deg down; 30 best + twins
GRASP_RULE = dict(elev_deg=(20, 90), heading_max=90, reach_elev=60, max=30, twins=True)
# per object: the plate's best-scored grasps pinch its rim 10 cm off the CoM and it twists out of the jaws at the start
# of the carry (e2e cop601 3 of 4); pads within 6 cm of the CoM, nearest first = its dividers (task T4's grasp)
GRASP_RULES = {"plate": dict(GRASP_RULE, com=0.06)}
PRE = (0.08, 0.05)              # pre-grasp distances tried (a top-down plate pinch 8 cm up can be out of reach)
OPEN_MARGIN, MAX_OPEN = 0.03, 0.07      # approach opening = grasp width + 3 cm (<= 7 cm), else + 1 cm
# slow closes: a step close tunnels a thin wall / pushes the plate divider aside (task C)
CLOSE_SPEED = {"cup": 0.04, "bowl": 0.04, "plate": 0.02}
# carry speed (profile kind): the plate divider pinch slips in a fast carry (the slower lift scaling for it)
CARRY_SPEED = {"plate": "lift"}
HOLD_MIN = 0.0025               # jaw opening [m] above which something is between the fingers
LIFTS = ((0.10, 0.0), (0.06, 0.0), (0.06, 0.05))    # (up, away from the bin) [m]: straight up, then up + away
RETREAT = 0.06
DROP_UP = (-0.08, -0.04, 0.03, 0.05)    # object's lowest point vs the rim [m] (< 0: lowered into the bin, preferred: the
# high drops above the rim are at the edge of the reach and their carries swing the object off)
SWING_DEG = 12.0                # a pinched object hinges about the jaw axis: it stays over the opening over +- this
DROP_SPREAD = 0.12              # drops within this of an object already in the bin come last
DROP_MAX = 300                  # drop poses offered to choose_grasp
CARRY_TRIES = 4
DROP_PRE = 0.08                 # the free carry ends this far back along the approach; then straight to the drop pose
MAX_ATTEMPTS = int(os.environ.get("LOOP_MAX_ATTEMPTS", 3))
STATUS = "/table_clean/status"


class Fail(Exception):
    pass


def wait(fut, timeout):
    end = time.time() + timeout
    while not fut.done():
        if time.time() > end:
            raise Fail(f"no answer within {timeout:.0f} s")
        time.sleep(0.01)
    return fut.result()


def hull_points(name, n=400):
    """Collision-mesh vertices of an asset (object frame), thinned to ~n."""
    d = ASSETS / name
    pts = []
    for c in json.loads((d / "model.json").read_text())["collision"]:
        pts += [[float(v) for v in ln.split()[1:4]] for ln in open(d / c) if ln.startswith("v ")]
    pts = np.array(pts)
    return pts[:: max(1, len(pts) // n)]


BIN = json.loads((ASSETS / "bin" / "model.json").read_text())
SHOULDER = Rig().fk()[f"{ARM}_link2"][:3, 3]


def over_opening(P, T_bin, margin=0.015):
    L = (P - T_bin[:3, 3]) @ T_bin[:3, :3]
    return (np.abs(L[:, 0]) < BIN["inner_top"][0] / 2 - margin) & (np.abs(L[:, 1]) < BIN["inner_top"][1] / 2 - margin)


def drops(name, T_g, T_to, T_bin, avoid=()):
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
                out.append((float(near) + float(np.linalg.norm(p - SHOULDER)) + 0.001 * phi + 0.5 * up, len(out), T))
    return [o[2] for o in sorted(out, key=lambda o: o[:2])]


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


class TableClean:
    def __init__(self, out, order):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        self.out, self.order = out, order
        os.makedirs(out, exist_ok=True)
        self.pc = PlannerClient(wait=180)
        n = self.pc.node
        self.t, self.jaw, self.facts = 0.0, 0.0, None
        self.status = n.create_publisher(String, STATUS, 10)
        n.create_subscription(JointState, f"/{ARM}/joint_states", self._on_js, qos_profile_sensor_data)
        n.create_subscription(String, "/perception/scene", lambda m: setattr(self, "facts", json.loads(m.data)), QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    # ------------------------------------------------------------ ROS helpers
    def _on_js(self, m):
        self.t = max(self.t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        if f"{ARM}_gripper" in m.name:
            self.jaw = float(m.position[list(m.name).index(f"{ARM}_gripper")])

    def say(self, text):
        from std_msgs.msg import String
        print(f"[loop] {text}", flush=True)
        self.status.publish(String(data=f"[loop] {text}"[:8000]))

    def sleep(self, dt):
        t_end, w_end = self.t + dt, time.time() + 10 * dt + 5
        while self.t < t_end and time.time() < w_end:
            time.sleep(0.01)

    def perceive(self, tag):
        """/perception/perceive/table (images etc. into OUT/tag) -> the scene facts' results of this call."""
        from rclpy.parameter import Parameter
        from rclpy.parameter_client import AsyncParameterClient
        from std_srvs.srv import Trigger
        n, t0 = self.pc.node, time.time()
        params = AsyncParameterClient(n, "perception")
        if params.wait_for_services(10.0):
            wait(params.set_parameters([Parameter("out_dir", value=os.path.join(self.out, tag))]), 10.0)
        cli = n.create_client(Trigger, "/perception/perceive/table")
        if not cli.wait_for_service(timeout_sec=60):
            raise Fail("perception: no /perception/perceive/table")
        r = wait(cli.call_async(Trigger.Request()), 900.0)
        n.destroy_client(cli)
        if not r.success:
            raise Fail(f"perception: {r.message[:300]}")
        stamp = json.loads(r.message)["stamp"]
        while not (self.facts and abs(float(self.facts["stamp"]) - stamp) < 1e-6):
            if time.time() - t0 > 960:
                raise Fail("perception: no scene facts for this call")
            time.sleep(0.02)
        return self.facts["results"], round(time.time() - t0, 1)

    def move(self, rec, name, r):
        rec["moves"].append(dict(move=name, ok=r["ok"], plan_s=round(r.get("plan_time", 0.0), 2),
                                 duration_s=round(r.get("duration", 0.0), 2),
                                 collisions=r.get("executed_collisions"), message=r["message"][:200]))
        if not r["ok"]:
            raise Fail(f"no motion plan: {name}: {r['message'][:200]}")
        return r

    def choose(self, rec, name, oid, poses, **kw):
        t0 = time.time()
        g = self.pc.choose_grasp(ARM, oid, poses, **kw)
        rec["choices"].append(dict(choice=name, ok=g["ok"], index=g["index"], tried=g["tried"], of=len(poses),
                                   s=round(time.time() - t0, 2), message=g["message"][:200]))
        return g

    def grip(self, width, speed=0.0):
        r = self.pc.gripper(ARM, width, speed=speed)
        if not r["ok"]:
            raise Fail(f"gripper: {r['message']}")
        return r["width"]

    def holding(self, rec, key):
        rec["jaws"][key] = round(self.jaw, 4)
        if self.jaw < HOLD_MIN:
            raise Fail(f"dropped ({key}: jaws {self.jaw * 1000:.1f} mm)")

    # ------------------------------------------------------------ one pick
    def pick(self, rec, obj, T_obj, T_bin, under, avoid, table_z):
        """Grasp, lift, carry over the bin, release, home. Raises Fail."""
        cands = candidates(obj, T_obj, GRASP_RULES.get(obj, GRASP_RULE), arm=ARM)
        # the grasp choice without the table box: the fingertips of a low pinch (plate divider, bowl wall) sit on the
        # table (choose_grasp lets the hand touch the object only); every move below has the table again
        self.pc.remove("table")
        try:
            for d in PRE:
                g = self.choose(rec, f"grasp (pre {d})", obj, cands, pre_distance=d, check_approach=True)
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
        self.grip(w_open)
        self.move(rec, "to_pregrasp", self.pc.move_joints(ARM, g["pre_grasp_joints"], speed="transit"))
        for w in (w_open, g["width"] + 0.01):
            if w != w_open:
                self.grip(w)
            r = self.pc.move_ee(ARM, g["grasp"], linear=True, speed="approach", touch=touch, jaw_width=w)
            if r["ok"]:
                break
        self.move(rec, "approach", r)
        rec["jaws"]["closed"] = round(self.pc.close(ARM, speed=CLOSE_SPEED.get(obj, 0.02)) or 0.0, 4)
        if rec["jaws"]["closed"] < HOLD_MIN:
            self.grip(w)
            self.pc.move_ee(ARM, g["pre_grasp"], linear=True, speed="retreat", touch=touch)
            raise Fail("grasp failed (empty jaws)")
        self.pc.attach(ARM, obj)
        T_g = matrix(r["final_poses"][ARM])
        away = T_g[:2, 3] - T_bin[:2, 3]
        away /= max(np.linalg.norm(away), 1e-9)
        for up, d in LIFTS:
            T = T_g.copy()
            T[2, 3] += up
            T[:2, 3] += d * away
            r = self.pc.move_ee(ARM, T, linear=True, speed="lift", touch=["table"] + under)
            if r["ok"]:
                break
        self.move(rec, "lift", r)
        self.holding(rec, "after_lift")
        T_tcp = matrix(r["final_poses"][ARM])
        T_to = np.linalg.inv(T_tcp) @ self.pc.object_pose(obj)["T"]
        poses = drops(obj, T_tcp, T_to, T_bin, avoid)[:DROP_MAX]
        rec["drop_poses"] = len(poses)
        i0, w_held = 0, rec["jaws"]["after_lift"]
        for _ in range(CARRY_TRIES):
            rest = poses[i0:]
            gd = self.choose(rec, "drop pose", "", rest, widths=[w_held] * len(rest), pre_distance=DROP_PRE,
                             pre_width=w_held, check_approach=True, timeout=30.0)
            if not gd["ok"]:
                break
            i0 += gd["index"] + 1
            sp = CARRY_SPEED.get(obj, "carry")      # a straight carry (no OMPL swings of the pinched object), else free
            r = self.pc.move_ee(ARM, gd["pre_grasp"], linear=True, speed=sp)
            if not r["ok"]:
                r = self.pc.move_joints(ARM, gd["pre_grasp_joints"], speed=sp)
            rec["moves"].append(dict(move="carry", ok=r["ok"], plan_s=round(r.get("plan_time", 0.0), 2),
                                     duration_s=round(r.get("duration", 0.0), 2), collisions=r.get("executed_collisions"),
                                     message=r["message"][:200]))
            if r["ok"]:
                self.holding(rec, "over_bin")
                r = self.pc.move_ee(ARM, gd["grasp"], linear=True, speed=sp)
                rec["moves"].append(dict(move="to_drop", ok=r["ok"], duration_s=round(r.get("duration", 0.0), 2),
                                         message=r["message"][:200]))
                if r["ok"]:         # else (choose's line check passed, the move's did not): the next drop pose
                    break
        else:
            r = dict(ok=False)
        if not r["ok"]:
            raise Fail("no motion plan: carry to a drop pose over the bin")
        self.holding(rec, "at_drop")
        self.grip(MAX_OPEN)
        self.sleep(1.0)                 # let it fall before the hand moves
        self.pc.detach(obj, ARM)
        self.pc.remove(obj)             # in the bin now: the next perception call sees it there
        T = matrix(r["final_poses"][ARM])
        T_up = T.copy()
        T_up[2, 3] += RETREAT
        for T_r in (back(T, RETREAT), T_up):
            r = self.pc.move_ee(ARM, T_r, linear=True, speed="retreat", touch=["bin"])
            if r["ok"]:
                rec["moves"].append(dict(move="retreat", ok=True, duration_s=round(r.get("duration", 0.0), 2)))
                break
        self.move(rec, "home", self.pc.move_joints(ARM, "home", touch=["bin"]))
        self.pc.close(ARM)

    def recover(self, obj):
        """After a failure: nothing held, gripper open, home (the hand may touch the object and the table), closed."""
        if self.pc.object_pose(obj).get("attached_to"):
            self.pc.detach(obj, ARM)
        self.pc.open(ARM, MAX_OPEN)
        r = self.pc.move_joints(ARM, "home", touch=[obj, "table", "bin"])
        self.pc.close(ARM)
        return r["ok"]

    # ------------------------------------------------------------ episode
    def run(self, max_iters=10):
        t0 = time.time()
        while self.t < 2.0 and time.time() - t0 < 300:      # the world runs (sim time) and the objects settled
            time.sleep(0.05)
        attempts = {o: 0 for o in OBJECTS}
        summary = dict(order=self.order, iterations=[], attempts=attempts, verdict="max iterations")
        try:
            for k in range(1, max_iters + 1):
                res, dt = self.perceive(f"perceive_{k}")
                seen = {o: res[o] for o in OBJECTS + ("bin",) if (res.get(o) or {}).get("ok")}
                table = [o for o in self.order if o in seen and seen[o].get("in_bin") is False]
                self.say(f"iter {k} ({dt} s): " + "; ".join(
                    f"{o} {'IN BIN' if v.get('in_bin') else 'table' if o != 'bin' else ''} "
                    f"{(v['pose']['x'], v['pose']['y'])}" + (f" under {v['supports']}" if v.get("supports") else "")
                    for o, v in seen.items()))
                rec = dict(iter=k, perceive_s=dt, seen={o: dict(in_bin=v.get("in_bin"), supports=v.get("supports"),
                                                                pose=v.get("pose")) for o, v in seen.items()},
                           moves=[], choices=[], jaws={})
                summary["iterations"].append(rec)
                if "bin" not in seen:
                    summary["verdict"] = "bin not found"
                    break
                if not table:
                    summary["verdict"] = "clean"
                    break
                todo = [o for o in table if attempts[o] < MAX_ATTEMPTS and not seen[o].get("supports")]
                if not todo:
                    summary["verdict"] = "gave up: " + ", ".join(table)
                    break
                obj = todo[0]
                attempts[obj] += 1
                rec.update(object=obj, attempt=attempts[obj])
                sc = self.pc.load_scene(timeout=30)
                if not sc["ok"] or not {obj, "bin", "table"} <= set(sc["object_ids"]):
                    raise Fail(f"load_scene: {sc['message']} {sc.get('object_ids')}")
                self.say(f"pick {obj} (attempt {attempts[obj]}/{MAX_ATTEMPTS})")
                t1 = time.time()
                try:
                    self.pick(rec, obj, np.asarray(seen[obj]["T_obj"], float), np.asarray(seen["bin"]["T_obj"], float),
                              [u for u in seen[obj].get("supported_by") or [] if u in sc["object_ids"]],
                              [np.asarray(seen[o]["T_obj"])[:2, 3] for o in OBJECTS if o in seen and seen[o].get("in_bin")],
                              sc["table_z"])
                    rec["outcome"] = "released over the bin"
                except Fail as e:
                    rec["outcome"] = str(e)
                    self.recover(obj)
                rec["wall_s"] = round(time.time() - t1, 1)
                rec["plan_s"] = round(sum(c["s"] for c in rec["choices"]) + sum(m.get("plan_s", 0) for m in rec["moves"]), 1)
                self.say(f"{obj}: {rec['outcome']} ({rec['wall_s']} s, planning {rec['plan_s']} s, jaws {rec['jaws']})")
                self.dump(summary)
        except Fail as e:
            summary["verdict"] = f"error: {e}"
        retries = {o: max(0, a - 1) for o, a in attempts.items()}
        summary.update(retries=retries, wall_s=round(time.time() - t0, 1))
        self.dump(summary)
        self.say(f"done: {summary['verdict']} ({summary['wall_s']} s)")
        from std_msgs.msg import String
        for _ in range(3):
            self.status.publish(String(data="[loop] LOOP_END " + json.dumps(dict(
                verdict=summary["verdict"], attempts=attempts, retries=retries))))
            time.sleep(0.5)
        return summary

    def dump(self, summary):
        with open(os.path.join(self.out, "loop_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    ap = argparse.ArgumentParser(prog="table_clean_loop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default=os.environ.get("LOOP_ORDER") or "cup,bowl,plate")
    ap.add_argument("--max-iters", type=int, default=10)
    a = ap.parse_args()
    s = TableClean(a.out, a.order.split(",")).run(a.max_iters)
    print(json.dumps(dict(verdict=s["verdict"], attempts=s["attempts"], wall_s=s["wall_s"])), flush=True)
    return 0 if s["verdict"] == "clean" else 1


if __name__ == "__main__":
    os._exit(main())
