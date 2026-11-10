"""Sim backends of execution/interfaces.py over the UDP bridge (simulation/bridge/piperx_bridge.py, gz image, host net).
Run in the MoveIt image (numpy + stdlib). One BridgeClient per process: it binds the state port, so the camera and
the robot share it, created on first use.

    camera, robot = make(unpause=True)
"""
import json
import os
import socket
import threading
import time

import numpy as np

from execution.interfaces import CameraSource, RobotExecutor

STATE_PORT, CMD_PORT = 47101, 47100
MAX_DATAGRAM = 60000
ARMS = ("left", "right")


class BridgeClient:
    """UDP client of simulation/bridge/piperx_bridge.py: latest sim state + commands."""

    def __init__(self, state_port=STATE_PORT, cmd_port=CMD_PORT):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.bind(("127.0.0.1", state_port))
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_addr = ("127.0.0.1", cmd_port)
        self.cv = threading.Condition()
        self.state, self.n = None, 0
        self.listeners = []
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            # a backlog (this thread starved while MoveIt planned with the GIL held) is drained first and only its
            # newest state is published: waiters never see seconds-old states as new ones
            batch = [self.rx.recvfrom(1 << 17)[0]]
            while True:
                try:
                    batch.append(self.rx.recvfrom(1 << 17, socket.MSG_DONTWAIT)[0])
                except BlockingIOError:
                    break
            sts = [json.loads(d) for d in batch]
            for st in sts:
                for cb in list(self.listeners):
                    try:
                        cb(st)
                    except Exception as e:  # a bad listener must not stop the state stream
                        print(f"[bridge client] listener error: {e}", flush=True)
            with self.cv:
                self.state, self.n = sts[-1], self.n + 1
                self.cv.notify_all()

    def send(self, msg):
        data = json.dumps(msg, separators=(",", ":")).encode()
        if len(data) > MAX_DATAGRAM:
            raise ValueError(f"bridge command too large ({len(data)} B)")
        self.tx.sendto(data, self.cmd_addr)

    def wait(self, pred=lambda st: True, timeout=10.0):
        """Block until a NEW state satisfies pred; returns it (TimeoutError otherwise)."""
        end = time.time() + timeout
        with self.cv:
            seen = self.n
            while True:
                if self.n > seen:
                    seen = self.n
                    if pred(self.state):
                        return self.state
                left = end - time.time()
                if left <= 0:
                    raise TimeoutError("no sim state from the bridge" if self.state is None else "timeout")
                self.cv.wait(left)

    def wait_sim(self, dt, timeout=None):
        t0 = self.wait()["t"]
        return self.wait(lambda st: st["t"] >= t0 + dt, timeout or max(10.0, 20 * dt))


class _Link:
    def __init__(self):
        self.client = None

    def __call__(self):
        if self.client is None:
            self.client = BridgeClient()
        return self.client


class SimCamera(CameraSource):
    """Every rig camera through the bridge's {"cmd": "capture"} (simulation/bridge/capture_frames.py, never gt/)."""

    def __init__(self, link, timeout=180):
        self.link, self.timeout = link, timeout

    def capture(self, out_dir):
        done = os.path.join(out_dir, "capture_done.json")
        if os.path.exists(done):
            os.remove(done)
        t0 = time.time()
        self.link().send({"cmd": "capture", "out": out_dir})
        while not os.path.exists(done):
            if time.time() - t0 > self.timeout:
                raise TimeoutError("capture did not finish")
            time.sleep(0.1)
        time.sleep(0.05)
        r = json.load(open(done))
        if not r["ok"]:
            raise RuntimeError(f"capture failed: {r['message']}")
        return out_dir


class SimRobot(RobotExecutor):
    """The sim arms: trajectories as ONE /piperx/joint_traj message played in-loop against sim time (streaming joint
    targets from another process arrives late), gripper widths, state at the bridge's rate.
    unpause: the world starts paused; True = unpause it here (interactive / tests), False = another process does
    (sim_test.py starts the MP4 first) and the first state() waits up to state_timeout for it."""

    def __init__(self, link, unpause=True, state_timeout=600.0):
        self.link, self.unpause, self.state_timeout = link, unpause, state_timeout
        self._started = False
        self._tid = int(time.time()) % 100000 * 10

    @property
    def bridge(self):
        b = self.link()
        if not self._started:
            if self.unpause:
                # the unpause is one UDP datagram: sent before the bridge is up (sim still loading) it is lost and the
                # world stays at t=0 -> re-send it until sim time advances
                end = time.time() + self.state_timeout
                while True:
                    b.send({"cmd": "unpause"})
                    try:
                        t0 = b.wait(timeout=2.0)["t"]
                        b.wait(lambda st: st["t"] > t0, timeout=2.0)
                        break
                    except TimeoutError:
                        if time.time() > end:
                            raise
            else:
                b.wait(timeout=self.state_timeout)
            self._started = True
        return b

    def state(self, timeout=10.0):
        return self.bridge.wait(timeout=timeout)

    def wait(self, pred=lambda st: True, timeout=10.0):
        return self.bridge.wait(pred, timeout)

    def sleep(self, dt):
        self.bridge.wait_sim(dt)

    def add_listener(self, cb):
        self.bridge.listeners.append(cb)

    def remove_listener(self, cb):
        self.bridge.listeners.remove(cb)

    def status(self, text):
        print(text, flush=True)
        try:
            self.bridge.send({"cmd": "status", "text": text[:8000]})
        except Exception:  # noqa: BLE001 - status lines are best effort
            pass

    def gripper(self, arm, width, speed=None, effort=None):
        self.bridge.send({"cmd": "grip", "arm": arm, "w": float(width), **({"v": float(speed)} if speed else {}),
                          **({"f": float(effort)} if effort else {})})

    def send_joints_raw(self, arm, q):
        """Sim only (T3 physics-contact test): joint target straight to the controller, no planning / checks."""
        self.bridge.send({"cmd": "joint", "arm": arm, "q": list(map(float, q))})

    def execute(self, names, t, q, qd=None, settle_tol=0.005, settle_timeout=3.0, record=False):
        ts, qs = np.asarray(t, float), np.asarray(q, float)
        arms = {}
        for a in ARMS:
            idx = [names.index(f"{a}_joint{i}") for i in range(1, 7) if f"{a}_joint{i}" in names]
            if len(idx) == 6:
                arms[a] = qs[:, idx]
        # keep the datagram small: at most ~200 samples per arm (linear interpolation in the bridge)
        n = max(2, min(200, len(ts)))
        tt = np.linspace(0, ts[-1], n) if len(ts) > n else ts
        out = {a: {"t": np.round(tt, 4).tolist(),
                   "q": np.round(np.stack([np.interp(tt, ts, aq[:, k]) for k in range(6)], 1), 5).tolist()}
               for a, aq in arms.items()}
        self._tid += 1
        tid = self._tid
        b = self.bridge
        hist = []
        if record:
            cb = lambda st: hist.append({"t": st["t"], **{a: st["arms"][a]["q"] for a in ARMS},  # noqa: E731
                                         **{"sp_" + a: st["arms"][a]["sp"] for a in ARMS}})
            b.listeners.append(cb)
        t_wall = time.time()
        dur = float(ts[-1]) if len(ts) else 0.0
        try:
            b.send({"cmd": "traj", "id": tid, "arms": out})
            b.wait(lambda st: st.get("traj", {}).get("id") == tid, timeout=10)
            st = b.wait(lambda st: st["traj"]["id"] == tid and st["traj"]["done"], timeout=60 + 20 * dur)
            q_end = {a: np.array(v["q"][-1]) for a, v in out.items()}
            err = lambda s: max(float(np.max(np.abs(np.array(s["arms"][a]["q"]) - q_end[a]))) for a in q_end)  # noqa: E731
            t_done = st["t"]   # settle: until within settle_tol or settle_timeout sim seconds
            st = b.wait(lambda s: err(s) < settle_tol or s["t"] > t_done + settle_timeout, timeout=60 + 20 * settle_timeout)
        finally:
            if record:
                b.listeners.remove(cb)
        return {"final_q": {a: st["arms"][a]["q"] for a in q_end}, "final_joint_err": err(st),
                "exec_wall_s": round(time.time() - t_wall, 2), "traj_duration_s": round(dur, 3),
                "history": hist, "q_end": {a: v.tolist() for a, v in q_end.items()},
                # servo setpoint vs joint during the move: > 0 because the arms are torque-driven
                "max_sp_lag": max((float(np.max(np.abs(np.array(h["sp_" + a]) - np.array(h[a]))))
                                   for h in hist for a in q_end), default=0.0)}


def make(unpause=True, state_timeout=600.0):
    link = _Link()
    return SimCamera(link), SimRobot(link, unpause, state_timeout)
