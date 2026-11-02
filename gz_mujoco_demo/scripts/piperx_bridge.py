#!/usr/bin/env python3
"""UDP <-> gz-transport bridge for the PiperX rig (runs in the gz-kura-mujoco image).

The MoveIt container (ROS 2 Jazzy) has no gz-transport bindings for Kura, and the gz
image has no ROS, so the two talk JSON over UDP on localhost (both use host
networking). This process is the only gz-side piece of task 3.

  gz -> UDP  every /piperx/state message (50 Hz sim time, includes "traj": {"id", "done"})
             is forwarded verbatim to 127.0.0.1:STATE_PORT.
  UDP -> gz  JSON datagrams on 127.0.0.1:CMD_PORT:
    {"cmd": "joint", "arm": "left", "q": [6]}          -> /piperx/left/joint_cmd
    {"cmd": "grip",  "arm": "left", "w": 0.05}         -> /piperx/left/gripper_cmd
    {"cmd": "traj",  "id": 7, "arms": {"left": {"t": [..], "q": [[6], ..]}, ...}}
        time-parameterised trajectory (t relative to its start) -> /piperx/joint_traj,
        played in-loop by the controller against sim time (piperx_rig_system.py).
    {"cmd": "unpause"}                                 -> /world/<world>/control
    {"cmd": "record", "start": true, "path": "/demo/output/x.mp4"}
                                         -> /cam_335lg/record_video (scene camera MP4)

  piperx_bridge.py [--world piperx_rig] [--state-port 47101] [--cmd-port 47100]
"""
import argparse
import json
import socket
import threading

from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.double_pb2 import Double
from gz.msgs.double_v_pb2 import Double_V
from gz.msgs.stringmsg_pb2 import StringMsg
from gz.msgs.video_record_pb2 import VideoRecord
from gz.msgs.world_control_pb2 import WorldControl
from gz.transport import Node


class Bridge:
    def __init__(self, world, state_port, cmd_port):
        self.world = world
        self.node = Node()
        self.pub_q = {a: self.node.advertise(f"/piperx/{a}/joint_cmd", Double_V) for a in ("left", "right")}
        self.pub_g = {a: self.node.advertise(f"/piperx/{a}/gripper_cmd", Double) for a in ("left", "right")}
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_addr = ("127.0.0.1", state_port)
        self.inp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.inp.bind(("127.0.0.1", cmd_port))
        self.pub_traj = self.node.advertise("/piperx/joint_traj", StringMsg)
        self.node.subscribe(StringMsg, "/piperx/state", self.on_state)
        threading.Thread(target=self.cmd_loop, daemon=True).start()
        print(f"[piperx_bridge] state -> udp:{state_port}, cmds <- udp:{cmd_port}", flush=True)

    def joint(self, arm, q):
        m = Double_V()
        m.data.extend([float(v) for v in q])
        self.pub_q[arm].publish(m)

    def on_state(self, msg):
        try:
            self.out.sendto(msg.data.encode(), self.state_addr)
        except OSError:
            pass

    def cmd_loop(self):
        while True:
            data, _ = self.inp.recvfrom(1 << 16)
            try:
                c = json.loads(data)
                kind = c.get("cmd")
                if kind == "joint":
                    self.joint(c["arm"], c["q"])
                elif kind == "grip":
                    m = Double()
                    m.data = float(c["w"])
                    self.pub_g[c["arm"]].publish(m)
                elif kind == "traj":
                    m = StringMsg()
                    m.data = json.dumps({"id": int(c["id"]), "arms": c["arms"]})
                    self.pub_traj.publish(m)
                elif kind == "unpause":
                    req = WorldControl()
                    req.pause = False
                    ok, _ = self.node.request(f"/world/{self.world}/control", req, WorldControl, Boolean, 2000)
                    print(f"[piperx_bridge] unpause: {ok}", flush=True)
                elif kind == "record":
                    req = VideoRecord()
                    req.start, req.stop = bool(c["start"]), not c["start"]
                    req.format, req.save_filename = "mp4", c.get("path", "")
                    ok, _ = self.node.request("/cam_335lg/record_video", req, VideoRecord, Boolean, 5000)
                    print(f"[piperx_bridge] record start={req.start}: {ok}", flush=True)
                else:
                    print(f"[piperx_bridge] unknown command {kind!r}", flush=True)
            except Exception as e:  # keep the bridge alive on a bad datagram
                print(f"[piperx_bridge] bad command: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="piperx_rig")
    ap.add_argument("--state-port", type=int, default=47101)
    ap.add_argument("--cmd-port", type=int, default=47100)
    a = ap.parse_args()
    Bridge(a.world, a.state_port, a.cmd_port)
    threading.Event().wait()


if __name__ == "__main__":
    main()
