#!/usr/bin/env python3
"""Print a joint's position/velocity over time: probe_joints.py <joint> [seconds]"""
import sys, time
from gz.transport import Node
from gz.msgs.model_pb2 import Model
name, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
n, got = Node(), []
n.subscribe(Model, "/world/can_on_plate/model/panda/joint_state", got.append)
time.sleep(secs)
for m in got[::max(1, len(got) // 12)]:
    j = {x.name: x for x in m.joint}[name]
    print(f"{m.header.stamp.sec + m.header.stamp.nsec * 1e-9:8.3f}  "
          f"q={j.axis1.position:+.4f}  dq={j.axis1.velocity:+.3f}")
