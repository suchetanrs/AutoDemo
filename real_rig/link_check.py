#!/usr/bin/env python3
"""READ-ONLY laptop <-> rig link check over DDS (runs in the ROS container on the LAN, rr.ros_docker()).
Subscriptions and graph queries only: no publishers, no service calls, no action goals.

  python3 link_check.py OUT.json [--domain 27] [--probe 27,77] [--seconds 10] [--no-cams]
1 discovery per domain in --probe: publishers of /right/joint_states and of the scene-camera topics; reports where the
  rig actually is (it never switches the domain itself).
2 on --domain: /right/joint_states rate, largest gap, staleness at the end; scene camera colour/depth message rates;
  the trajectory and gripper action servers (name + type, like `ros2 action info`).
Verdict "ready" = joint_states >= 20 Hz with no gap > 0.3 s, both actions present with the right types, colour + depth up
(--no-cams: cameras not subscribed nor required, for the ssh capture backend where images never cross the LAN as DDS).
"""
import argparse
import json
import sys
import threading
import time

import rclpy
from rclpy.action import get_action_names_and_types
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState

TOPICS = ["/right/joint_states", "/left/joint_states", "/cam_hal/cam_335lg/color/compressed",
          "/cam_hal/cam_335lg/depth/compressedDepth", "/cam_hal/cam_335lg/color/camera_info", "/cam_hal/cam_335lg/depth/camera_info"]


def discover(domain, wait):
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain)
    node = rclpy.create_node(f"suchetan_r1_probe_{domain}", context=ctx)
    time.sleep(wait)
    out = {t: dict(publishers=node.count_publishers(t), subscribers=node.count_subscribers(t)) for t in TOPICS}
    out["actions"] = {n: t for n, t in get_action_names_and_types(node) if n.startswith("/right/") or n.startswith("/left/")}
    out["nodes"] = sorted(f"{ns.rstrip('/')}/{n}" for n, ns in node.get_node_names_and_namespaces())
    node.destroy_node()
    rclpy.shutdown(context=ctx)
    return out


def measure(domain, seconds, traj_action, grip_action, cams=True):
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=domain)
    node = rclpy.create_node("suchetan_r1_linkcheck", context=ctx)
    lock = threading.Lock()
    st = {"js": [], "color": [], "depth": []}

    def rec(k):
        def cb(_m):
            with lock:
                st[k].append(time.monotonic())
        return cb
    node.create_subscription(JointState, "/right/joint_states", rec("js"), qos_profile_sensor_data)
    if cams:
        node.create_subscription(CompressedImage, "/cam_hal/cam_335lg/color/compressed", rec("color"), qos_profile_sensor_data)
        node.create_subscription(CompressedImage, "/cam_hal/cam_335lg/depth/compressedDepth", rec("depth"), qos_profile_sensor_data)
    else:
        del st["color"], st["depth"]
    ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        ex.spin_once(timeout_sec=0.05)
    t_end = time.monotonic()
    res = {}
    for k, ts in st.items():
        if len(ts) > 1:
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            res[k] = dict(n=len(ts), rate_hz=round((len(ts) - 1) / (ts[-1] - ts[0]), 1), max_gap_ms=round(max(gaps) * 1e3, 1),
                          gaps_over_100ms=sum(g > 0.1 for g in gaps), stale_at_end_ms=round((t_end - ts[-1]) * 1e3, 1))
        else:
            res[k] = dict(n=len(ts))
    acts = dict(get_action_names_and_types(node))
    res["traj_action"] = dict(name=traj_action, types=acts.get(traj_action, []),
                              servers=len(node.get_publishers_info_by_topic(traj_action + "/_action/status")))
    res["gripper_action"] = dict(name=grip_action, types=acts.get(grip_action, []),
                                 servers=len(node.get_publishers_info_by_topic(grip_action + "/_action/status")))
    res["right_actions"] = {n: t for n, t in acts.items() if n.startswith("/right/")}
    node.destroy_node()
    rclpy.shutdown(context=ctx)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--domain", type=int, default=27)
    ap.add_argument("--probe", default="27,77")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--no-cams", action="store_true", help="do not subscribe to / require the scene camera (ssh capture)")
    ap.add_argument("--traj-action", default="/right/arm_controller/follow_joint_trajectory")
    ap.add_argument("--gripper-action", default="/right/arm_controller/gripper_cmd")
    a = ap.parse_args()
    doms = sorted({a.domain} | {int(d) for d in a.probe.split(",") if d})
    rep = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), configured_domain=a.domain, discovery={})
    for d in doms:
        rep["discovery"][d] = discover(d, 6.0)
        js = rep["discovery"][d]["/right/joint_states"]["publishers"]
        print(f"domain {d}: /right/joint_states publishers {js}, camera colour publishers "
              f"{rep['discovery'][d]['/cam_hal/cam_335lg/color/compressed']['publishers']}, actions {sorted(rep['discovery'][d]['actions'])}",
              flush=True)
    rig_on = [d for d in doms if rep["discovery"][d]["/right/joint_states"]["publishers"] > 0]
    rep["rig_domains"] = rig_on
    if a.domain not in rig_on:
        rep["verdict"] = "not_ready"
        rep["why"] = (f"no /right/joint_states publisher on the configured domain {a.domain}"
                      + (f"; the rig IS on domain {rig_on}: rerun with --domain {rig_on[0]} (or R1_ROS_DOMAIN_ID)" if rig_on else
                         "; no rig on any probed domain (stack down, or DDS discovery blocked: check R1_IFACE / R1_PEER)"))
    else:
        m = measure(a.domain, a.seconds, a.traj_action, a.gripper_action, not a.no_cams)
        rep["measure"] = m
        why = []
        js = m["js"]
        if js.get("rate_hz", 0) < 20 or js.get("max_gap_ms", 1e9) > 300:
            why.append(f"joint_states {js}")
        for k, typ in (("traj_action", "control_msgs/action/FollowJointTrajectory"), ("gripper_action", "control_msgs/action/GripperCommand")):
            if typ not in m[k]["types"]:
                why.append(f"{m[k]['name']} ({typ}) not found; /right actions: {m['right_actions']}")
        for k in ("color", "depth") if not a.no_cams else ():
            if m[k].get("n", 0) < 2:
                why.append(f"scene camera {k} not streaming")
        rep["verdict"] = "ready" if not why else "not_ready"
        rep["why"] = "; ".join(why)
    print(json.dumps({k: rep[k] for k in ("configured_domain", "rig_domains", "verdict", "why")}), flush=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    return 0 if rep["verdict"] == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
