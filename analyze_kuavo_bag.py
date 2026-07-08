#!/usr/bin/env python3
import math
import sys

import numpy as np
import rosbag


TOPICS = {
    "delta": "/vive_arm_bridge/test/replay_delta_base",
    "ee": "/vive_arm_bridge/test/replay_right_ee_pose",
    "ik": "/ik/two_arm_hand_pose_cmd",
    "traj": "/kuavo_arm_traj",
    "sensors": "/sensors_data_raw",
    "target": "/humanoid_wheel/target_qpos",
}


def arr(values):
    return np.asarray(list(values), dtype=np.float64)


def pose_xyz(msg):
    return np.asarray([
        msg.pose.position.x,
        msg.pose.position.y,
        msg.pose.position.z,
    ], dtype=np.float64)


def arm_pose_xyz(pose):
    return np.asarray(pose.pos_xyz, dtype=np.float64)


def q_stats(label, values, units="rad", max_rows=8):
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        print("%s: no data" % label)
        return
    first = data[0]
    last = data[-1]
    span = np.max(data, axis=0) - np.min(data, axis=0)
    step = np.diff(data, axis=0)
    max_step = np.max(np.abs(step), axis=0) if step.size else np.zeros(data.shape[1])
    scale = 180.0 / math.pi if units == "rad" else 1.0
    unit_label = "deg" if units == "rad" else units
    print("%s count=%d width=%d" % (label, data.shape[0], data.shape[1]))
    print("  first [%s]: %s" % (unit_label, fmt(first * scale, max_rows)))
    print("  last  [%s]: %s" % (unit_label, fmt(last * scale, max_rows)))
    print("  span  [%s]: max=%.4f  per-joint=%s" %
          (unit_label, float(np.max(np.abs(span * scale))), fmt(span * scale, max_rows)))
    print("  step  [%s/msg]: max=%.4f  per-joint=%s" %
          (unit_label, float(np.max(np.abs(max_step * scale))), fmt(max_step * scale, max_rows)))


def pos_stats(label, values):
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        print("%s: no data" % label)
        return
    first = data[0]
    last = data[-1]
    delta = data - first
    norms = np.linalg.norm(delta, axis=1)
    step = np.diff(data, axis=0)
    step_norms = np.linalg.norm(step, axis=1) if step.size else np.zeros(1)
    print("%s count=%d" % (label, data.shape[0]))
    print("  first [m]: %s" % fmt(first))
    print("  last  [m]: %s" % fmt(last))
    print("  max |pos-first| [m]: %.6f" % float(np.max(norms)))
    print("  max |step|      [m]: %.6f" % float(np.max(step_norms)))
    print("  min [m]: %s" % fmt(np.min(data, axis=0)))
    print("  max [m]: %s" % fmt(np.max(data, axis=0)))


def fmt(v, max_rows=8):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size > max_rows:
        shown = np.concatenate([v[:max_rows], np.asarray([np.nan])])
        s = np.array2string(shown, precision=5, suppress_small=False)
        return s.replace(" nan", " ...")
    return np.array2string(v, precision=5, suppress_small=False)


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_kuavo_bag.py BAG")
        return 2
    bag_path = sys.argv[1]

    delta_pos = []
    ee_pos = []
    ik_left_pos = []
    ik_right_pos = []
    ik_q0 = []
    ik_flags = []
    traj = []
    sensors_q = []
    target_qpos = []
    ik_times = []
    sensors_times = []
    traj_times = []
    counts = {}
    first_stamp = {}
    last_stamp = {}

    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, t in bag.read_messages(topics=list(TOPICS.values())):
            counts[topic] = counts.get(topic, 0) + 1
            first_stamp.setdefault(topic, t.to_sec())
            last_stamp[topic] = t.to_sec()
            if topic == TOPICS["delta"]:
                delta_pos.append(pose_xyz(msg))
            elif topic == TOPICS["ee"]:
                ee_pos.append(pose_xyz(msg))
            elif topic == TOPICS["ik"]:
                ik_times.append(t.to_sec())
                hp = msg.hand_poses
                ik_left_pos.append(arm_pose_xyz(hp.left_pose))
                ik_right_pos.append(arm_pose_xyz(hp.right_pose))
                q = np.concatenate([
                    arr(hp.left_pose.joint_angles),
                    arr(hp.right_pose.joint_angles),
                ])
                ik_q0.append(q)
                ik_flags.append(bool(msg.joint_angles_as_q0))
            elif topic == TOPICS["traj"]:
                if hasattr(msg, "position"):
                    traj_times.append(t.to_sec())
                    traj.append(arr(msg.position))
            elif topic == TOPICS["sensors"]:
                q = arr(msg.joint_data.joint_q)
                if q.size >= 18:
                    sensors_times.append(t.to_sec())
                    sensors_q.append(q[4:18])
            elif topic == TOPICS["target"]:
                if hasattr(msg, "data"):
                    data = arr(msg.data)
                    if data.size:
                        target_qpos.append(data)

    print("=== Topic counts ===")
    for name, topic in TOPICS.items():
        if topic in counts:
            dt = last_stamp[topic] - first_stamp[topic]
            hz = (counts[topic] - 1) / dt if dt > 0 and counts[topic] > 1 else 0.0
            print("%-46s %6d  %.3f Hz" % (topic, counts[topic], hz))
        else:
            print("%-46s missing" % topic)

    print("\n=== Pose/delta checks ===")
    pos_stats("delta base", delta_pos)
    pos_stats("right EE pose", ee_pos)
    pos_stats("IK left pose", ik_left_pos)
    pos_stats("IK right pose", ik_right_pos)

    if ik_flags:
        print("\n=== IK command flags ===")
        print("joint_angles_as_q0 true: %d/%d" %
              (sum(1 for x in ik_flags if x), len(ik_flags)))

    print("\n=== Joint checks ===")
    q_stats("IK q0 from command", ik_q0, units="rad")
    q_stats("sensors_data_raw arm q[4:18]", sensors_q, units="rad")
    if traj:
        q_stats("/kuavo_arm_traj.position", traj, units="deg")
    if target_qpos:
        q_stats("/humanoid_wheel/target_qpos", target_qpos, units="rad")

    if delta_pos and ee_pos:
        delta_data = np.asarray(delta_pos)
        ee_data = np.asarray(ee_pos)
        min_len = min(len(delta_data), len(ee_data))
        inferred_anchor = ee_data[:min_len] - delta_data[:min_len]
        anchor_span = np.max(inferred_anchor, axis=0) - np.min(inferred_anchor, axis=0)
        print("\n=== Anchor consistency ===")
        print("right EE - delta first [m]: %s" % fmt(inferred_anchor[0]))
        print("right EE - delta span  [m]: %s  max=%.8f" %
              (fmt(anchor_span), float(np.max(np.abs(anchor_span)))))

    print("\n=== Timeline notes ===")
    print_transition("IK q0", ik_times, ik_q0, units="rad")
    print_transition("sensors arm q", sensors_times, sensors_q, units="rad")
    print_transition("/kuavo_arm_traj.position", traj_times, traj, units="deg")

    return 0


def print_transition(label, times, values, units):
    data = np.asarray(values, dtype=np.float64)
    if data.shape[0] < 2:
        return
    times = np.asarray(times, dtype=np.float64)
    step = np.linalg.norm(np.diff(data, axis=0), axis=1)
    idx = int(np.argmax(step))
    scale = 180.0 / math.pi if units == "rad" else 1.0
    print("%s largest vector step at t=%.3f s -> %.3f s, |step|=%.4f %s-vector" %
          (label, times[idx] - times[0], times[idx + 1] - times[0],
           float(step[idx] * scale), "deg" if units == "rad" else units))
    print("  before [%s]: %s" %
          ("deg" if units == "rad" else units, fmt(data[idx] * scale)))
    print("  after  [%s]: %s" %
          ("deg" if units == "rad" else units, fmt(data[idx + 1] * scale)))

    norms = np.linalg.norm(data, axis=1)
    low = np.where(norms < 0.1)[0]
    if low.size:
        first_low = int(low[0])
        print("  first near-zero vector at t=%.3f s, index=%d/%d" %
              (times[first_low] - times[0], first_low, data.shape[0]))


if __name__ == "__main__":
    sys.exit(main())
