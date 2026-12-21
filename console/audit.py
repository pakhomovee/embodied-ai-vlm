"""Offline cross-check of home readback and TA demonstration state units."""

import json
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TA = ROOT / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def check_home():
    home = json.loads((ROOT / "wiki/hardware/home-right.json").read_text())["follower"]
    joints = home["joints"]
    if tuple(j["joint"] for j in joints) != JOINTS:
        raise ValueError("Unexpected home joint order")
    low, high = np.array([j["stored_limits_ticks"] for j in joints]).T
    records = ROOT / "output/mt01-wrist/manual-check"
    if records.is_dir():
        registers = json.loads((records / "post-calibration-readback.json").read_text())["registers"]
        installed = json.loads((records / "installed-home-right.json").read_text())
        for joint in joints:
            name = joint["joint"]
            for profile in (installed, registers):
                entry = profile[name]
                np.testing.assert_array_equal(
                    [entry["id"], entry["homing_offset"], entry["range_min"], entry["range_max"]],
                    [joint["id"], joint["homing_offset_ticks"], *joint["stored_limits_ticks"]],
                )
        logs = []
        for filename in ("manual-01.csv", "side-timed-01.csv"):
            rows = np.genfromtxt(records / filename, delimiter=",", names=True)
            logs.append(np.column_stack([rows[name] for name in JOINTS]))
        samples = np.vstack(logs)
        measured = [j["endpoints_measured"] for j in joints]
        np.testing.assert_array_equal(samples[:, measured].min(0), low[measured])
        np.testing.assert_array_equal(samples[:, measured].max(0), high[measured])
        roll = samples[:, JOINTS.index("wrist_roll")]
        print(len(samples), "home samples. Partial roll range", roll.min(), roll.max())
    else:
        print("Home recordings unavailable. Checking saved example only.")
    example = home["readback_example"]
    ticks = np.array(example["present_position_ticks"])
    state = (ticks - (low + high) / 2) * 360 / 4095
    state[-1] = 100 * (ticks[-1] - low[-1]) / (high[-1] - low[-1])
    np.testing.assert_allclose(state, example["state_deg_pct"], atol=1e-10, rtol=0)
    print("Home readback verified. Spans", high - low)


def check_demo(task):
    path = ROOT / "dataset/lerobot-v3/real" / task / "data/*/*.parquet"
    data = duckdb.read_parquet(str(path)).select(
        '"observation.state", frame_index, episode_index'
    ).fetchnumpy()
    states = np.stack(data["observation.state"])
    first = data["frame_index"] == 0
    sides = ("left", "right") if task == "sort" else ("right",)
    print(task, len(states), "rows,", len(np.unique(data["episode_index"])), "episodes")
    for side, arm in zip(sides, np.split(states, len(sides), axis=1), strict=True):
        profile = json.loads((TA / f"eai-robot-bi-follower_{side}.json").read_text())
        spans = np.array([profile[j]["range_max"] - profile[j]["range_min"] for j in JOINTS])
        # Recover tick displacement from range_min, then re-encode as float32.
        origin = np.array([-100] * 5 + [0])
        width = 100 - origin
        ticks = np.rint((arm - origin) / width * spans)
        np.testing.assert_array_equal((ticks / spans * width + origin).astype("float32"), arm)
        degrees = (ticks[:, :5] - spans[:5] / 2) * 360 / 4095
        decoded = np.column_stack((degrees, arm[:, 5]))
        print(side, "spans", spans, "first-frame means")
        print("  archive ", arm[first].mean(0, dtype=float).round(3))
        print("  deg/pct ", decoded[first].mean(0).round(3))


if __name__ == "__main__":
    check_home()
    for task in ("lift", "stack", "sort"):
        check_demo(task)
