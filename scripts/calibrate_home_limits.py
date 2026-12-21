"""Install measured travel limits for the one home SO-101. Default mode is read-only.

No torque, motor goals, mode, homing offsets, controller gains or wrist roll changes.
Only use the two complete guided recordings with their original servo offsets.
"""

import argparse
import csv
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

if __package__:
    from .inspect_follower import JOINTS
else:
    from inspect_follower import JOINTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/mt01-wrist"
DATA = OUT / "manual-check"
PORT = "/dev/cu.usbmodem5B901009721"
ID = "home_right"
LIMITS = {"Min_Position_Limit": "range_min", "Max_Position_Limit": "range_max"}
# Fingerprint of this individual arm as first read, in motor-ID order.
OFFSETS = [1991, -1124, -998, -1511, -1287, 1204]


def read_json(path):
    return json.loads(path.read_text())


def store(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def profile():
    baseline = read_json(DATA / "pre-calibration-backup.json")["registers"]
    initial = read_json(OUT / "follower-before-calibration.json")["registers"]
    series = []
    for path, timed in [("manual-01.csv", False), ("side-timed-01.csv", True)]:
        with (DATA / path).open() as stream:
            reader = csv.reader(stream)
            if next(reader) != ["elapsed_s", "read_ms", *JOINTS] + (["unix_s"] if timed else []):
                raise ValueError("Unexpected columns")
            log = np.asarray(list(reader), float)
        dt = np.diff(log[:, 0])
        values = log[:, 2:8]
        if (
            not np.isfinite(log).all()
            or np.min(dt) <= 0
            or np.max(dt) > 0.5
            or np.max(abs(np.diff(values, axis=0))) > 500
            or np.any(values != np.floor(values))
            or values.min() < 0
            or values.max() > 4095
        ):
            raise ValueError("Discontinuous measurement log")
        series.append(values.astype(int))
    data = np.vstack(series)
    # Full recorded extrema, like LeRobot record_ranges_of_motion. Preserve the existing
    # homing offsets, so all recorded positions remain in the same encoder coordinates.
    result = {}
    check = read_json(OUT / "follower-candidate.json")
    for idx, name in enumerate(JOINTS):
        for row in (initial[name], baseline[name]):
            if (
                row["id"],
                row["model"],
                row["operating_mode"],
                row["torque_enable"],
                row["homing_offset"],
                row["range_min"],
                row["range_max"],
            ) != (idx + 1, 777, 0, 0, OFFSETS[idx], 0, 4095):
                raise ValueError(f"Different arm or changed settings at {name}")
        values = data[:, idx]
        if name == "wrist_roll":
            lo, hi = 0, 4095
        else:
            lo, hi = int(values.min()), int(values.max())
            for key, end in [("range_min", lo), ("range_max", hi)]:
                if abs(end - check[name][key]) > 12 or np.count_nonzero(abs(values - end) <= 5) < 6:
                    raise ValueError(f"Review unsupported endpoint for {name}")
            if not (600 if name == "gripper" else 1400) <= hi - lo <= 3500:
                raise ValueError(f"Check span for {name}")
        result[name] = {
            "id": idx + 1,
            "drive_mode": 0,
            "homing_offset": OFFSETS[idx],
            "range_min": lo,
            "range_max": hi,
        }
    return result


def read(bus, key, name):
    return int(bus.read(key, name, normalize=False))


def stationary(bus, target):
    pos = {}
    for name in JOINTS:
        if read(bus, "Torque_Enable", name) or read(bus, "Operating_Mode", name):
            raise ValueError(f"Expected torque off and position mode on {name}")
        if (
            read(bus, "Model_Number", name) != 777
            or read(bus, "Homing_Offset", name) != target[name]["homing_offset"]
        ):
            raise ValueError(f"Unexpected servo or offset on {name}")
        q = read(bus, "Present_Position", name)
        if not target[name]["range_min"] <= q <= target[name]["range_max"]:
            raise ValueError(f"Current {name} reading {q} outside measured range")
        pos[name] = q
    return pos


def check_still(bus, target):
    samples = [stationary(bus, target) for _ in range(4)]
    if any(np.ptp([r[k] for r in samples]) > 4 for k in JOINTS):
        raise ValueError("Arm moved between reads")
    return samples[-1]


def install(bus, target, locks):
    for name in JOINTS:
        if name == "wrist_roll":
            continue
        if read(bus, "Torque_Enable", name) or read(bus, "Lock", name) != locks[name]:
            raise ValueError(f"Servo state changed on {name}")
        if locks[name]:
            bus.write("Lock", name, 0, normalize=False)
        try:
            for reg, key in LIMITS.items():
                if read(bus, "Torque_Enable", name):
                    raise ValueError(f"Unexpected torque on {name}")
                value = target[name][key]
                bus.write(reg, name, value, normalize=False)
                if read(bus, reg, name) != value:
                    raise ValueError(f"Readback failed for {reg} on {name}")
        finally:
            if locks[name]:
                bus.write("Lock", name, locks[name], normalize=False)
        if read(bus, "Lock", name) != locks[name]:
            raise ValueError(f"Lock readback failed on {name}")
        print("Verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-measured-limits", action="store_true")
    args = parser.parse_args()
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    if version("lerobot") != "0.6.1":
        raise RuntimeError("Review LeRobot version")
    target = profile()
    dry_dir = DATA / "profile-check"
    robot = SOFollower(
        SOFollowerRobotConfig(
            port=PORT, id=ID, calibration_dir=None if args.apply_measured_limits else dry_dir
        )
    )
    if robot.calibration_fpath.exists() or robot.calibration:
        raise FileExistsError(robot.calibration_fpath)
    bus = robot.bus
    bus.connect()
    try:
        current = {k: asdict(v) for k, v in bus.read_calibration().items()}
        expected = {name: dict(row, range_min=0, range_max=4095) for name, row in target.items()}
        if current != expected:
            raise ValueError("Stored profile does not match the pre-calibration backup")
        positions = check_still(bus, target)
        locks = {name: read(bus, "Lock", name) for name in JOINTS}
        if set(locks.values()) - {0, 1}:
            raise ValueError("Invalid lock value")
        print("Before", positions, "locks", locks, "torque off")
        if not args.apply_measured_limits:
            store(DATA / "original-lerobot-profile.json", current)
            store(DATA / "reviewed-limits.json", target)
            store(DATA / "preflight.json", {"positions": positions, "locks": locks})
            print("Read-only preflight complete")
            return
        if (
            read_json(DATA / "original-lerobot-profile.json") != current
            or read_json(DATA / "reviewed-limits.json") != target
        ):
            raise ValueError("Staged values differ")
        preflight = read_json(DATA / "preflight.json")
        if preflight["locks"] != locks or any(
            abs(v - preflight["positions"][k]) > 5 for k, v in positions.items()
        ):
            raise ValueError("Arm state differs from preflight")
        install(bus, target, locks)
        actual = bus.read_calibration()
        if {k: asdict(v) for k, v in actual.items()} != target:
            raise ValueError("Stored values differ from plan")
        after = check_still(bus, target)
        robot.calibration = actual
        bus.calibration = actual
        if not robot.is_calibrated:
            raise ValueError("LeRobot verification failed")
        store(robot.calibration_fpath, target)
        robot._load_calibration()
        if robot.calibration != actual:
            raise ValueError("Profile failed to reload")
        store(DATA / "installed-home-right.json", target)
        print("Profile", robot.calibration_fpath, "after", after, "torque off")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
