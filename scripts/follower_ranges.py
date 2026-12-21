"""Summarize manually verified intervals into an offline SO-101 calibration candidate."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .measure_follower import JOINTS, ORIGINAL_SNAPSHOT
else:
    from measure_follower import JOINTS, ORIGINAL_SNAPSHOT


def endpoint(times, data, upper):
    """Use a held endpoint, excluding isolated outliers and reversal spikes."""
    extreme = int(data.max() if upper else data.min())
    near = np.flatnonzero(abs(data - extreme) < 10)
    segments = np.split(near, np.flatnonzero(np.diff(near) != 1) + 1)
    hold = max(segments, key=len)
    if len(hold) < 5 or times[hold[-1]] - times[hold[0]] < 0.24:
        raise ValueError(f"No sustained stop near {extreme} ticks")
    return round(float(np.median(data[hold])))


def candidate(reference, samples, intervals):
    if set(intervals) != set(JOINTS):
        raise ValueError("Identify one verified time interval per joint")
    if samples.ndim != 2 or samples.shape[1] != 8 or not np.isfinite(samples).all():
        raise ValueError("Invalid sample matrix")
    times, positions = samples[:, 0], samples[:, 2:]
    if np.any(np.diff(times) <= 0) or np.any((positions < 0) | (positions > 4095)):
        raise ValueError("Invalid timestamps or encoder ticks")
    result = {}
    for i, name in enumerate(JOINTS):
        t0, t1 = intervals[name]
        mask = (times >= t0) & (times <= t1)
        t, data = times[mask], positions[mask, i]
        if len(t) < 10 or np.max(np.diff(t)) > 0.5 or np.max(abs(np.diff(data))) > 500:
            raise ValueError(f"Missing or discontinuous samples for {name}")
        if name == "wrist_roll":
            # The pinned LeRobot 0.6.1 follower deliberately excludes roll from the sweep.
            if np.ptp(data) < 50:
                raise ValueError("No visible wrist roll movement")
            lo, hi = 0, 4095
        else:
            lo = endpoint(t, data, False)
            hi = endpoint(t, data, True)
            if not (600 if name == "gripper" else 1400) <= hi - lo <= 3500:
                raise ValueError(f"Review travel on {name}")
        joint = reference[name]
        if joint["id"] != i + 1 or joint["model"] != 777:
            raise ValueError("Check servo order and models")
        result[name] = {
            "id": i + 1,
            "drive_mode": 0,
            "homing_offset": joint["homing_offset"],
            "range_min": lo,
            "range_max": hi,
        }
    return result


def normalized(calibration, ticks):
    """Approximate positions in console order using LeRobot degree / percent units."""
    state = []
    for name, tick in zip(JOINTS, ticks, strict=True):
        joint = calibration[name]
        lo, hi = joint["range_min"], joint["range_max"]
        if joint["drive_mode"] != 0:
            raise ValueError(f"Unexpected direction for {name}")
        if name == "gripper":
            state.append(100 * (np.clip(tick, lo, hi) - lo) / (hi - lo))
        else:
            state.append((tick - (lo + hi) / 2) * 360 / 4095)
    return np.array(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--intervals", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--snapshot", type=Path, default=ORIGINAL_SNAPSHOT)
    args = parser.parse_args()
    with args.samples.open() as stream:
        reader = csv.reader(stream)
        if next(reader) != ["elapsed_s", "read_ms", *JOINTS]:
            raise ValueError("Unexpected joint order")
        samples = np.asarray(list(reader), float)
    before = json.loads(args.snapshot.read_text())["registers"]
    intervals = json.loads(args.intervals.read_text())
    calibration = candidate(before, samples, intervals)
    with args.out.open("x") as stream:
        json.dump(calibration, stream, indent=2)
        stream.write("\n")
    print("Offline profile only. Hardware settings unchanged.")
    for name, row in calibration.items():
        print(name, row["range_min"], row["range_max"])
    print("Final sample in degrees and percent", normalized(calibration, samples[-1, 2:]).round(2))


if __name__ == "__main__":
    main()
