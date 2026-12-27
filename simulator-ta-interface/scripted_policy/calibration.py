"""Resolve missing normalized scales without connecting to the follower."""

import json
import logging
from pathlib import Path

import numpy as np

# From the TA console's console_simulation.SIMULATED_SPANS.
REFERENCE = {
    "left_arm": (2559, 2369, 2214, 2273, 4095),
    "right_arm": (2558, 2318, 2227, 2380, 4095),
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def active_ids():
    # The adapter omits IDs. Only consult the current console's own log,
    # since a GUI edit can override the initial command-line IDs.
    for handler in logging.getLogger("robot_console.run").handlers:
        name = getattr(getattr(handler, "stream", None), "name", None)
        if not isinstance(name, str) or not Path(name).match("console-*.jsonl"):
            continue
        with open(name, encoding="utf-8") as log:
            latest = None
            for line in log:
                if '"operation_' in line:
                    latest = json.loads(line)
        if latest and latest["event"] == "operation_started" and not latest["simulated"]:
            return {side: arm["calibration_id"] for side, arm in latest["arms"].items()}
    return {}


def saved_spans(ident):
    from lerobot.robots.so_follower.so_follower import SOFollower
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    path = HF_LEROBOT_CALIBRATION / ROBOTS / SOFollower.name / f"{ident}.json"
    joints = json.loads(path.read_text(encoding="utf-8"))
    spans = np.array([joints[j]["range_max"] - joints[j]["range_min"] for j in JOINTS])
    if not np.all((spans > 0) & (spans <= 4095)):
        raise ValueError("Invalid encoder spans")
    return spans


def fallback_scales(side):
    try:
        ident = active_ids().get(side)
        if not ident or Path(ident).name != ident:
            raise ValueError("No active follower ID")
        spans = saved_spans(ident)
        source = f"LeRobot calibration {ident}"
    except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        spans = REFERENCE[side]
        source = f"TA reference spans ({error})"
    print(f"[scripted policy] {side}: {source}", flush=True)
    return np.r_[np.asarray(spans) * (360.0 / 4095.0 / 200.0), 1.0]
