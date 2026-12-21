"""Jonas manual profile. Angles are absolute biases and base shifts use his tape reference."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

GEOMETRY = Path(__file__).with_name("geometry.json")


def reference_root(side):
    geometry = json.loads(GEOMETRY.read_text())
    return np.array(geometry["sort" if side == "left" else "lift"][side]["root"])[:3, 3]


def nominal_root(side):
    return np.array([22.36485, 119 if side == "right" else 481, 2.40026]) / 1000


def read_manual(path, side):
    data = json.loads(path.read_text())
    angles = np.asarray(data[side + "_arm"], dtype=float)
    delta = np.asarray(data["root_delta_world_mm"][side], dtype=float)
    if (angles.shape != (6,) or angles[-1] != 0 or not np.all(abs(angles) <= 25)
            or delta.shape != (3,) or not np.all(abs(delta) <= 50)):
        raise ValueError(f"Invalid manual calibration for {side} in {path}")
    return angles[:5], reference_root(side) + delta / 1000


def seed_manual(path, station):
    if path.exists():
        return
    values = {"root_delta_world_mm": {}}
    for side, model in station.wrists.items():
        values[side + "_arm"] = [*model["joint_delta_deg"], 0.]
        base = (nominal_root(side) - reference_root(side)) * 1000
        values["root_delta_world_mm"][side] = (base + model["root_delta_world_mm"]).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete seed exactly once, including if two checks overlap.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as stream:
        json.dump(values, stream, indent=2)
        stream.flush()
        try:
            os.link(stream.name, path)
        except FileExistsError:
            pass
