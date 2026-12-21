"""One-time export of derived geometry from the original local fit workspace."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "runs/console-v2/ta-alignment"
sys.path.insert(0, str(ARCHIVE))
import trial as t

rows = t.read()
out = {
    "offsets": [a * 1000 for a, b, c in t.CHAIN],
    "bases": [b for a, b, c in t.CHAIN],
    "fixed": t.FIX,
    "moving": t.MOV,
    "pivot": t.PIV,
    "directions": t.DIR,
    "focal": t.K[0, 0],
}
for side in ("right", "left"):
    sub = [d for d in rows if d["side"] == side]
    q = np.stack([d["q"][d["t"]] for d in sub])
    angles = t.angle_at(t.SETUP.arm, side, q[:, 5])
    samples = t.samples(sub, side)
    lm = t.landmarks(side, "fit")
    start = json.loads((ARCHIVE / f"{side}2.json").read_text())["seat"]
    arrays = {
        "q": q,
        "cube": [d["v"] for d in sub],
        "hold": [d["hold"] for d in sub],
        "task": [d["task"] for d in sub],
        "episode": [d["i"] for d in sub],
        "jaw": [t.PIV[:3, :3] @ t.cv.Rodrigues(t.AX * a)[0] for a in angles],
        "root": t.BASE[side],
        "camera": t.ORIG[side],
        "start": start,
    }
    for i, a in enumerate(lm):
        arrays[f"lm{i}"] = a
    for i, a in enumerate(samples):
        arrays[f"sample{i}"] = a
    out.update({side + "_" + k: v for k, v in arrays.items()})
np.savez_compressed(HERE / "geometry.npz", **out)
