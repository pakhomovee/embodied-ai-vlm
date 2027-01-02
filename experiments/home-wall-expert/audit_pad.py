"""Audit single-pad corrections from physics evidence at the original tick times.

The recorded positions give a 30 Hz displacement series. Contact, support
and unintended grasp checks use all eight substeps per issued command.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from evidence import dumps, sha256
from scoring import TABLE


def check_pad(z, op):
    a, b, i = op["start"], op["tick"], op["body"]
    if not 0 <= a < b <= len(z["controls"]) or b * 8 > len(z["ticks"]):
        raise ValueError("bad push interval")
    ticks = z["ticks"][a * 8 : b * 8]
    controls = z["controls"][a:b]
    pos = z["poses"][a : b + 1, :8, :3].astype(float) * 1000.0
    delta = pos - pos[0]
    direction = np.asarray(op["axis"], float)
    if direction.shape != (2,) or np.linalg.norm(direction) < 0.999:
        raise ValueError("invalid direction")
    direction /= np.linalg.norm(direction)
    smooth = delta[:, i, :2] @ direction
    travel = float(smooth[-1])
    if abs(travel - op["travel"]) > 0.002:
        raise ValueError("inconsistent pad travel")
    available = ticks["hit"] & (1 << i) > 0
    other = ticks["hit"] & (65535 - (1 << i)) > 0
    has_load = bool(np.any(available & (ticks["max_load"] > 0)))
    untouched = not np.any(other)
    clear = bool(not np.any(controls["off"]) and not np.any(ticks["grip"] != -1))
    sup = op["support"] if op["support"] is not None else TABLE
    direct_support = bool(np.all(ticks["on"][:, i] & (1 << sup)))
    drift = float(np.max(np.linalg.norm(delta[:, sup], axis=1))) if sup != TABLE else 0.0
    riders = sorted(op["loaded"], key=lambda j: pos[0, j, 2])
    parent = i
    supported = True
    for j in riders:
        supported &= bool(np.all(ticks["on"][:, j] & (1 << parent)))
        parent = j
    slip = float(np.max(np.linalg.norm(delta[:, riders] - delta[:, [i]], axis=2))) if riders else 0.0
    rider_motion = (delta[-1, riders, :2] @ direction).tolist()
    scale = min(0.45, float(op["planned"]) * 0.5)
    physical = bool(
        has_load
        and untouched
        and clear
        and direct_support
        and supported
        and slip <= 1.2
        and drift <= 0.8
        and travel > scale
        and all(v > scale for v in rider_motion)
    )
    return dict(
        start=a,
        end=b,
        body=i,
        carrier=sup,
        loaded=riders,
        probe_type=op["kind"],
        jitter_active=not np.any(controls["off"]),
        ungrasped=not np.any(ticks["grip"] != -1),
        hit_ticks=int(available.sum()),
        other_hit_ticks=int(other.sum()),
        measured_load=has_load,
        direct_support=direct_support,
        riders_supported=supported,
        peak_support_mm=drift,
        rider_drift_mm=slip,
        rider_displacement_mm=rider_motion,
        max_step_mm=op.get("peak_step_mm"),
        requested_mm=op["planned"],
        actual_mm=travel,
        error_mm=travel - op["planned"],
        transverse_mm=float(np.max(abs(delta[:, i, :2] @ [-direction[1], direction[0]]))),
        verified_motion=physical,
        stop_reason=op["reason"],
    )


def review(folder):
    for r in map(json.loads, (folder / "results.jsonl").read_text().splitlines()):
        if not r.get("pushes"):
            continue
        path = folder / r["trace"]
        if sha256(path) != r["sha256"]:
            raise ValueError("trace changed")
        with np.load(path, allow_pickle=False) as z:
            for op in r["pushes"]:
                yield dict(idx=r["idx"], wall_pass=r["passed"], **check_pad(z, op))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", nargs="+")
    for name in cli.parse_args().panel:
        folder = Path(os.environ["WALL_RUN"]) / "panel" / name
        rows = list(review(folder))
        (folder / "pads.jsonl").write_text("".join(dumps(r) + "\n" for r in rows))
        print(
            name,
            len(rows),
            "attempts",
            dict(
                Counter(
                    k
                    for r in rows
                    for k in (
                        "jitter_active",
                        "ungrasped",
                        "measured_load",
                        "direct_support",
                        "verified_motion",
                    )
                    if r[k]
                )
            ),
        )
        good = [r for r in rows if r["verified_motion"]]
        if good:
            print(
                "confirmed and passed",
                len({r["idx"] for r in good if r["wall_pass"]}),
                "absolute travel error, mm",
                np.percentile([abs(r["error_mm"]) for r in good], [50, 95, 100]).round(3),
                "max support drift, mm",
                round(max(r["peak_support_mm"] for r in good), 3),
            )


if __name__ == "__main__":
    main()
