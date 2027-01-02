"""Independent inspection of a change in face separation over a row repair.

This diagnostic does not confer qualification or change the grid-centered
slide audit. Check face separation at both endpoints, original identities,
support, pads and adjacent drift from records outside the controller.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_contact import check_slide
from evidence import dumps, sha256
from params import EpisodeParams
from scoring import TABLE, WallGeometry, face_gap


def assess(z, r, op):
    a, b = op["start"], op["stop"]
    g = WallGeometry(EpisodeParams.loads(str(z["params"])))
    poses = z["poses"][a : b + 1, :8]
    pos = poses[:, :, :3].astype(float) * 1000.0
    readings = z["ticks"][8 * a : 8 * b]
    score = check_slide(z, op)
    pulse = [op["body"], *op["riders"]]
    touch = op["held"]

    def cells(x):
        d = np.linalg.norm(x[None, :, :] - g.sites[:, None, :], axis=2)
        d[:, touch] = np.inf
        return [int(row.argmin()) if row.min() <= 14.4 else -1 for row in d]

    before = cells(pos[0])
    after = cells(pos[-1])
    occupied = [i for i in before if i >= 0]
    stable = bool(
        before == after and len(set(occupied)) == len(occupied) and all(i in occupied for i in pulse)
    )
    clear = not np.any(readings["hit"] & sum(1 << j for j in occupied))
    chain = True
    for k, i in enumerate(before):
        if i < 0:
            continue
        sub = before[g.below[k]] if g.below[k] >= 0 else TABLE
        if sub < 0 or not np.all(readings["on"][:, i] & (1 << sub)):
            chain = False
    stationary = [i for i in occupied if i not in pulse]
    drift = float(np.linalg.norm((pos - pos[:1])[:, stationary], axis=2).max(initial=0.0))

    def gaps(idx):
        rot = Rotation.from_quat(poses[idx][:, [4, 5, 6, 3]]).as_matrix()
        return [
            abs(face_gap(pos[idx], rot, i, before[g.side[k]]))
            for k, i in enumerate(before)
            if i >= 0 and g.side[k] >= 0 and before[g.side[k]] >= 0
        ]

    pre, post = gaps(0), gaps(-1)
    x = max(pre, default=0.0)
    y = max(post, default=0.0)
    return dict(
        index=r["idx"],
        seed=r["case"]["seed"],
        start=a,
        stop=b,
        tool=touch,
        shifted=pulse,
        max_gap_before_mm=x,
        max_gap_after_mm=y,
        travel_mm=score["actual"],
        contact_samples=score["contacts"],
        peak_N=score["peak_N"],
        support=chain,
        clear=clear,
        identity=stable,
        drift_mm=drift,
        held=score["held"],
        grid_slide_confirmed=score["confirmed"],
        wall_pass=r["passed"],
        seam_closed=bool(
            stable
            and chain
            and clear
            and drift <= 0.55
            and score["held"]
            and score["actual"] > 0.2
            and score["contacts"] > 0
            and x > g.tol.gap
            and y <= g.tol.gap
        ),
    )


def review(name):
    directory = Path(os.environ["WALL_RUN"]) / "panel" / name
    result = []
    for r in map(json.loads, (directory / "results.jsonl").read_text().splitlines()):
        events = [q for q in r.get("slides", []) if q.get("mechanism") == "seam"]
        if not events:
            continue
        archive = directory / r["trace"]
        if sha256(archive) != r["sha256"]:
            raise ValueError("trace hash mismatch")
        with np.load(archive, allow_pickle=False) as z:
            result.extend(assess(z, r, op) for op in events)
    (directory / "seams.jsonl").write_text("".join(dumps(q) + "\n" for q in result))
    print(
        name,
        len(result),
        "attempts",
        sum(q["seam_closed"] for q in result),
        "closed within limits",
        sum(q["seam_closed"] and q["wall_pass"] for q in result),
        "with passing wall",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    for panel in cli.parse_args().names:
        review(panel)
