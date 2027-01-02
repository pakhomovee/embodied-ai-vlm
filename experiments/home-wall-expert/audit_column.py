"""Verify intact multi-level column motion and the return of the spare.

Only a trial whose original base and every riding body have uninterrupted
support through the remaining dwell can qualify as this direct maneuver.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from audit_contact import check_slide
from evidence import dumps, sha256
from params import EpisodeParams
from scoring import DWELL, TABLE, TABLE_BIT


def check_chain(ticks, chain, *, minimum=3):
    if not len(ticks) or len(set(chain)) != len(chain) or len(chain) < minimum:
        return False
    for top, base in zip(chain, [TABLE] + list(chain[:-1])):
        if not np.all(ticks["on"][:, top] & (1 << base)):
            return False
    return True


def column_result(z, event, row):
    audit = check_slide(z, event)
    p = EpisodeParams.loads(str(z["params"]))
    pair = row["case"]["event"] in ("loaded_x", "loaded_y")
    if pair:
        foot = next(k for k, (col, level) in enumerate(p.cells) if not level and len(p.wall[col]) == 2)
        planned = row["proof"]["ids"][foot : foot + 2]
    else:
        planned = [row["proof"]["neighbor"], *row["proof"]["riders"]]
    actual = [event["body"], *event["riders"]]
    minimum = 2 if pair else 3
    matched = planned == actual and len(planned) >= minimum and event["held"] not in planned
    start, end = event["start"], event["stop"]
    i = event["held"]
    tick = z["ticks"]
    rest = tick[(row["handoff"] if pair else start) * 8 :]
    xyz = z["poses"][:, :8, :3].astype(float) * 1000.0
    prior = xyz[start]
    grid = p.sites()
    foot = int(np.linalg.norm(grid - prior[actual[0]], axis=1).argmin())
    col, level = p.cells[foot]
    occupied = [k for k, (c, _) in enumerate(p.cells) if c == col]
    before_ids = [int(np.argmin(np.linalg.norm(prior - q, axis=1))) for q in grid]
    identity = level == 0 and [before_ids[k] for k in occupied] == actual and i not in before_ids
    same = identity and all(before_ids[k] == row["final"]["ids"][k] for k in occupied)
    intact = check_chain(rest, actual, minimum=minimum)
    untouched = not np.any(rest["hit"] & sum(1 << k for k in actual))
    last = tick[-1]
    dwell = last["dwell"] == DWELL
    stored = (last["on"][i] & TABLE_BIT) > 0 and last["grip"] < 0 and i not in row["final"]["ids"]
    shift = xyz[end, actual] - xyz[start, actual]
    peak = float(np.max(np.linalg.norm(xyz[end:, actual] - xyz[end, actual], axis=2)))
    errors = np.linalg.norm((xyz[-1, actual] - grid[occupied])[:, :2], axis=1) if identity else None
    direct = bool(
        row["passed"]
        and dwell
        and matched
        and same
        and intact
        and untouched
        and stored
        and audit["confirmed"]
    )
    return dict(
        index=row["idx"],
        source=row["case"]["seed"],
        tier=row["case"]["tier"],
        start=start,
        stop=end,
        spare=i,
        column=actual,
        matched=matched,
        original_members=same,
        continuous_support=intact,
        arm_clear=untouched,
        spare_returned=stored,
        travel_mm=shift[:, :2] @ np.array(event["axis"]),
        drift_after_mm=peak,
        grid_mm=errors,
        validated_slide=audit,
        wall_pass=row["passed"],
        direct_success=direct,
    )


def review(name):
    folder = Path(os.environ["WALL_RUN"]) / "panel" / name
    jobs = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    audits = []
    for r in jobs:
        if r["case"]["event"] not in ("column_x", "offset_column", "loaded_x", "loaded_y"):
            raise ValueError("use a column or loaded-base panel")
        if r.get("handoff") is None or not r.get("triggered"):
            continue
        col = [
            x
            for x in r.get("slides", [])
            if x.get("mechanism") in ("column", "end_pair") and x["start"] >= r["handoff"]
        ]
        if col:
            if sha256(folder / r["trace"]) != r["sha256"]:
                raise ValueError("trace changed")
            with np.load(folder / r["trace"], allow_pickle=False) as z:
                audits.extend(column_result(z, h, r) for h in col)
    (folder / "columns.jsonl").write_text("".join(dumps(r) + "\n" for r in audits))
    print(
        name,
        len(jobs),
        "passes",
        sum(r["passed"] for r in jobs),
        "missed",
        sum(r["status"] == "incomplete" for r in jobs),
        "approaches",
        len(audits),
        "verified direct",
        len({r["index"] for r in audits if r["direct_success"]}),
    )
    for r in audits:
        if r["direct_success"]:
            print(
                r["index"],
                r["tier"],
                r["travel_mm"].round(3),
                round(r["validated_slide"]["relative_drift_mm"], 3),
                r["grid_mm"].round(3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", nargs="+")
    for name in cli.parse_args().panel:
        review(name)
