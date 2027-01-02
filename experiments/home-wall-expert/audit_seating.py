"""Separate observed support recovery from evidence of a preceding contact.

The experimental spare is a loose body. A successful build can have a
missing, late or unverified top contact and never earns a slide credit.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from evidence import dumps, sha256, verify
from params import EpisodeParams
from scoring import TABLE_BIT


def first_tick(flag, start):
    hits = np.flatnonzero(flag)
    return start + int(hits[0]) + 1 if hits.size else None


def check(z, op):
    p = EpisodeParams.loads(str(z["params"]))
    a, b = op["start"], op["stop"]
    i = op["held"]
    j = op["column"][-1]
    k, h = op["body"], op["parent"]
    if i in op["column"] or len(set(op["column"])) != len(op["column"]):
        raise ValueError("ambiguous spare or stack")
    poses = z["poses"][:, :8, :3].astype(float) * 1000.0
    ticks = z["ticks"]
    ids = np.argmin(np.linalg.norm(poses[a, None, :, :] - p.sites()[:, None, :], axis=2), axis=1)
    if i in ids or len(set(ids)) != p.n:
        raise ValueError("spare already assigned")
    idx = int(np.flatnonzero(ids == k)[0])
    col, level = p.cells[idx]
    expected = [int(t) for t, (c, _) in zip(ids, p.cells) if c == col]
    if not level or ids[idx - 1] != h or expected != op["column"]:
        raise ValueError("stack mismatch")
    before = 8 * a
    after = 8 * b
    if before < 24 or a >= b or after > len(ticks):
        raise ValueError("probe interval")
    trial = ticks[before:after]
    enabled = trial["on"][:, i] & (1 << j)
    restored = trial["on"][:, k] & (1 << h)
    contact = first_tick(enabled, before)
    load = first_tick(restored, before)
    quiet_start = not np.any(ticks["on"][before - 24 : before, k] & (1 << h))
    work = sum(1 << int(n) for n in ids)
    held = bool(np.all(trial["grip"] == i) and np.all(trial["opposed"] > 0))
    no_arm = bool(not np.any(trial["hit"] & work))
    drift = np.linalg.norm(poses[a : b + 1, ids] - poses[a, ids], axis=2).max()
    at_end = bool(ticks[-1]["on"][i] & TABLE_BIT and ticks[-1]["grip"] < 0)
    stable = bool(np.all(ticks[-720:]["on"][:, k] & (1 << h)) and ticks[-1]["dwell"] == 720)
    order = "missing"
    if load is not None:
        order = (
            "without top contact"
            if contact is None
            else "before"
            if load < contact
            else "same tick"
            if load == contact
            else "after"
        )
    confirmed = bool(
        held and no_arm and quiet_start and at_end and stable and order == "after" and drift < 0.8
    )
    return dict(
        start=a,
        stop=b,
        held=i,
        target=k,
        initially_absent=quiet_start,
        retained=held,
        arm_clear=no_arm,
        top_contact_tick=contact,
        top_samples=int(np.count_nonzero(enabled)),
        support_tick=load,
        order=order,
        peak_drift_mm=drift,
        spare_returned=at_end,
        valid_dwell=stable,
        contact_before_recovery=confirmed,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("continuations")
    args = cli.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "continuations" / args.continuations
    records = []
    completed = 0
    for row in map(json.loads, (folder / "results.jsonl").read_text().splitlines()):
        trace = folder / row["trace"]
        if sha256(trace) != row["sha256"]:
            raise ValueError("trace changed")
        with np.load(trace, allow_pickle=False) as z:
            if verify(z) != row["proof"]:
                raise ValueError("audit mismatch")
            completed += int(row["end"] == "success" and not row["issues"])
            records.extend(
                dict(idx=row["idx"], outcome=row["end"], **check(z, op))
                for op in row["contact_repairs"]
            )
    (folder / "support-checks.jsonl").write_text("".join(dumps(r) + "\n" for r in records))
    print(
        "Completed walls",
        completed,
        "probes",
        len(records),
        "arm clear",
        sum(x["arm_clear"] for x in records),
    )
    print("Support returned relative to top contact", dict(Counter(x["order"] for x in records)))
    print(
        "Top contact before recovery with stable dwell",
        sum(x["contact_before_recovery"] for x in records),
    )


if __name__ == "__main__":
    main()
