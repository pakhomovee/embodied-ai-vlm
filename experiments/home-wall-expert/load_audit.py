"""Measure per-pad contact peaks from every physics tick, including terminal ticks."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np


def peaks(ticks, handoff):
    x = ticks["max_load"]
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("nonfinite or negative jaw load")
    begin = len(x) if handoff is None else min(8 * int(handoff), len(x))
    if begin < 0:
        raise ValueError("negative handoff")
    peak = float(x.max(initial=0.0))
    return dict(
        peak_force=peak,
        peak_tick=1 + int(np.argmax(x)) if peak > 0.0 else None,
        prefix_peak=float(x[:begin].max(initial=0.0)),
        evaluated_peak=None if handoff is None else float(x[begin:].max(initial=0.0)),
        last_peak=float(x[((len(x) - 1) // 8) * 8 :].max(initial=0.0)),
    )


def measured(folder, r):
    data = (folder / r["trace"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != r["sha256"]:
        raise ValueError("trace hash mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        ticks = z["ticks"]
        if len(ticks) != r["ticks"]:
            raise ValueError("tick count mismatch")
        return peaks(ticks, r["handoff"])


def index(folder, cache):
    known = {}
    if cache.exists():
        for l in cache.read_text().splitlines():
            rec = json.loads(l)
            known[rec["sha256"]] = rec
    n = 0
    with cache.open("a") as dest:
        for p in sorted((folder / "completed").glob("*.json")):
            r = json.loads(p.read_text())
            if not r.get("trace") or r["sha256"] in known:
                continue
            k = dict(
                idx=r["idx"],
                sha256=r["sha256"],
                status=r["status"],
                original_summary=r.get("peak_force"),
                row=r["row"],
                **measured(folder, r),
            )
            dest.write(json.dumps(k, allow_nan=False, separators=(",", ":")) + "\n")
            dest.flush()
            known[k["sha256"]] = k
            n += 1
            if n % 500 == 0:
                print(n, "measured")
    high = [r for r in known.values() if r["peak_force"] > 250.0]
    print(
        "total",
        len(known),
        "new",
        n,
        "above guard",
        len(high),
        "passed",
        sum(r["status"] == "pass" for r in high),
    )
    for r in high:
        print(
            r["idx"],
            r["row"],
            r["status"],
            round(r["original_summary"], 2),
            round(r["peak_force"], 2),
            r["peak_tick"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matrix")
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    index(Path(os.environ["WALL_RUN"]) / "matrix" / a.matrix, a.cache)
