"""Paired, command-only replays with small changes to the initial cube pose.

The shifts are synthetic. The real trial was recorded at one pose only, so
displacement from that endpoint is a sensitivity metric, not accuracy on new
demonstrations. No measured state is injected after initialization.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from so101.simulator.home_copy import PHYSICAL, REFINED

from .home_copy_replay import OUT, TAKES, replay


def offsets(power, seed):
    # Single-axis checks need only the simulation dependencies.
    axes = np.diag([2.0, 2.0, 4.0])
    yield from (("axis", row.tolist()) for row in np.vstack((axes, -axes)))
    if power:
        from scipy.stats import qmc

        design = qmc.Sobol(d=3, seed=seed).random_base2(power)
        for row in (design * 2 - 1) @ axes:
            yield "joint", row.tolist()


def paired(case):
    label, kind, delta = case
    row = {"take": label, "kind": kind, "delta_mm_deg": delta}
    for key, profile in [("physical", PHYSICAL), ("refined", REFINED)]:
        result = replay(
            label,
            profile,
            perturb=delta,
            visuals=False,
            outline=True,
            score_outline=True,
        )
        row[key] = {
            "peak_mm": result["peak_lift_mm"],
            "end_mm": result["end_difference_mm"],
            "end_yaw_deg": abs(
                (result["yaw_deg"] - result["estimated_real_yaw_deg"] + 45) % 90 - 45
            ),
        }
    return row


def summarize(rows):
    for kind in ("axis", "joint"):
        cases = [r for r in rows if r["kind"] == kind]
        if not cases:
            continue
        for name in ("physical", "refined"):
            results = [r[name] for r in cases]
            lifts = sum(r["peak_mm"] >= 10 for r in results)
            close = sum(r["peak_mm"] >= 10 and r["end_mm"] <= 10 for r in results)
            print(
                f"{kind} {name}  lifted ≥10 mm {lifts}/{len(cases)}  "
                f"also within 10 mm of the observed endpoint {close}/{len(cases)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "takes", nargs="*", default=[label for label in TAKES if label != "1"]
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--power",
        type=int,
        default=0,
        help="Also run 2**power simultaneous shifts per take (requires SciPy)",
    )
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.power < 0
        or any(t not in TAKES or t == "1" for t in args.takes)
    ):
        parser.error(
            "Use positive workers, non-negative power and cube takes 2, 3a, 3b, 4 or 5"
        )
    deltas = list(offsets(args.power, args.seed))
    cases = [(label, k, delta) for label in args.takes for k, delta in deltas]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(paired, cases))
    OUT.mkdir(exist_ok=True, parents=True)
    output = OUT / f"sensitivity-{args.power}-{args.seed}.json"
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    summarize(rows)


if __name__ == "__main__":
    main()
