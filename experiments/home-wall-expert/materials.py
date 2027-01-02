"""Paired physical checks at the eight material corners and maximum delay.

Each case draws its own complete episode. The same initial scene is used
across the eight low/high choices and severities for a given seed. These
are development cases, excluded from formal qualification.
"""

import argparse
import os
from itertools import product
from pathlib import Path

from assessment import Case, panel


def material_cases(base, n, tiers, events, *, max_lag=True):
    jobs = []
    for event in events:
        shape = (1, 1) if event == "inward" else (2, 1)
        for seed in range(base, base + n):
            for tier in tiers:
                for wood, jaw, table in product((0.7, 1.3), repeat=3):
                    overrides = dict(wood=wood, jaw=jaw, table=table)
                    if max_lag:
                        overrides.update(
                            delay={"moderate": 4, "strong": 4, "large": 6, "extreme": 8}[tier],
                            servo_ticks=6,
                        )
                    jobs.append(Case(seed, tier, shape, event, seed % 3, overrides))
    return jobs


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--base", type=int, default=63100)
    cli.add_argument("-n", type=int, default=1)
    cli.add_argument("-j", type=int, default=4)
    cli.add_argument("--tiers", default="moderate,strong,large,extreme")
    cli.add_argument("--events", default="inward,inward_loaded")
    cli.add_argument("--sample-delay", action="store_true")
    opt = cli.parse_args()
    cases = material_cases(
        opt.base, opt.n, opt.tiers.split(","), opt.events.split(","), max_lag=not opt.sample_delay
    )
    panel(Path(os.environ["WALL_RUN"]) / "panel" / opt.name, cases, opt.j, "poses")
