"""Audit experimental simulated fingers against the complete TA replay archive."""

import argparse
import csv
from pathlib import Path

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import compare
from so101.simulator.fingers import MODELS


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ta-fingers"))
    parser.add_argument("--model", choices=MODELS, default="both")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Choose a zero-based shard below --workers")
    folder = args.out / args.model
    folder.mkdir(exist_ok=True, parents=True)
    records = replay.cases("ta_contact", green_fit=True)
    for (task, i), row in list(records.items())[args.shard::args.workers]:
        stem = f"{task}-{i:03}"
        result = folder / f"{stem}-outcome.csv"
        if result.exists():
            continue
        contacts, outcomes = [], []
        metrics = list(compare(row, "ta_contact", contacts, finger_model=args.model, outcomes=outcomes))
        write_csv(folder / f"{stem}-images.csv", metrics)
        write_csv(folder / f"{stem}-contacts.csv", contacts)
        write_csv(result.with_suffix(".tmp"), outcomes)
        result.with_suffix(".tmp").replace(result)
        print(stem, outcomes[0], flush=True)


if __name__ == "__main__":
    main()
