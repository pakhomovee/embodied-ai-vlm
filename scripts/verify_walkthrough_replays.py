"""Audit each full walkthrough profile in bounded Metal sessions and merge complete batches."""

import argparse
import csv
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import compare


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def batch(station, rows, out, archive_top=False):
    metrics, contacts, outcomes = [], [], []
    for row in rows:
        metrics.extend(compare(row, station, contacts, outcomes=outcomes, archive_top=archive_top))
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "contacts.csv", contacts)
    write_csv(out / "outcomes.csv", outcomes)


def run(station, out, offset, workers, archive_top=False):
    cases = list(replay.cases(station).values())
    size = 10
    if offset is not None:
        batch(station, cases[offset : offset + size], out, archive_top)
        return
    out.mkdir(parents=True, exist_ok=True)
    results = {name: [] for name in ("metrics", "contacts", "outcomes")}

    def audit_batch(start):
        with tempfile.TemporaryDirectory(dir=out) as raw:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.verify_walkthrough_replays",
                    station,
                    "--out",
                    raw,
                    "--offset",
                    str(start),
                    *(["--archive-top"] if archive_top else []),
                ],
                check=True,
            )
            chunk = {}
            for name in results:
                with (Path(raw) / f"{name}.csv").open() as stream:
                    chunk[name] = list(csv.DictReader(stream))
        return chunk

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, chunk in enumerate(pool.map(audit_batch, range(0, len(cases), size)), 1):
            for name, data in chunk.items():
                results[name].extend(data)
            print(f"{station}: verified {i * size}/{len(cases)}", flush=True)
    if (
        len(results["metrics"]) != 5550
        or len(results["contacts"]) != 350
        or len(results["outcomes"]) != 250
    ):
        raise ValueError("Incomplete walkthrough audit")
    for name, data in results.items():
        write_csv(out / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--offset", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--archive-top", action="store_true")
    args = parser.parse_args()
    run(
        args.station,
        args.out or replay.ROOT / "runs/walkthroughs" / args.station / "audit",
        args.offset,
        args.workers,
        args.archive_top,
    )
