"""Export anonymized host-clock schedules. No images, commands or absolute dates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.ta_session_audit import DIGEST

DEST = Path(__file__).resolve().parents[1] / "src/so101/simulator/ta_timing.npz"


def export(path, dest=DEST):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the complete December 17 TA log archive")
    arrays = {}
    with ZipFile(path) as z:
        runs = csv.DictReader(z.read("runs.csv").decode().splitlines())
        for run in runs:
            key = run["task"] + "_" + run["run_id"]
            filename = next(f for f in z.namelist() if f.endswith("/" + run["source"]))
            lines = z.read(filename).splitlines()[
                int(run["start_line"]) - 1 : int(run["end_line"])
            ]
            events = [json.loads(line) for line in lines]
            assert (
                events[0]["event"] == "operation_started" and not events[0]["simulated"]
            )
            sides = (
                ["left_arm", "right_arm"] if run["task"] == "sort" else ["right_arm"]
            )
            views = (
                ["front", "left_wrist", "right_wrist"]
                if len(sides) == 2
                else ["front", "wrist"]
            )
            polls = []
            observations = []
            for e in events:
                if e["event"] == "camera_age":
                    polls.append(
                        [e["time"], *[e["time"] - e["seconds"][v] for v in views]]
                    )
                elif e["event"] == "measured":
                    poll = polls[-1]
                    measured = e["time"]
                    sent = {}
                elif e["event"] == "command_sent":
                    sent[e["arm"]] = e["time"]
                    if len(sent) == len(sides):
                        observations.append(
                            [poll[0], measured, *[sent[s] for s in sides]]
                        )
                        sent = {}
            assert len(observations) * len(sides) == int(run["arm_commands"])
            origin = observations[0][1]

            def micros(a, origin=origin):
                return np.rint((np.asarray(a) - origin) * 1.0e6).astype(np.int64)

            arrays[key] = micros(observations)
            for i, view in enumerate(views, 1):
                # Multiple freshness probes can reference one host read. Clock
                # rounding and event logging jitter perturb the inferred arrival.
                raw = micros(polls)
                starts = np.r_[
                    0, np.flatnonzero(np.abs(np.diff(raw[:, i])) >= 1000) + 1
                ]
                arrival = []
                for segment in np.split(raw, starts[1:]):
                    arrival.append(min(int(np.median(segment[:, i])), segment[0, 0]))
                arrival = np.asarray(arrival)
                assert np.all(np.diff(arrival) > 0)
                idx = np.searchsorted(arrival, raw[:, 0], side="right") - 1
                expected = (
                    np.searchsorted(starts, np.arange(len(raw)), side="right") - 1
                )
                if not np.array_equal(idx, expected):
                    raise ValueError((key, view, np.flatnonzero(idx != expected)[:10]))
                arrays[key + "_" + view] = arrival
            print(key, len(observations))
    np.savez_compressed(dest, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    export(parser.parse_args().archive)
