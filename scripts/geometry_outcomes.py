"""Check whether changes in the arm model affect full contact replay."""

import csv
import subprocess
import sys

from scripts.geometry_fit import PROFILE, replay
from scripts.geometry_samples import OUT


def run(task, ep):
    row = replay.cases(PROFILE)[task, ep]
    env = replay.replay_env(task, ep, PROFILE, geometry=True)
    try:
        for reason in replay.replay_frames(env, *replay.initialize(env, row)):
            if reason:
                break
        return [task, ep, int(row["expected_pass"]), int(reason == "success")]
    finally:
        env.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with (OUT / f"outcomes-{sys.argv[1]}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            for key in sys.argv[2:]:
                task, ep = key.split(":")
                writer.writerow(run(task, int(ep)))
    else:
        cases = [f"{t}:{i}" for t, i in replay.cases(PROFILE) if i % 5 == 3]
        with (OUT / "outcomes.csv").open("w") as f:
            f.write("task,episode,prior,candidate\n")
            for n in range(0, len(cases), 8):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.geometry_outcomes",
                        str(n),
                        *cases[n : n + 8],
                    ],
                    check=True,
                )
                f.write((OUT / f"outcomes-{n}.csv").read_text())
                f.flush()
