"""Reconstruct green Sort centers from five opening frames. No motion or scoring input."""

import argparse
import csv
from pathlib import Path

from scripts.verify_ta_cameras import episodes, recording
from so101.config import compose_run
from so101.simulator.setup import station_from
from so101.simulator.ta_placement import sort_initial_poses


def estimate_centers():
    stations = {view: station_from(compose_run(
        "sort_env", ["setup=ta_contact", f"setup.front_view={view}"]).setup)
        for view in ("sort_A", "sort_B")}
    for episode, length in enumerate(episodes("sort")["length"]):
        view = "sort_A" if episode < 49 else "sort_B"
        frames = recording("sort", episode, "front", [1, 3, 5, 7, 9], length)
        xy, _, rms = sort_initial_poses(list(frames.values()), stations[view])["green"]
        yield dict(episode=episode, x_m=xy[0], y_m=xy[1], silhouette_rms_mm=rms * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/ta-green-centers.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "x_m", "y_m", "silhouette_rms_mm"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(estimate_centers())


if __name__ == "__main__":
    main()
