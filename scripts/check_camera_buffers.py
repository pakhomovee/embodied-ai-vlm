"""Render both complete Sort timing traces in SAPIEN with archived targets."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from so101.config import compose_run
from so101.simulator.sort_env import SortEnv
from so101.simulator.timing import recorded_runs

OUT = Path(__file__).resolve().parents[1] / "runs/camera-timing"


def targets(run):
    with ZipFile(Path.home() / "Downloads/ta-session-20261217.zip") as archive:
        rows = csv.DictReader(archive.read("commands.csv").decode().splitlines())
        keys = [
            k for k in rows.fieldnames if k.startswith("sent_") and k != "sent_unix_s"
        ]
        data = {
            (int(r["step"]), r["arm"]): [float(r[k]) for k in keys]
            for r in rows
            if int(r["run_id"]) == run
        }
    return [
        np.r_[data[i, "left_arm"], data[i, "right_arm"]]
        for i in range(1, len(data) // 2 + 1)
    ]


def check(run):
    actions = targets(run)
    trace = recorded_runs("sort")[run]
    assert len(actions) == len(trace.clock)
    env = SortEnv(
        compose_run(
            "sort_env",
            [
                "setup=station_8490",
                "+geometry@setup=sort",
                "camera_timing.profile=ta_recorded",
                f"camera_timing.run={run}",
            ],
        )
    )
    previous = None
    repeated = {v: 0 for v in trace.views}
    equal_new = {v: 0 for v in trace.views}
    frames = []
    try:
        obs, info = env.reset(seed=run)
        for i in range(len(actions)):
            if i:
                obs, _, terminated, truncated, info = env.step(actions[i - 1])
                assert not terminated and truncated == (i == len(actions) - 1), info
            m = info["camera_timing"]
            assert m["index"] == i
            for j, v in enumerate(trace.views):
                tile = obs["images"][v]
                assert tile.shape == (480, 640, 3) and tile.dtype == np.uint8
                if i:
                    same = np.array_equal(tile, previous[v])
                    reuse = trace.sources[i, j] == trace.sources[i - 1, j]
                    if reuse:
                        assert same, (run, i, v)
                        repeated[v] += 1
                    elif same:
                        equal_new[v] += 1
            previous = obs["images"]
            if i < 36:
                frames.append(
                    np.hstack(
                        [
                            cv2.resize(
                                obs["images"][v][:, :, ::-1],
                                (240, 180),
                                interpolation=cv2.INTER_AREA,
                            )
                            for v in trace.views
                        ]
                    )
                )
            if i % 100 == 0:
                print(run, i, flush=True)
        assert not env.camera_buffer.pending
        result = {
            "observations": len(actions),
            "reused_identical": repeated,
            "fresh_identical": equal_new,
            "physics_ticks": env.physics_ticks,
        }
        print(result, flush=True)
        (OUT / f"gpu-{run}.json").write_text(json.dumps(result, indent=2))
        for i, im in enumerate(frames):
            cv2.imwrite(str(OUT / f"{run}-{i}.jpg"), im)
    finally:
        env.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for run in (16, 17):
        check(run)
    report = {r: json.loads((OUT / f"gpu-{r}.json").read_text()) for r in (16, 17)}
    dest = OUT.parents[1] / "experiments/records/camera-diagnostic/timing-gpu.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(report, indent=2))
