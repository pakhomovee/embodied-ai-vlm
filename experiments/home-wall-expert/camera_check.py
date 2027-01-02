"""Compare actual native RGB exposure delivery and lazy evaluation of the same frames."""

import argparse
import gc
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from environment import WallCopyTask, WallEnvConfig
from evidence import dumps
from telemetry import Rollout


def run(seed, tier, shape, controls, frequency, out):
    task = WallCopyTask(WallEnvConfig(seed, tier, shape), mode="native", read_back=True)
    p = task.p
    controller = Rollout()
    actions = []
    measurements = []
    frames = {}
    physical = {}
    for i in range(controls):
        if i % frequency == 0:
            obs = task.observe()
            assert obs["exposure_tick"] == task.sim.tick - 16
            assert obs["delivery_tick"] == task.sim.tick - 3
            assert np.array_equal(obs["rgb"], task.observe()["rgb"])
            assert obs["rgb"].shape == (2, 144, 192, 3) and obs["rgb"].dtype == np.uint8
            assert set(obs) == {"rgb", "exposure_tick", "delivery_tick", "control", "history", "state"}
            frames[i] = obs["rgb"]
            measurements.append(obs["state"])
            physical[i] = (task.sim.state.copy(), task.e.pos.copy())
        act = controller.act(task.state())
        if controller.stop:
            break
        actions.append(act)
        task.step(act, expert=True)
        if task.done:
            break
    del task
    gc.collect()
    other = WallCopyTask(p, mode="deferred", noise_seed=seed)
    errors = []
    count = 0
    for i, action in enumerate(actions):
        if i in frames:
            v = other.observe(privileged=True)
            v2 = other.observe()
            np.testing.assert_array_equal(v2["rgb"], v["rgb"])
            np.testing.assert_array_equal(other.sim.state, physical[i][0])
            np.testing.assert_array_equal(other.e.pos, physical[i][1])
            np.testing.assert_array_equal(v["state"], measurements[count])
            np.testing.assert_array_equal(v["episode"]["goal"], p.grid)
            diff = abs(v2["rgb"].astype(float) - frames[i])
            errors.append(dict(t=i, max=diff.max(axis=(1, 2, 3)), mae=diff.mean(axis=(1, 2, 3))))
            if i in (0, max(frames)):
                file = out / f"{seed}-{i}.png"
                assert cv.imwrite(str(file), np.hstack(v2["rgb"])[:, :, ::-1])
            count += 1
        other.step(action, expert=True)
    assert count and len(actions) == controls
    return dict(seed=seed, controls=controls, pairs=count, errors=errors)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--seeds", default="9,82")
    ap.add_argument("--controls", default=65, type=int)
    ap.add_argument("--interval", default=8, type=int)
    ap.add_argument("--tier", default="strong")
    ap.add_argument("--shape", default="512")
    args = ap.parse_args()
    out = Path(os.environ["WALL_RUN"]) / "diagnostics" / args.name
    out.mkdir()
    with (out / "records.jsonl").open("x") as f:
        for seed in map(int, args.seeds.split(",")):
            row = run(seed, args.tier, tuple(map(int, args.shape)), args.controls, args.interval, out)
            f.write(dumps(row) + "\n")
            f.flush()
            print(dumps(row))
