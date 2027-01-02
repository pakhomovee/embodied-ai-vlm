"""Development measurements only for impulse response verification in free motion."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from environment import WallCopyTask, WallEnvConfig
from residual import sag


def probe(seed):
    cfg = WallEnvConfig(seed, "strong")
    w = WallCopyTask(cfg)
    data = []
    r = np.random.default_rng([78483, seed])
    d = w.p.dynamics
    goal = np.array([-10.0, -52.0, 30.0, 83.0, 5.0])
    for i in range(410):
        v = w.state()
        if i % 13 == 0 and i >= 39 and i < 245:
            goal = r.uniform([-60, -62, 15, 64, -108], [37, -36, 42, 86, 108])
        if i == 247:
            goal = np.array([-10.0, -46.0, 24.0, 82.0, 0.0])
        act = v.action(goal - d.bias + sag(v.gravity), False)
        w.step(act, expert=True)
        if w.done:
            break
        x = w.state()
        data.append(
            np.r_[
                i,
                d.delay,
                d.servo_ticks,
                x.last,
                w.motor.raw[i],
                x.q,
                x.dq,
                sag(x.gravity),
                v.q,
                x.e.hand[:3, 3],
                x.e.hand_table,
                x.e.touched,
            ]
        )
    return np.array(data)


def fit(path, out):
    # Fit normalized step response from independent simulated measurements.
    # The calibration input is the drive command as actually delivered.
    rows = {}
    for f in sorted(path.glob("*.npy")):
        from params import ARM_HI, ARM_LO, dynamics

        d = dynamics(int(f.stem), "strong")
        r = np.load(f)
        if len(r) < 200:
            continue
        i = np.arange(22, len(r))
        i = i[(r[i, -2] == 0) & (r[i, -1] == 0)]
        actual = (np.vstack((np.zeros((d.delay, 5)), r[:, 3:8]))[: len(r)] + d.bias + r[:, 8:13]).clip(
            ARM_LO, ARM_HI
        )
        rows.setdefault(str(d.servo_ticks), []).append(
            (actual[i[:, None] - np.arange(12)], r[i, 13:18] + r[i, 23:28], r[i, 18:23] / 30)
        )
    fits = {}
    for t, samples in rows.items():
        x, y, v = [np.concatenate(z) for z in zip(*samples)]
        kernels = np.zeros((2, 12, 5))
        for j in range(5):
            u = x[:, :, j]
            z = u[:, 1:] - u[:, 0:1]
            for a, tgt in enumerate((y[:, j] - u[:, 0], v[:, j])):
                h = np.linalg.lstsq(z, tgt, rcond=None)[0]
                kernels[a, :, j] = np.r_[(1 - a) - h.sum(), h]
        fits[t] = kernels
    if len(fits) != 5:
        raise RuntimeError("Need all five transfer latencies")
    np.savez(out, **fits)


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "fit":
        fit(Path(os.environ["WALL_RUN"]) / "dev" / "identify", sys.argv[2])
        sys.exit()
    start, n = map(int, sys.argv[1:3])
    root = Path(os.environ["WALL_RUN"]) / "dev" / "identify"
    root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[3]), mp_context=get_context("spawn")) as pool:
        for j, row in enumerate(pool.map(probe, range(start, start + n))):
            np.save(root / f"{j + start}.npy", row)
            if j % 10 == 0:
                print(j, round(time.time() - t))
