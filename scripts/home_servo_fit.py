"""Refit motor parameters offline. Writes candidates only, never changes a profile."""

import argparse
import ctypes as C
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize

from so101.simulator.home_copy import CONFIG, PHYSICAL, ROOT

from .home_copy_replay import BASELINE, OUT, read, replay
from .home_copy_validate import GROUPS, training_labels

KEYS = [
    "delay_ticks",
    "command_gain",
    "sliding_rate",
    "compliance",
    "neighbor",
    "breakaway",
    "load_friction",
    "sliding_fraction",
    "bias",
    "sliding_load",
    "momentum",
    "rotor_gain",
]
TAU = [0.018, 0.019, 0.020, 0.008, 0.009, 0.038]


def features(label, config):
    _, _, sent, measured = read(label)
    gravity = []

    def sample(sim, t):
        gravity.append(sim.arm.compute_passive_force(True, False)[:6])

    replay(label, config, sample=sample, visuals=False)
    g = np.asarray(gravity)
    ix = np.searchsorted(sent[:, 0], np.arange(len(g)) / 240, "right") - 1
    targets = np.where(ix[:, None] < 0, measured[0, 1:], sent[ix, 1:])
    idx = np.ceil(measured[:, 0] * 240).astype(int)
    return targets, g, idx, measured[:, 1:]


def rows(data, j):
    targets, g, idx, y = data
    a = np.zeros((len(g), 6))
    a[:, 0] = targets[:, j]
    a[0, 2] = 1
    a[:, 1] = g[:, j]
    if j < 5:
        a[:, 5] = g[:, j + 1]
    a[idx, 3] = 1000 / len(y)
    a[idx, 4] = y[:, j]
    return a


def fit(fn, records, labels, j):
    # Avoid learning a jaw drive from intervals blocked by a cube.
    selected = ["1"] if j == 5 else labels
    data = np.vstack([rows(records[l], j) for l in selected])

    def cost(p):
        p = np.ascontiguousarray(p, dtype=np.float64)
        return (
            fn(len(data), data.ctypes.data, p.ctypes.data, TAU[j])
            + 0.025 * p[8] ** 2
            + 0.0004 * p[4] ** 2
        )

    b = [
        (0, 19),
        (0.06, 0.95),
        (0.005, 0.35),
        (0, 0),
        (0, 0),
        (0.05, 1.35),
        (0, 0),
        (0.2, 1),
        (-0.25, 0.25),
        (0, 0),
        (-0.1, 0.8),
        (0.045, 0.85),
    ]
    if j in (1, 2, 3):
        b[3] = (0, 12)
        b[6] = (0, 4)
        b[9] = (-0.8, 0.8)
    if j in (1, 2):
        b[4] = (-3, 3)
    res = differential_evolution(
        cost, b, popsize=5, maxiter=60, seed=271 + j, tol=0.001, polish=False
    )
    res = minimize(
        cost,
        res.x,
        method="Nelder-Mead",
        bounds=b,
        options={"maxiter": 750, "xatol": 1e-5},
    )
    return res.x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=[*GROUPS, "all"], default="blue")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        tempfile.TemporaryDirectory() as folder,
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        lib = Path(folder) / "loss.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("home_servo_loss.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = C.CDLL(str(lib)).loss
        fn.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_double]
        fn.restype = C.c_double
        cache = {}
        for group in GROUPS if args.fold == "all" else [args.fold]:
            # The shipped linear compensation already excluded blue.
            # For the other folds estimate gravity with the uncompensated model.
            model = CONFIG if group == "blue" else BASELINE
            labels = training_labels(group)
            records = {}
            for label in labels:
                key = (group == "blue", label)
                if key not in cache:
                    cache[key] = features(label, model)
                records[label] = cache[key]
            p = np.stack(list(pool.map(partial(fit, fn, records, labels), range(6)))).T
            servo = {
                **PHYSICAL["servo"],
                **dict(zip(KEYS, p.round(7).tolist(), strict=True)),
            }
            profile = json.loads((ROOT / "configs/home_copy_servo.json").read_text())
            profile["servo"] = servo
            (OUT / f"without-{group}.json").write_text(json.dumps(profile, indent=2) + "\n")
            for label in GROUPS[group]:
                res = replay(label, {**PHYSICAL, **profile})
                print(group, label, res["mae"], res["end_difference_mm"], flush=True)


if __name__ == "__main__":
    main()
