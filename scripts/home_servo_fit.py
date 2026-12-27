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

from so101.simulator.home_copy import CONFIG, PHYSICAL, REFINED, ROOT
from so101.simulator.home_servo import HomeServo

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


def drive_response(params, iterations=16):
    """Approximate one 240 Hz tick of the implicit PD drive, offline only.

    A diagonal approximation to the effective link inertia (kg m²) plus
    motor armature. Propagate position error and velocity (angle per tick)
    for one solver iteration, then compose the 2x2 maps for the full tick.
    """
    mass = np.array([0.007, 0.007, 0.007, 0.001, 0.000045, 0.000016])
    k = np.array(params["stiffness"])
    a = np.array(params["damping"]) / k * 240
    b = (mass + params["inertia"]) * 240**2 / k
    n = iterations
    z = 1 / (a * n + 1 + b * n * n)
    step = np.moveaxis(np.array([[1 - z, z * b * n], [-n * z, z * b * n * n]]), -1, 0)
    r = np.linalg.matrix_power(step, n)
    return np.array([1 - r[:, 0, 0], r[:, 0, 1], -r[:, 1, 0], r[:, 1, 1]]).T


def features(label, config, encoder_ranges=None):
    _, _, sent, measured = read(label)
    gravity = []

    def sample(sim, t):
        gravity.append(sim.arm.compute_passive_force(True, False)[:6])

    replay(label, config, sample=sample, visuals=False)
    g = np.asarray(gravity)
    ix = np.searchsorted(sent[:, 0], np.arange(len(g)) / 240, "right") - 1
    actions = sent[:, 1:]
    if encoder_ranges is not None:
        actions = HomeServo.encoder_targets(actions, encoder_ranges)
    targets = np.where(ix[:, None] < 0, measured[0, 1:], actions[ix])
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


def fit(fn, records, labels, task, *, response=None):
    j, seed = task
    refined = response is not None
    # Avoid learning a jaw drive from intervals blocked by a cube.
    selected = ["1"] if j == 5 else labels
    data = np.vstack([rows(records[l], j) for l in selected])

    def cost(p):
        p = np.ascontiguousarray((*p, *response[j]) if refined else p, dtype=np.float64)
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
        cost,
        b,
        popsize=7 if refined else 5,
        maxiter=100 if refined else 60,
        seed=seed + j,
        tol=0.001,
        polish=False,
    )
    res = minimize(
        cost,
        res.x,
        method="Nelder-Mead",
        bounds=b,
        options={"maxiter": 1250 if refined else 750, "xatol": 1e-5},
    )
    return res.fun, res.x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=[*GROUPS, "all"], default="blue")
    parser.add_argument(
        "--refined", action="store_true", help="Fit encoder-aware, second-order drives"
    )
    parser.add_argument(
        "--fit-only", action="store_true", help="Do not replay the excluded takes"
    )
    args = parser.parse_args()
    profile_name = "home_copy_refined" if args.refined else "home_copy_servo"
    base = REFINED if args.refined else PHYSICAL
    prefix = "refined-" if args.refined else ""
    seeds = (271, 557, 821) if args.refined else (271,)
    response = drive_response(base["servo"]) if args.refined else None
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
                *(["-ffp-contract=off", "-fno-math-errno"] if args.refined else []),
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("home_servo_loss.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        module = C.CDLL(str(lib))
        fn = module.refined_loss if args.refined else module.loss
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
                    cache[key] = features(label, model, base.get("encoder_ranges"))
                records[label] = cache[key]
            search = partial(fit, fn, records, labels, response=response)
            tasks = [(j, seed) for seed in seeds for j in range(6)]
            fits = list(pool.map(search, tasks))
            # Select by training loss only, independently for each servo.
            p = np.stack([min(fits[j::6], key=lambda r: r[0])[1] for j in range(6)]).T
            servo = {
                **base["servo"],
                **dict(zip(KEYS, p.round(7).tolist(), strict=True)),
            }
            profile = json.loads((ROOT / f"configs/{profile_name}.json").read_text())
            profile["servo"] = servo
            (OUT / f"{prefix}without-{group}.json").write_text(
                json.dumps(profile, indent=2) + "\n"
            )
            print(f"Wrote {prefix}without-{group}.json", flush=True)
            if args.fit_only:
                continue
            for label in GROUPS[group]:
                res = replay(label, {**base, **profile})
                print(group, label, res["mae"], res["end_difference_mm"], flush=True)


if __name__ == "__main__":
    main()
