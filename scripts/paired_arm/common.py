"""Simulation-only shoulder and wrist travel study. All angles here are model degrees."""

import json
from functools import lru_cache

import numpy as np
from omegaconf import OmegaConf, open_dict

from scripts.phase4.physics import PROFILE, TICKS, replay
from scripts.phase4.reconstruct import cfg, joints

__all__ = [
    "JOINTS",
    "LIMITS",
    "OUT",
    "PROFILE",
    "ROOT",
    "TASKS",
    "TICKS",
    "base",
    "environment",
    "grid",
    "recorded",
    "replay",
    "sides",
    "specs",
    "split",
]

ROOT = replay.ROOT
OUT = ROOT / "runs/paired-arm"
TASKS = ("lift", "stack", "sort")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LIMITS = np.rad2deg(
    np.array(
        [
            [-1.91986, 1.91986],
            [-1.74533, 1.74533],
            [-1.69, 1.69],
            [-1.65806, 1.65806],
            [-2.74385, 2.84121],
        ]
    )
)


def sides(t):
    return ("left", "right") if t == "sort" else ("right",)


def split(i):
    return "test" if i % 5 == 3 else "validation" if i % 5 == 1 else "train"


def recorded(t, e, s):
    a = joints(t)[e]
    return a[:, :6] if s == "left" else a[:, -6:]


def base(t, s):
    return cfg(t, "wrist_fit")["arm"]["ta"][s]


def grid():
    sets = {}
    evidence = {}
    for t in TASKS:
        for s in sides(t):
            q = (
                np.vstack(
                    [recorded(t, e, s)[:, :5] for e in joints(t) if split(e) == "train"]
                )
                + base(t, s)["joint_delta_deg"]
            )
            sets[t, s] = q
            evidence[t + "-" + s] = {"min": q.min(0).tolist(), "max": q.max(0).tolist()}
    solutions = {}
    for kind in ["B0", "B1", "B2", "B3", "B4"]:
        offsets = {}
        for (t, s), q in sets.items():
            low = np.maximum(LIMITS[:, 0] - q.min(0), 0)
            high = np.minimum(LIMITS[:, 1] - q.max(0), 0)
            correction = (low + high) * {"B1": 1, "B3": 0.15}.get(kind, 0)
            offsets[t + "-" + s] = correction.tolist()
        extra = {}
        costs = []
        if kind in ("B2", "B3"):
            for j, name in enumerate(JOINTS):
                pair = []
                for l, sign in enumerate([-1, 1]):
                    exceed = [
                        (a[:, j] + offsets[t + "-" + s][j] - LIMITS[j, l]) * sign
                        for (t, s), a in sets.items()
                    ]
                    rates = [
                        max(float(np.mean(x > d)) for x in exceed)
                        for d in np.arange(0, 10.1, 0.5)
                    ]
                    pair.append(
                        next((i * 0.5 for i, r in enumerate(rates) if r == 0), 10.0)
                    )
                    costs.append([name, l, rates])
                if max(pair) > 0:
                    extra[name] = pair
        solutions[kind] = {"travel": extra, "zeros": offsets, "exceedance_grid": costs}
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "grid.json").write_text(
        json.dumps({"development": evidence, "models": solutions}, indent=2)
    )
    print({k: v["travel"] for k, v in solutions.items()})


@lru_cache(None)
def specs():
    return json.loads((OUT / "grid.json").read_text())["models"]


def environment(t, e, kind):
    env = replay.replay_env(t, e, PROFILE, wrist_fit=True)
    with open_dict(env.config):
        arm = env.config.setup.arm
        if kind == "paired":
            patch = OmegaConf.load(ROOT / f"configs/paired_arm/{t}.yaml")
            arm.merge_with(patch.arm)
        else:
            spec = specs()[kind]
            arm.simulation_travel_deg = spec["travel"]
            for side in sides(t):
                arm.ta[side].joint_delta_deg = (
                    np.array(arm.ta[side].joint_delta_deg)
                    + spec["zeros"][t + "-" + side]
                ).tolist()
    return env


if __name__ == "__main__":
    grid()
