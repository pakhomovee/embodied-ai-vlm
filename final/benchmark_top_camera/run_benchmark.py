"""Benchmark uncertainty in the fixed front/top camera's calibrated position."""

import sys
from functools import partial
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().with_name("results.csv")
sys.path.insert(0, str(OUTPUT.parent.parent))

from benchmark_joint_calibration.run_benchmark import main, run_trial  # noqa: E402

NOISE_LEVELS_MM = (0, 10, 25, 50)
FIRST_SEED = 2000
TRIALS_PER_TASK = 4
FIELDS = (
    "noise_bound_mm", "task", "seed", "scene_seed", "world_xyz_offset_mm",
    "outcome", "output",
)


def camera_perturbation(seed, bound_mm):
    scene_rng, noise_rng = np.random.SeedSequence(seed).spawn(2)
    scene_seed = int(scene_rng.generate_state(1)[0])
    offset = np.random.default_rng(noise_rng).uniform(-bound_mm, bound_mm, size=3)
    return scene_seed, offset


if __name__ == "__main__":
    raise SystemExit(main(
        levels=NOISE_LEVELS_MM,
        first_seed=FIRST_SEED,
        output=OUTPUT,
        trials_per_task=TRIALS_PER_TASK,
        fields=FIELDS,
        trial=partial(
            run_trial,
            perturbation=camera_perturbation,
            offset_option="front_camera_position_error_mm",
            unit=" mm",
        ),
    ))
