"""Reproducible scene and joint calibration inputs."""

import numpy as np


def seeded_perturbation(seed, bound_deg):
    scene_rng, noise_rng = np.random.SeedSequence(seed).spawn(2)
    scene_seed = int(scene_rng.generate_state(1)[0])
    offsets = np.random.default_rng(noise_rng).uniform(-bound_deg, bound_deg, size=5)
    return scene_seed, offsets
