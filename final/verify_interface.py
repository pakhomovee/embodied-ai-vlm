"""Exercise the console policy with rendered RGB and ideal arm tracking, without hardware."""

import json
import os
import numpy as np
from backend import ROOT
from simulation import Simulation, SEEDS
from real import DummyPolicy, DummyPolicyConfig


class Frames:
    """Render only when the controller requests a frame."""

    def __init__(self, sim):
        self.sim = sim

    def __getitem__(self, key):
        if key == "front":
            return self.sim.world.images(len(self.sim.sides) == 2)["front"]
        return self.sim.view("left" if key.startswith("left") else "right").rgb


def verify(task):
    os.environ["TRACK1"] = json.dumps(
        dict(task=task, side="right", profile="default", color="red", mode="auto")
    )
    policy = DummyPolicy(
        DummyPolicyConfig("dual_arm" if task == "sort" else "single_arm")
    )
    sim = Simulation(task, "default", "red", SEEDS[task], False)
    try:
        profile = json.loads(
            (ROOT / "calibration/profiles/real/default.json").read_text()
        )
        state = {
            s + "_arm": np.r_[
                np.rad2deg(sim.read(s)[:5]) - profile[s + "_arm"][:5], 22.0
            ]
            for s in sim.sides
        }
        for tick in range(3600):
            out = policy.get_action(dict(state=state, images=Frames(sim)))
            assert out.shape == (6 * len(sim.sides),) and np.isfinite(out).all()
            if tick == 0:
                np.testing.assert_allclose(out, np.concatenate(list(state.values())))
            if policy.finished:
                print(task, "completed", tick, "control cycles")
                return
            for side, row in zip(sim.sides, out.reshape(-1, 6), strict=True):
                state[side + "_arm"] = row.copy()
                arm = getattr(sim.world, side)
                arm.set_qpos(
                    np.r_[
                        np.deg2rad(row[:5] + profile[side + "_arm"][:5]),
                        arm.get_qpos()[-1],
                    ]
                )
        raise TimeoutError(task)
    finally:
        sim.env.close()


if __name__ == "__main__":
    for task in SEEDS:
        verify(task)
