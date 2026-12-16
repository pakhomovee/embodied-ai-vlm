"""Shared control clock and Gym-style episode lifecycle."""
import sys
from contextlib import chdir, nullcontext
from pathlib import Path

import numpy as np

from so101.actuator.joints import JointDrive

from .setup import station_from
from .station import TabletopScene


class TabletopEnv:
    """Tasks supply spawn and measure. Arm order is also the action-vector order."""

    def __init__(self, config, arms, prompt):
        self.config = config
        self.station = station_from(config.setup)
        self.arms = arms
        self.prompt = prompt
        if config.control_hz <= 0 or config.max_steps < 1:
            raise ValueError("Control rate and episode length must be positive")
        self.substeps, remainder = divmod(self.station.scene.physics_hz, config.control_hz)
        if remainder or self.substeps < 1 or not isinstance(self.substeps, int):
            raise ValueError("Require positive integer control periods and episode length")
        self.world = None
        self.drives = {}
        self.capture_images = True
        self.done = True

    def close(self):
        self.done = True
        self.drives.clear()
        self.world = None

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("Use the environment configuration for reset overrides")
        self.close()
        seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        # On macOS, creating the first SAPIEN scene can switch the process
        # directory to Python.app/Contents/Resources. Keep run paths stable.
        with chdir(Path.cwd()) if sys.platform == "darwin" else nullcontext():
            self.world = TabletopScene(self.station, self.config.arm_settle_steps,
                                       split_fixed_jaw=self.config.get("lift_object", {}).get("split_fixed_jaw", False))
        self.drives = {side: JointDrive(getattr(self.world, side), self.station.arm, side=side)
                       for side in self.arms}
        manifest = self.spawn(seed)
        self.steps = 0
        self.physics_ticks = 0
        self.done = False
        return self.observe(), {"seed": seed, "spawn": manifest}

    def observe(self):
        images = self.world.images(dual_arm=len(self.arms) == 2) if self.capture_images else {}
        return {"prompt": self.prompt, "images": images,
                "state": {side + "_arm": drive.read() for side, drive in self.drives.items()}}

    def measure_tick(self):
        return self.measure()

    def step(self, action, *, observe_tick=None):
        if self.done:
            raise RuntimeError("Call reset before stepping a finished or new environment")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6 * len(self.arms),) or not np.isfinite(action).all():
            raise ValueError(f"Expected {6 * len(self.arms)} finite targets")
        applied = [drive.apply(row) for drive, row in zip(self.drives.values(), action.reshape(-1, 6), strict=True)]
        self.steps += 1
        hold_interruptions = set()
        for _ in range(self.substeps):
            self.world.scene.step()
            self.physics_ticks += 1
            metrics, reason = self.measure_tick()
            if observe_tick is not None:
                observe_tick(metrics, self.physics_ticks)
            hold_interruptions.update(metrics.get("hold_interruptions", ()))
            if reason:
                break
        if hold_interruptions:
            metrics["hold_interruptions"] = sorted(hold_interruptions)
        terminated = bool(reason)
        truncated = not terminated and self.steps >= self.config.max_steps
        self.done = terminated or truncated
        info = {**metrics, "applied_action": np.concatenate(applied).tolist(),
                "physics_ticks": self.physics_ticks,
                "reason": "timeout" if truncated else reason, "step": self.steps}
        return self.observe(), float(reason == "success"), terminated, truncated, info
