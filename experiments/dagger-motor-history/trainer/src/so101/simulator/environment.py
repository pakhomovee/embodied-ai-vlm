"""Shared control clock and Gym-style episode lifecycle."""
from contextlib import chdir, nullcontext
from pathlib import Path
import sys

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
        self.physics_only = False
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
                                       physics_only=self.physics_only)
        self.drives = {side: JointDrive(getattr(self.world, side), self.station.arm, side=side) for side in self.arms}
        domain = self.station.arm.get("domain", {})
        for side, drive in self.drives.items():
            drive.feedback_bias = domain.get("jaw_bias_pct", {}).get(side, 0.)
        manifest = self.spawn(seed)
        self.pending_targets = None
        latency = domain.get("latency", 0)
        if latency:
            initial = np.concatenate([
                np.clip(d.read(), *d.limits.T).astype(np.float32) for d in self.drives.values()
            ])
            self.pending_targets = np.repeat(initial[None], latency, axis=0)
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
        # The console acknowledges the clipped command immediately. The motor may
        # execute an earlier one. Branch labels always describe the new command.
        queued = self.pending_targets
        if queued is not None:
            acknowledged = np.concatenate([
                np.clip(row, *drive.limits.T).astype(np.float32)
                for drive, row in zip(self.drives.values(), action.reshape(-1, 6), strict=True)
            ])
            action = queued[0].copy()
            queued[:-1] = queued[1:]
            queued[-1] = acknowledged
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
        if queued is not None:
            info["executed_action"] = info["applied_action"]
            info["applied_action"] = acknowledged.tolist()
        return self.observe(), float(reason == "success"), terminated, truncated, info
