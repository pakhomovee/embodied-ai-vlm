"""Shared control clock and Gym-style episode lifecycle."""
import sys
from contextlib import chdir, nullcontext
from pathlib import Path

import numpy as np

from so101.actuator.joints import JointDrive

from .setup import station_from
from .station import TabletopScene
from .timing import CameraBuffer, schedule_for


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
        self.camera_buffer = None
        self._last_metrics = {}
        self.world = None
        self.drives = {}
        self.capture_images = True
        self.done = True

    def close(self):
        self.done = True
        self._physical_driver = None
        self.drives.clear()
        self.camera_buffer = None
        self._last_metrics = {}
        self.world = None

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("Use the environment configuration for reset overrides")
        self.close()
        seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        schedule = schedule_for(self.config, self.task, seed)
        if schedule is not None and not self.capture_images:
            raise ValueError("Timed observations require capture_images")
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
        info = {"seed": seed, "spawn": manifest}
        if schedule is not None:
            self.camera_buffer = CameraBuffer(schedule, self.station.scene.physics_hz,
                                              self.config.camera_timing.exposure_lead_ms)
            self.camera_buffer.capture(0, self._capture_views)
            self.camera_buffer.select(0)
            info["camera_timing"] = self.camera_buffer.metadata()
        return self.observe(), info

    def _capture_views(self, views):
        return self.world.images(dual_arm=len(self.arms) == 2, views=views)

    def _images(self):
        if self.camera_buffer is not None:
            return self.camera_buffer.images()
        return self.world.images(dual_arm=len(self.arms) == 2)

    def observe(self):
        images = self._images() if self.capture_images else {}
        return {"prompt": self.prompt, "images": images,
                "state": {side + "_arm": drive.read() for side, drive in self.drives.items()}}

    def inspect_images(self, **kwargs):
        """Inspect the same native acquisition at three stages without stepping."""
        from .image_stages import image_stages

        return image_stages(self._images(), **kwargs)

    def measure_tick(self):
        return self.measure()

    def step(self, action, *, observe_tick=None):
        if self.done:
            raise RuntimeError("Call reset before stepping a finished or new environment")
        if getattr(self, "_physical_station", None) is not None:
            if self._physical_driver is None:
                from .motor_driver import SimDriver

                self._physical_driver = SimDriver(self, profile="physical")
            return self._physical_driver.step(action, observe_tick=observe_tick)
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6 * len(self.arms),) or not np.isfinite(action).all():
            raise ValueError(f"Expected {6 * len(self.arms)} finite targets")
        buffer = self.camera_buffer
        if buffer is None:
            send_ticks = [self.physics_ticks] * len(self.drives)
            end_tick = self.physics_ticks + self.substeps
        else:
            send_ticks = buffer.send_ticks[self.steps]
            end_tick = int(buffer.measure_ticks[self.steps + 1])
        commands = list(zip(send_ticks, self.drives.values(), action.reshape(-1, 6), strict=True))
        applied = []
        self.steps += 1
        hold_interruptions = set()
        reason = None
        # A sub-tick pair of input polls shares one state. Never count that
        # state twice toward dwell, grasp, reward or contact events.
        metrics = {}
        if end_tick == self.physics_ticks:
            metrics = self._last_metrics.copy()
        while True:
            while commands and commands[0][0] <= self.physics_ticks:
                _, drive, row = commands.pop(0)
                applied.append(drive.apply(row))
            if self.physics_ticks == end_tick:
                break
            self.world.scene.step()
            self.physics_ticks += 1
            if buffer is not None:
                buffer.capture(self.physics_ticks, self._capture_views)
            metrics, reason = self.measure_tick()
            if observe_tick is not None:
                observe_tick(metrics, self.physics_ticks)
            hold_interruptions.update(metrics.get("hold_interruptions", ()))
            if reason:
                break
        if buffer is not None:
            # Keep a complete replayable target vector if termination preempts a write.
            for _, drive, row in commands:
                applied.append(np.clip(row, *drive.limits.T).astype(np.float32))
            self._last_metrics = metrics.copy()
            if self.physics_ticks == end_tick:
                buffer.select(self.steps)
        if hold_interruptions:
            metrics["hold_interruptions"] = sorted(hold_interruptions)
        terminated = bool(reason)
        exhausted = buffer is not None and self.steps == len(buffer.schedule.clock)-1
        truncated = not terminated and (exhausted or self.steps >= self.config.max_steps)
        self.done = terminated or truncated
        info = {**metrics, "applied_action": np.concatenate(applied).tolist() if applied else [],
                "physics_ticks": self.physics_ticks,
                "reason": "timeout" if truncated else reason, "step": self.steps}
        if buffer is not None:
            info["camera_timing"] = buffer.metadata()
            info["scheduled_send_ticks"] = send_ticks.tolist()
            info["writes_completed"] = len(self.drives) - len(commands)
            if exhausted and truncated:
                info["reason"] = "timing_exhausted"
        return self.observe(), float(reason == "success"), terminated, truncated, info
