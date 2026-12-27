"""One 30 Hz command clock for the optional TA follower drives.

The analytic servo and the benchmark can run without PyTorch. The legacy models
load their policy dependency only when the corresponding profile is selected.
"""

import numpy as np

from .motor_tracking import compensate_arm, configure_tracking

PROFILES = ("response", "tracking", "physical")


class SimDriver:
    """Step a freshly reset TA environment at 30 Hz with eight physics ticks.

    For the physics-only drive call motor_physics.prepare_station(env) before
    reset and select profile="physical" here. "response" and "tracking"
    retain the two earlier learned-drive experiments.
    """

    def __init__(self, env, *, profile="response"):
        if profile not in PROFILES:
            raise ValueError(f"Expected a motor profile in {PROFILES}")
        if env.done or env.steps or env.physics_ticks:
            raise RuntimeError("Create SimDriver after reset and before the first step")
        if (
            env.config.control_hz != 30
            or env.station.scene.physics_hz != 240
            or env.substeps != 8
            or env.camera_buffer is not None
        ):
            raise ValueError(
                "Motor response requires synchronous 30 Hz control and 240 Hz physics"
            )
        if "ta" not in env.station.arm or env.arms not in (
            ("right",),
            ("left", "right"),
        ):
            raise ValueError(
                "Motor response requires TA calibration and right or left/right arms"
            )
        self.env = env
        self.world = env.world
        self.step_count = 0
        self.drives = [env.drives[side] for side in env.arms]
        if getattr(self.world, "_motor_profile", None) is not None:
            raise RuntimeError("Use one motor driver per environment reset")
        if (
            profile != "physical"
            and getattr(env, "_physical_station", None) is not None
        ):
            raise ValueError("Use profile='physical' on a prepared physical station")
        self.profile = profile
        if profile != "response" and env.station.arm.get("simulation_travel_deg"):
            raise ValueError(
                "Use the standard TA joint travel with the calibrated profiles"
            )
        self.phase = 0.0
        if profile == "physical":
            from .motor_physics import ServoBank

            self.servo = ServoBank(env)
            self.phase = self.servo.phase
        else:
            from .motor_response import _CausalActuator

            self.servo = _CausalActuator(
                np.stack([d.read() for d in self.drives]),
                tracking=profile == "tracking",
            )
            if profile == "tracking":
                configure_tracking(self.drives)
        self.world._motor_profile = profile
        if profile == "physical":
            env._physical_driver = self
        self.start = (
            self.servo.start
            if profile == "physical"
            else np.stack([d.arm.qpos[d.indices] for d in self.drives])
        )

    def step(self, action, *, observe_tick=None):
        """Take flat absolute targets in degrees and jaw percent, left arm first."""
        e = self.env
        if e.done or e.world is not self.world or e.steps != self.step_count:
            raise RuntimeError("Reset and use a fresh SimDriver for the whole episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6 * len(self.drives),) or not np.isfinite(action).all():
            raise ValueError(f"Expected {6 * len(self.drives)} finite targets")
        action = action.reshape(-1, 6)
        result = self.servo.predict(action)
        end = np.stack(
            [
                d.model_angles(q).astype(self.start.dtype)
                for d, q in zip(self.drives, result, strict=True)
            ]
        )
        delta = end - self.start
        velocity = delta * (e.station.scene.physics_hz / e.substeps)
        velocity[:, 5] = 0.0
        for i, d in enumerate(self.drives):
            result[i, 5] = np.clip(result[i, 5], *d.limits[5])

        e.steps += 1
        self.step_count += 1
        hold_interruptions = set()
        # The phase is measured in solver ticks within this command. Only
        # the current request and the previous target enter interpolation.
        for t in range(e.substeps):
            targets = self.start + delta * ((t + self.phase) / e.substeps)
            for i, d in enumerate(self.drives):
                if self.profile == "physical":
                    targets[i, 5] = end[i, 5]
                else:
                    targets[i, 5] = (
                        d.gripper_min
                        + (d.gripper_max - d.gripper_min) * result[i, 5] / 100
                    )
                if self.profile == "tracking":
                    compensate_arm(d)
                for joint, target, vel in zip(
                    d.joints, targets[i], velocity[i], strict=True
                ):
                    joint.set_drive_target(target)
                    joint.set_drive_velocity_target(vel)
            e.world.scene.step()
            e.physics_ticks += 1
            metrics, reason = e.measure_tick()
            if observe_tick is not None:
                observe_tick(metrics, e.physics_ticks)
            hold_interruptions.update(metrics.get("hold_interruptions", ()))
            if reason:
                break
        self.start = end
        terminal = bool(reason)
        truncated = not terminal and e.steps >= e.config.max_steps
        e.done = terminal or truncated
        info = {
            **metrics,
            "applied_action": result.reshape(-1).tolist(),
            "reason": "timeout" if truncated else reason,
            "step": e.steps,
            "physics_ticks": e.physics_ticks,
        }
        if hold_interruptions:
            info["hold_interruptions"] = sorted(hold_interruptions)
        return e.observe(), float(reason == "success"), terminal, truncated, info
