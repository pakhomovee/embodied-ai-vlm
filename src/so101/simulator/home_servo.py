"""Causal motor references for Home Copy, evaluated before each PhysX tick."""

import numpy as np


class HomeServo:
    """Approximate effective drive response in encoder units, including stiction.

    A delayed, filtered command moves a reference inside the servo. Its
    breakaway threshold depends on load and command speed. Only drive
    targets are written. Contacts can still stall the actual joints.
    """

    def __init__(self, sim, params):
        if sim.hz != 240:
            raise ValueError("Home servo coefficients require 240 Hz")
        self.arm = sim.arm
        self.bounded_slip = sim.cfg.get("bounded_slip", False)
        self.encoder_ranges = sim.cfg.get("encoder_ranges")
        self.k = np.asarray(params["stiffness"])
        self.zero = sim.zero
        self.scale = sim.scale
        self.lower, self.upper = sim.bounds.T
        self.p = {k: np.asarray(v) for k, v in params.items()}
        if any(a.shape != (6,) or not np.isfinite(a).all() for a in self.p.values()):
            raise ValueError("Expected six finite coefficients per servo parameter")
        if (
            np.any(self.k <= 0)
            or np.any(self.p["delay_ticks"] < 0)
            or np.any(self.p["sliding_rate"] <= 0)
        ):
            raise ValueError("Invalid stiffness, command delay or sliding rate")
        self.arm.set_solver_position_iterations(16)
        for i, joint in enumerate(sim.joints):
            joint.set_drive_properties(
                self.k[i],
                params["damping"][i],
                force_limit=params["torque_limit_nm"][i],
            )
            joint.set_armature([params["inertia"][i]])
            joint.set_friction(0.0)
        delay = self.p["delay_ticks"]
        self.whole = delay.astype(int)
        self.fraction = delay - self.whole
        self.channels = np.arange(6)
        self.history = np.empty((2 + max(self.whole), 6))

    @staticmethod
    def encoder_targets(action, ranges):
        """Emulate the home follower's integer goal positions, in public units.

        The bus truncates the *absolute* goal tick. The first five servos use
        degrees about the calibrated midpoint. The jaw uses its full calibrated
        interval for 0–100%. Call before converting to radians, since rounding
        across an integer boundary can change a target by a full tick.
        """
        q = np.array(action, dtype=float, copy=True)
        if q.ndim < 1 or q.shape[-1] != 6 or not np.isfinite(q).all():
            raise ValueError("Expected five finite angles and one jaw percentage")
        limits = np.asarray(ranges, dtype=float)
        if limits.shape != (6, 2) or not np.isfinite(limits).all():
            raise ValueError("Expected six encoder intervals")
        low, high = limits.T
        if np.any(low >= high) or np.any(low < 0) or np.any(high > 4095):
            raise ValueError("Invalid 12-bit encoder interval")
        mid = (low[:5] + high[:5]) / 2
        tick = np.trunc(q[..., :5] * 4095 / 360 + mid)
        q[..., :5] = (tick - mid) * 360 / 4095
        span = high[5] - low[5]
        jaw = np.trunc(np.clip(q[..., 5], 0, 100) / 100 * span + low[5])
        q[..., 5] = (jaw - low[5]) * 100 / span
        return q

    def reset(self, angles):
        q = (angles - self.zero) / self.scale
        self.request = q.copy()
        self.history[:] = q
        self.position = q.copy()
        self.command = q.copy()
        self.speed = np.zeros(6)

    def send(self, angles):
        self.request = (angles - self.zero) / self.scale

    def advance(self):
        p = self.p
        self.history[:-1] = self.history[1:].copy()
        self.history[-1] = self.request
        now = self.history[-1 - self.whole, self.channels]
        prev = self.history[-2 - self.whole, self.channels]
        goal = now + self.fraction * (prev - now)
        change = (goal - self.command) * p["command_gain"]
        self.command += change
        gravity = self.arm.compute_passive_force(True, False)[:6].astype(float)
        if self.bounded_slip:
            slip = np.minimum(1.0, abs(change) / p["sliding_rate"])
        else:
            slip = abs(change) / (abs(change) + p["sliding_rate"])
        flex = gravity * p["compliance"] + p["neighbor"] * np.roll(gravity, -1)
        width = (p["breakaway"] + p["load_friction"] * abs(gravity)) * (
            1 - p["sliding_fraction"] * slip
        )
        error = (
            self.command
            + p["bias"]
            - flex * (1 + p["sliding_load"] * slip)
            - self.position
        )
        error += p["momentum"] * self.speed
        self.speed = (error - np.clip(error, -width, width)) * p["rotor_gain"]
        self.position += self.speed
        # Cancel nominal unloaded drive sag. The empirical flex term above
        # describes the remaining load dependence in the real encoders.
        reference = self.position * self.scale + self.zero + gravity / self.k
        return np.clip(reference, self.lower, self.upper)
