"""Causal compensation for persistent errors in applied arm targets."""

import numpy as np


class JointTrim:
    """One per episode, shared by successive planners like the actuator itself.

    Estimate each joint's bias using the final issued command and the applied
    target reported after execution. Measured positions include servo lag and
    are not substitutes for applied targets. No update uses a future command.
    """

    def __init__(self, targets, arms):
        self.targets = targets
        self.bias = np.zeros((arms, 5))
        self.count = np.zeros_like(self.bias, dtype=np.int64)

    def command(self, nominal, previous):
        """Offset the proposal, respecting both absolute and slew limits."""
        cmd = np.asarray(nominal, dtype=np.float32).reshape(len(self.bias), 6).copy()
        cmd[:, :5] -= self.bias
        return np.concatenate(
            [
                self.targets.demonstration(c, p)
                for c, p in zip(cmd, previous.reshape(-1, 6), strict=True)
            ]
        )

    def observe(self, previous, issued, applied):
        """Update from a completed step. A clipped residual is a one-sided bound."""
        t = self.targets
        prev, cmd, actual = (
            np.asarray(a).reshape(len(self.bias), 6)[:, :5]
            for a in (previous, issued, applied)
        )
        # demonstration() also keeps normalized labels just inside [-1, 1].
        inset = t.span[:5] * t.epsilon * 0.5
        lo = np.maximum(prev - t.slew[:5], t.lower[:5] + inset)
        hi = np.minimum(prev + t.slew[:5], t.upper[:5] - inset)
        residual = actual - cmd
        # At an upper stop the true error may be larger, never smaller.
        # Include that bound only if the estimate is already too small.
        usable = ((actual < hi - 1e-4) | (residual > self.bias)) & (
            (actual > lo + 1e-4) | (residual < self.bias)
        )
        self.count += usable
        self.bias[usable] += (residual - self.bias)[usable] / self.count[usable]
