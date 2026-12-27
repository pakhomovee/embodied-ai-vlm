"""Command history and physical drive settings for the TA tracking profile.

Only follower commands and the reset reading enter the feature calculation.
The model's output is a setpoint. Observation and scoring use the articulation.
"""

import numpy as np

# The delayed changes drive a bank of play operators. Each remembers a direction
# reversal until the target takes up its clearance. Units are follower degrees.
_CLEARANCES = np.array([0.45, 1.1, 2.5, 5.0, 9.0])[:, None]
# These are the simulated travel extensions from the paired-arm study. The
# original encoder zeros, camera calibration and all contact shapes stay fixed.
_TRAVEL = {"shoulder_lift": (0, -4.5), "wrist_flex": (1, 8.0)}


class TrackingHistory:
    """State for one single- or dual-arm stream, in named follower order."""

    def __init__(self, initial):
        self.play = np.zeros((len(initial), len(_CLEARANCES), 5))
        self.jaw = initial[:, 5].copy()

    def advance(self, history, label):
        """Return 90 causal inputs per arm and the delayed jaw setpoint.

        History ends with the current request. Its first eight entries are
        initially filled with the reset reading. No simulated or recorded
        measurement after reset is needed to predict the next setpoint.
        """
        anchor = history[:, -4]
        changes = np.diff(history, axis=1)[:, ::-1]
        self.play = np.clip(
            self.play - changes[:, 3, None, :5], -_CLEARANCES, _CLEARANCES
        )
        # Orientation of the three pitch axes and smooth features of the
        # folded pose. All features go to the same network for every command.
        pitch = np.deg2rad(anchor[:, 1:4]).cumsum(axis=1)
        features = np.concatenate(
            [
                anchor / 60,
                label,
                changes.reshape(len(anchor), -1) / 3,
                (self.play / _CLEARANCES).reshape(len(anchor), -1),
                np.sin(pitch),
                np.cos(pitch),
                np.clip((anchor[:, 1:2] + 100) / 6, -1, 1),
                np.clip((anchor[:, 2:3] - 85) / 6, -1, 1),
            ],
            axis=1,
        )
        # One command of delay and a 0.7 percentage point play radius.
        # A closed jaw still stops on contact through its own force-limited drive.
        target = history[:, -2, 5]
        self.jaw = np.clip(self.jaw, target - 0.7, target + 0.7)
        return features, self.jaw


def configure_tracking(drives):
    """Configure freshly reset articulations only. Never rewrite a link pose."""
    for d in drives:
        if d.names != [
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ]:
            raise ValueError("Tracking requires the calibrated SO-101 joint order")
    for d in drives:
        d.arm.set_solver_position_iterations(16)
        for i, joint in enumerate(d.joints[:5]):
            if joint.name in _TRAVEL:
                bound, extra_deg = _TRAVEL[joint.name]
                limits = joint.get_limits().copy()
                limits[0, bound] += np.deg2rad(extra_deg)
                joint.set_limits(limits)
                d.limits[i, bound] += extra_deg
            # Effective reflected inertia reduces the coupling of the wrist
            # drive and fingers in the contact solver. Keep the force ceiling.
            joint.set_drive_properties(200.0, 4.0, force_limit=joint.force_limit)
            joint.set_armature([0.005])
        jaw = d.joints[5]
        jaw.set_drive_properties(
            jaw.stiffness, jaw.damping * 0.72, force_limit=jaw.force_limit
        )


def compensate_arm(drive):
    """Cancel the simulated arm's passive load, leaving contact forces intact."""
    bias = drive.arm.compute_passive_force()
    force = np.zeros_like(bias)
    active = drive.indices[:5]
    force[active] = bias[active]
    drive.arm.set_qf(force)
