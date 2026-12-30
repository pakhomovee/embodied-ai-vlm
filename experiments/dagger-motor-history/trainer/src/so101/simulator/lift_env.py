"""Playable Lift benchmark with seeded specimen, resting face, yaw and XY."""
from math import acos, ceil, cos, degrees, expm1, isfinite, radians

import numpy as np

from so101.config import compose_run
from .cube_env import CubeEnv, pose_list, sample_pose


class LiftEnv(CubeEnv):
    task = "lift"

    def __init__(self, config=None):
        super().__init__(compose_run("lift_env") if config is None else config, ("right",), "lift the cube")
        hold_s = self.config.get("hold_s", 0.0)
        if not isfinite(hold_s) or hold_s < 0:
            raise ValueError("Lift hold_s must be finite and nonnegative")
        self.required_ticks = ceil(hold_s * self.station.scene.physics_hz)
        if self.required_ticks:
            for key in ("hold_drift_m", "hold_rotation_deg"):
                threshold = self.config[key]
                if not isfinite(threshold) or threshold < 0:
                    raise ValueError(f"Invalid Lift threshold {key}")
            if self.config.hold_rotation_deg > 180:
                raise ValueError("Lift hold_rotation_deg must be at most 180")
            self.min_alignment = cos(radians(self.config.hold_rotation_deg) / 2)
            self.max_drift = self.config.hold_drift_m
            filter_s = self.config.get("hold_motion_filter_s", 0.1)
            if not isfinite(filter_s) or filter_s <= 0:
                raise ValueError("Lift motion filter must be positive")
            self.motion_alpha = -expm1(-1 / (filter_s * self.station.scene.physics_hz))
        self._reset_hold()

    def _reset_hold(self):
        # Each surviving start stores its physics tick, center and unit quaternion.
        self._starts = np.empty((self.required_ticks + 1, 8), dtype=np.float64)
        self.hold_starts = self._starts[:0]
        self.hold_ticks = 0
        self.longest_hold_ticks = 0
        self.first_crossing_tick = None
        self.hold_motion = np.zeros(2)
        self.previous_cube_pose = None

    @property
    def hold_anchor(self):
        return self.hold_starts[0, 1:4] if len(self.hold_starts) else None

    def _advance_hold(self, center, orientation, grasped, height):
        """Keep every still-valid start so a later window can survive an earlier violation."""
        interruptions = []
        starts = self.hold_starts
        if not grasped or height < self.config.height_m:
            if len(starts):
                if not grasped:
                    interruptions.append("grasp")
                if height < self.config.height_m:
                    interruptions.append("height")
            self.hold_starts = self._starts[:0]
            self.hold_ticks = 0
            return interruptions

        if self.first_crossing_tick is None:
            self.first_crossing_tick = self.physics_ticks
        if len(starts):
            delta = starts[:, 1:4] - center
            # SAPIEN positions are float32. Allow rounding at the exact boundary.
            translated = np.einsum("ij,ij->i", delta, delta) > (self.max_drift + 1e-8)**2
            rotated = np.abs(starts[:, 4:] @ orientation) < self.min_alignment - 1e-9
            if translated[0]:
                interruptions.append("drift")
            if rotated[0]:
                interruptions.append("rotation")
            invalid = translated | rotated
            if invalid.any():
                starts = starts[~invalid]
                self._starts[:len(starts)] = starts

        row = self._starts[len(starts)]
        row[0], row[1:4], row[4:] = self.physics_ticks, center, orientation
        self.hold_starts = self._starts[:len(starts) + 1]
        self.hold_ticks = self.physics_ticks - int(self.hold_starts[0, 0])
        self.longest_hold_ticks = max(self.longest_hold_ticks, self.hold_ticks)
        return interruptions

    def spawn(self, seed):
        self._reset_hold()
        return super().spawn(seed)

    @property
    def body(self):
        return self.cubes["red"].body

    @property
    def shape(self):
        return self.cubes["red"].shape

    def bounds(self):
        return self.cubes["red"].bounds()

    def contacts(self, cube=None):
        return super().contacts(self.cubes["red"] if cube is None else cube)

    def _evaluate(self, advance):
        height = float(self.bounds()[0][2])
        jaws, grasped = self.grasp(self.contacts())
        elevated = grasped and height >= self.config.height_m
        metrics = {"cube_pose": pose_list(self.body.entity.pose), "bottom_height_m": height,
                   "contact_jaws": jaws, "grasped": grasped}
        fall = height < -self.station.layout.table_thickness_m
        if not self.required_ticks:
            return metrics, "success" if elevated else "fall" if fall else None

        pose = self.cubes["red"].pose
        center = pose.p
        # Measure actual pose changes. PhysX can report residual contact velocities
        # even when the solver leaves the cube's pose stationary.
        if advance:
            if self.previous_cube_pose is not None:
                dt = 1 / self.station.scene.physics_hz
                linear_delta = center - self.previous_cube_pose.p
                orientation = pose.q
                previous = self.previous_cube_pose.q
                if orientation @ previous < 0:
                    previous = -previous
                half_chord = min(1.0, np.linalg.norm(orientation - previous) / 2)
                angular_delta = 4 * np.arcsin(half_chord)
                # Filter speed, so reversals cannot cancel sustained motion.
                motion = np.array([np.linalg.norm(linear_delta), angular_delta]) / dt
                self.hold_motion += self.motion_alpha * (motion - self.hold_motion)
            self.previous_cube_pose = pose
        linear, angular = map(float, self.hold_motion)
        quaternion = pose.q.astype(np.float64)
        quaternion /= np.linalg.norm(quaternion)
        interruption = self._advance_hold(center, quaternion, grasped, height) if advance else []
        drift = rotation = 0.0
        if len(self.hold_starts):
            drift = float(np.linalg.norm(center - self.hold_anchor))
            alignment = abs(self.hold_starts[0, 4:] @ quaternion)
            rotation = degrees(2 * acos(min(1., alignment)))
        metrics.update(hold_ticks=self.hold_ticks, longest_hold_ticks=self.longest_hold_ticks,
                       required_ticks=self.required_ticks, first_crossing_tick=self.first_crossing_tick,
                       hold_anchor_m=None if self.hold_anchor is None else self.hold_anchor.tolist(),
                       hold_drift_m=drift, hold_rotation_deg=rotation, hold_interruptions=interruption,
                       linear_m_s=linear, angular_rad_s=angular)
        success = self.hold_ticks >= self.required_ticks
        return metrics, "fall" if fall else "success" if success else None

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        return self._evaluate(True)
