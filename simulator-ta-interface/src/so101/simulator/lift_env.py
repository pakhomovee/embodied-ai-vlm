"""Playable Lift benchmark with seeded specimen, resting face, yaw and XY."""
from math import ceil, expm1, isfinite

import numpy as np

from so101.config import compose_run
from .cube_env import CubeEnv, pose_list, sample_pose
from .shampoo_cap import build_cap, cap_pose


class LiftEnv(CubeEnv):
    task = "lift"

    def __init__(self, config=None):
        super().__init__(compose_run("lift_env") if config is None else config, ("right",), "lift the cube")
        hold_s = self.config.get("hold_s", 0.0)
        if not isfinite(hold_s) or hold_s < 0:
            raise ValueError("Lift hold_s must be finite and nonnegative")
        self.required_ticks = ceil(hold_s * self.station.scene.physics_hz)
        if self.required_ticks:
            for key in ("hold_drift_m", "hold_linear_m_s", "hold_angular_rad_s"):
                threshold = self.config[key]
                if not isfinite(threshold) or threshold < 0:
                    raise ValueError(f"Invalid Lift threshold {key}")
            filter_s = self.config.get("hold_motion_filter_s", 0.1)
            if not isfinite(filter_s) or filter_s <= 0:
                raise ValueError("Lift motion filter must be positive")
            self.motion_alpha = -expm1(-1 / (filter_s * self.station.scene.physics_hz))
        self._reset_hold()

    def _reset_hold(self):
        self.hold_anchor = None
        self.hold_ticks = 0
        self.longest_hold_ticks = 0
        self.first_crossing_tick = None
        self.hold_motion = np.zeros(2)
        self.previous_cube_pose = None

    def spawn(self, seed):
        self._reset_hold()
        if "lift_object" in self.config:
            return self._spawn_cap(seed)
        return super().spawn(seed)

    def _spawn_cap(self, seed):
        self._prepare_contacts()
        cfg = self.config.lift_object
        zone = self.station.layout.right_zone
        pose_seed, visual_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(pose_seed)
        color = np.asarray(cfg.color, dtype=float)
        if self.config.reset_profile == "augmented":
            color = np.clip(color * np.random.default_rng(visual_seed).uniform(.75, 1.25, 3), 0, 1)
        elif self.config.reset_profile != "course":
            raise ValueError("Unknown Lift reset profile")
        for attempt in range(1, 17):
            pose, yaw = cap_pose(rng, zone, cfg)
            cap = build_cap(self.world.scene, cfg, pose, color)
            self.cubes["red"] = cap
            if self._settle_start(zone, 0):
                return dict(specimen=cfg.name, color=color.tolist(), size_mm=list(cfg.size_mm),
                            mass_g=cfg.mass_g, down_face="-z", yaw_rad=yaw, attempt=attempt,
                            pose=pose_list(pose), settled_pose=pose_list(cap.body.entity.pose))
            self.world.scene.remove_entity(cap.body.entity)
            self.cubes.clear()
        raise RuntimeError(f"No stable shampoo cap placement for seed {seed}")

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
        if "lift_object" in self.config:
            metrics.update(specimen=self.config.lift_object.name,
                           object_centers_m={"red": self.cubes["red"].pose.p.tolist()})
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
        drift = float(np.linalg.norm(center - self.hold_anchor)) if self.hold_anchor is not None else 0.0
        violations = []
        if not grasped:
            violations.append("grasp")
        if height < self.config.height_m:
            violations.append("height")
        if linear > self.config.hold_linear_m_s or angular > self.config.hold_angular_rad_s:
            violations.append("speed")
        if drift > self.config.hold_drift_m:
            violations.append("drift")
        interruption = violations if self.hold_anchor is not None else []
        if advance:
            if elevated and self.first_crossing_tick is None:
                self.first_crossing_tick = self.physics_ticks
            if violations:
                self.hold_anchor = None
                self.hold_ticks = 0
            elif self.hold_anchor is None:
                self.hold_anchor = center.copy()
            else:
                self.hold_ticks += 1
                self.longest_hold_ticks = max(self.longest_hold_ticks, self.hold_ticks)
        metrics.update(hold_ticks=self.hold_ticks, longest_hold_ticks=self.longest_hold_ticks,
                       required_ticks=self.required_ticks, first_crossing_tick=self.first_crossing_tick,
                       hold_anchor_m=None if self.hold_anchor is None else self.hold_anchor.tolist(),
                       hold_drift_m=drift, hold_interruptions=interruption,
                       linear_m_s=linear, angular_rad_s=angular)
        success = self.hold_ticks >= self.required_ticks
        return metrics, "fall" if fall else "success" if success else None

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        return self._evaluate(True)
