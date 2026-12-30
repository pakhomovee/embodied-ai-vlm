"""Reduced diagnostics during collection. Validation uses the original scorers."""

import os
from dataclasses import replace
from functools import lru_cache

import numpy as np
from omegaconf import OmegaConf

from so101.data import domain
from so101.data.expert_bc import SIZE, episode_settings
from so101.evaluation.rollouts import composed_config, make_env
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv


class TrainingStack(StackEnv):
    def measure_tick(self):
        # No pickup latency diagnostics are consumed in training. Keep exactly
        # the grasp latch, dwell and fall conditions used for termination.
        red = self.cubes["red"]
        self.had_grasp |= self.grasp(self.contacts(red))[1]
        if self.had_grasp:
            return self._evaluate(True)
        return {}, _early_tick(self)


def _early_tick(env):
    env.stable_ticks = 0
    floor = -env.station.layout.table_thickness_m
    for cube in env.cubes.values():
        if cube.bounds()[0][2] < floor:
            return "fall"
    return None


class TrainingSort(SortEnv):
    def measure_tick(self):
        # Only skip the full scorer while a cube is outside its destination.
        # Keep carry history current for expert queries even on those ticks.
        floor = -self.station.layout.table_thickness_m
        inside = True
        for role, cube in self.cubes.items():
            low, high = cube.bounds()
            if low[2] < floor:
                return self._evaluate(True)
            inside = inside and self.in_destination(role, low, high)
        if inside:
            return self._evaluate(True)
        self.stable_ticks = 0
        for role, cube in self.cubes.items():
            contacts = list(self.contacts(cube))
            xy = cube.pose.p[:2]
            for side in self.arms:
                self._track_carry(side, role, self.grasp(contacts, side)[1], xy)
        return {}, None


class _Config(dict):
    """Resolve Hydra once per worker rather than on every physics tick."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    __setattr__ = dict.__setitem__


def _plain(item):
    if isinstance(item, dict):
        return _Config((k, _plain(v)) for k, v in item.items())
    if isinstance(item, list):
        return [_plain(v) for v in item]
    return item


@lru_cache
def _environment(task, training, station_setup):
    cls = {"sort": TrainingSort, "stack": TrainingStack}.get(task)
    if station_setup == "ta_refined" and os.getenv("SO101_CONSOLE") == "1":
        station_setup = "ta_console"
    overrides = [f"setup={station_setup}"]
    env = cls(composed_config(task, overrides)) if training and cls else make_env(task, overrides)
    return env, _plain(OmegaConf.to_container(env.config, resolve=True)), env.station


@lru_cache
def _nominal(group):
    # Each task occupies a separate aligned seed range. Stratify independent
    # nominal calibration and appearance assignments across each set of 200 resets.
    return np.stack(
        [
            np.random.default_rng([group, salt]).permutation(200) < 50
            for salt in (130, 131)
        ],
        axis=1,
    )


def setup(task, seed, *, physics=False, small=True, limit=None, training=True, profile="sim2real",
          station_setup="track1", placement=True):
    env, base, station = _environment(task, training, station_setup)
    group, index = divmod(seed, 200)
    joints, visuals = _nominal(group)[index]
    requested = profile
    if requested in domain.MIXES:
        level = domain.tier(seed, requested)
        profile = domain.WIDE.get(level, level) if requested in ("mixed_v5", "mixed_v6") else level
    if profile in domain.MOUNT_SCALE:
        joints = visuals = False
    cfg, a, b, offsets = episode_settings(base, env.arms, seed, joints, visuals, profile=profile)
    env.domain = domain.configure(cfg, env.arms, seed, profile, not visuals,
                                  physics=True if profile in domain.MOUNT_SCALE else None)
    if requested in domain.MIXES:
        env.domain.update(profile=requested, tier=level)
    if station_setup == "ta_refined" and task == "lift":
        env.domain["elbow_max_deg"] = float(min(96.82, 96.82 * a[0, 2] + b[0, 2]))
        env.domain["wrist_min_deg"] = float(max(-94.99, -94.99 * a[0, 3] + b[0, 3]))
    if "ta" in cfg.setup.arm:
        env.domain["shoulder_min_deg"] = {
            side: float(max(-100., -100. * a[i, 1] + b[i, 1]))
            for i, side in enumerate(env.arms)
        }
        env.domain["wrist_limit_deg"] = {
            side: float(min(94.99, 94.99 * a[i, 3] + b[i, 3]))
            for i, side in enumerate(env.arms)
        }
    if limit is not None:
        cfg.max_steps = limit
    env.config = cfg
    # Keep the continuation radius on the same calibrated ray as focal length varies.
    if station.cameras.front_edge_radius_px is not None:
        cfg.setup.cameras.front_edge_radius_px *= env.domain.get("focal", [1.])[0]
    # Keep the typed geometry, including the per-episode focal lengths.

    layout = replace(
        station.layout,
        table_rgb=cfg.setup.layout.table_rgb,
        tape_rgb=cfg.setup.layout.tape_rgb,
    )
    env.station = replace(
        station,
        layout=layout,
        cameras=replace(station.cameras, fx_px=cfg.setup.cameras.fx_px,
                        front_edge_radius_px=cfg.setup.cameras.get("front_edge_radius_px"),
                        fy_px=cfg.setup.cameras.fy_px, wrist_fovy_deg=cfg.setup.cameras.wrist_fovy_deg),
        objects=cfg.setup.objects,
        arm=cfg.setup.arm,
        scene=cfg.setup.scene,
    )
    if small and not physics:
        c = env.station.cameras
        sx, sy = SIZE[0] / c.width_px, SIZE[1] / c.height_px
        c.width_px, c.height_px = SIZE
        c.fx_px *= sx
        c.fy_px *= sy
        if c.front_edge_radius_px is not None:
            c.front_edge_radius_px *= sx
        c.cx_px *= sx
        c.cy_px *= sy
    env.capture_images = False
    env.physics_only = physics
    if placement and requested == "sim2real_only":
        from so101.trainer.placement import extend
        extend(env, offsets, seed)
        from so101.trainer.folded import vary_home
        vary_home(env, seed, a, b)
    return env, a, b, offsets
