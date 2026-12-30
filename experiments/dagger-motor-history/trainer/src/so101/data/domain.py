"""Seeded episode parameters shared by BC, closed-loop collection and replay."""
from contextlib import nullcontext
from functools import lru_cache

import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

from so101.simulator.lens import FRONT_MODEL

WIDE = {"aggressive": "aggressive_v5", "extreme": "extreme_v5", "severe": "severe_v6"}
MIXES = {"mixed": (6, 14, 16, 4), "mixed_v5": (4, 8, 20, 8), "mixed_v6": (4, 8, 16, 8, 4)}
MIX_VERSIONS = {"mixed": 4, "mixed_v5": 5, "mixed_v6": 6}
# Retain the original refined sampler, fixing every native tier to moderate.
MIXES["sim2real_only"] = (0, 40, 0, 0, 0)
MIX_VERSIONS["sim2real_only"] = 6
TIERS = ("course", "sim2real", "aggressive", "extreme", "severe")
PROFILES = ("course", "legacy", "visual_dr", "sim2real", "stress", "aggressive", "extreme")
GAIN_RANGE = {"course": 0, "legacy": .02, "visual_dr": 0, "sim2real": .06, "stress": .08,
              "aggressive": .10, "extreme": .14, "aggressive_v5": .12, "extreme_v5": .14}
STRENGTH = {"stress": 1.5, "aggressive": 1.6, "extreme": 2., "aggressive_v5": 1.95, "extreme_v5": 2.35}
MOUNT_SCALE = {"aggressive": 1.5, "extreme": 2., "aggressive_v5": 1.85, "extreme_v5": 2.35}
LATENCY_MAX = {"stress": 3, "aggressive": 4, "extreme": 5, "aggressive_v5": 5, "extreme_v5": 5}
GAIN_RANGE["severe_v6"] = .14
STRENGTH["severe_v6"] = MOUNT_SCALE["severe_v6"] = 2.75
LATENCY_MAX["severe_v6"] = 5


@lru_cache(maxsize=256)
def tiers(group, mix="mixed"):
    """Stratify every 40 seeds, independent of worker order and student outcomes."""
    names = [name for name, count in zip(TIERS, MIXES[mix]) for _ in range(count)]
    return tuple(np.random.default_rng([group, 711]).permutation(names).tolist())


def tier(seed, mix="mixed"):
    return tiers(seed // 40, mix)[seed % 40]


RANGES_VERSION = 3


@lru_cache(maxsize=256)
def nominal_physics(group):
    return np.random.default_rng([group, 132]).permutation(200) < 50


def camera_effects(seed, views, profile="sim2real"):
    strength = STRENGTH.get(profile, 1.)
    rng = np.random.default_rng([seed, 105])
    return [
        dict(exposure=rng.uniform(1-.35*strength, 1+.35*strength),
             balance=rng.uniform(1-.18*strength, 1+.18*strength, 3).tolist(),
             blur=rng.uniform(.25, 1.25*strength) if rng.random() < .5 else 0.,
             sigma=rng.uniform(0, 6*strength),
             jpeg=int(rng.integers({"stress": 40, "aggressive": 35, "extreme": 25, "aggressive_v5": 30, "extreme_v5": 20, "severe_v6": 12}.get(profile, 55), 96)) if rng.random() < .5 else 0)
        for _ in range(views)
    ]


@lru_cache(maxsize=128)
def _exposure_lut(balance, exposure):
    """All possible uint8 inputs, with exactly the same per-channel highlight rolloff."""
    gain = np.array(balance, np.float32) * exposure
    levels = np.arange(256, dtype=np.float32).reshape(256, 1, 1)
    table = levels * gain
    if gain.max() > 1:
        table /= 1 + np.maximum(gain - 1, 0) * (levels / 255)
    return table


def corrupt(images, effects, seed, step):
    """Operate at model resolution, with independent sensor noise per view and frame."""
    if not effects:
        return images
    rng = np.random.default_rng([int(seed), 106, int(step)])
    out = np.empty_like(images)
    for i, (im, p) in enumerate(zip(images, effects, strict=True)):
        if p["blur"]:
            im = cv2.GaussianBlur(im, (0, 0), p["blur"])
        x = cv2.LUT(im, _exposure_lut(tuple(p["balance"]), p["exposure"]))
        x += rng.standard_normal(im.shape, dtype=np.float32) * p["sigma"]
        im = np.clip(np.rint(x), 0, 255).astype(np.uint8)
        if p["jpeg"]:
            ok, buf = cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
            if not ok:
                raise RuntimeError("Camera compression failed")
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        out[i] = im
    return out


def sensor_noise(domain, step, shape):
    sigma = domain.get("joint_sigma_deg", 0.)
    if not sigma:
        return np.zeros(shape, np.float32)
    rng = np.random.default_rng([domain["seed"], 107, int(step)])
    return rng.normal(0, sigma, shape).astype(np.float32)


def _lights(scene, rng, strength, *, wide=False):
    # Approximate warm, daylight and cool tints independently of camera balance.
    kelvin = rng.uniform(2450, 9000) if wide else rng.uniform(2800, 8000)
    tint = [np.interp(kelvin, (2800, 6500, 8000), channel)
            for channel in ((1., 1., .87), (.68, 1., .91), (.42, 1., 1.))]
    if wide:
        tint = [np.interp(kelvin, (2450, 2800, 6500, 8000, 9000), channel)
                for channel in ((1., 1., 1., .87, .80), (.60, .68, 1., .91, .86),
                                (.32, .42, 1., 1., 1.))]
    for key, span in (("ambient_rgb", .45), ("light_rgb", .55)):
        span = min(.95, span * strength)
        scene[key] = (np.array(scene[key]) * rng.uniform(1-span, 1+span) * tint).tolist()
    v = np.array(scene.light_direction, float)
    v /= np.linalg.norm(v)
    axis = np.cross(v, rng.standard_normal(3))
    axis /= np.linalg.norm(axis)
    # Keep the key light above the table even at the stress limit.
    angle = np.deg2rad(rng.uniform(0, min(45*strength, 50)))
    scene.light_direction = (cv2.Rodrigues(axis * angle)[0] @ v).tolist()
    # Unshadowed fill controls contrast. Map scale varies edge filtering.
    spread = rng.uniform(-.2, .2, 3)
    spread[2] = min(spread[2], -scene.light_direction[2] - .01)
    fill_max = .8 if strength > 2.35 else (.60 if wide else .5)
    return dict(tint_kelvin_approx=kelvin, fill=rng.uniform(0, fill_max), shadow_scale=rng.uniform(1., 14.),
                spread=spread.tolist())


def configure(cfg, arms, seed, profile, visual, *, physics=None):
    """Apply extra settings to a private config copy. Never mutate cached base values."""
    strength = STRENGTH.get(profile, 1.)
    if physics is None:
        physics = not nominal_physics(seed // 200)[seed % 200]
    physics = bool(physics and profile in ("sim2real", "stress", *MOUNT_SCALE))
    visual = bool(visual and profile in ("visual_dr", "sim2real", "stress", *MOUNT_SCALE))
    d = dict(seed=int(seed), profile=profile, physics=physics, cameras=[], latency=0)
    calibrated = "ta" in cfg.setup.arm
    d["wrist_mount"] = "left" if calibrated or profile in ("sim2real", "visual_dr", "stress") else "right"
    if calibrated:
        d["setup"] = cfg.setup.get("profile", "ta_fixed" if "front_poses" in cfg.setup else "ta")
    setup = cfg.setup
    with open_dict(cfg) if isinstance(cfg, DictConfig) else nullcontext():
        if visual:
            rng = np.random.default_rng([seed, 103])
            d["light"] = _lights(setup.scene, rng, strength, wide=profile in WIDE.values())
            d["cameras"] = camera_effects(seed, len(arms)+1, profile)
            d["table"] = dict(roughness=rng.uniform(.45, 1), specular=rng.uniform(0, .35))
            d["robot"] = dict(roughness=rng.uniform(.5, 1), specular=rng.uniform(0, .30),
                              color=(1 + rng.uniform(-.15, .15, 3) * strength).tolist()
                              if profile in MOUNT_SCALE else rng.uniform(.85, 1.15, 3).tolist())
            d["focal"] = rng.uniform(1-.05*strength, 1+.05*strength, 2).tolist()
            for lens in setup.arm.get("ta", {}).values():
                if "wrist_focal_px" in lens:
                    lens["wrist_focal_px"] *= d["focal"][1]
            c = setup.cameras
            c.fx_px *= d["focal"][0]
            c.fy_px *= d["focal"][0]
            c.wrist_fovy_deg = float(np.rad2deg(2*np.arctan(
                np.tan(np.deg2rad(c.wrist_fovy_deg)/2) / d["focal"][1])))
        if physics:
            # Keep extreme mechanics in the tested envelope. Optics can go
            # further without making the teacher unable to finish a task.
            strength = min(strength, 2.)
            rng = np.random.default_rng([seed, 104])
            for name in ("jaw_friction", "table_friction", "cube_friction", "mass",
                         "stiffness", "damping"):
                delta = (.20 if name in ("stiffness", "damping") else .30) * strength
                d[name] = rng.uniform(1-delta, 1+delta)
            if profile in MOUNT_SCALE and "hold_s" in cfg:
                # High-bandwidth drives transmit the full 30 Hz disturbance.
                # Keep the randomized Lift arm within the verified servo envelope.
                d["damping"] = max(d["damping"], d["stiffness"] / 1.10)
            d["mount_xy_m"] = {side: (rng.uniform(-.005, .005, 2)*strength).tolist()
                               for side in ("left", "right")}
            d["jaw_bias_pct"] = {side: rng.uniform(-2*strength, 2*strength) for side in arms}
            d["joint_sigma_deg"] = rng.uniform(0, .35*strength)
            d["latency"] = int(rng.integers(0, 1 + LATENCY_MAX.get(profile, 2)))
            for prop in ("static_friction", "dynamic_friction"):
                setup.arm.jaw_material[prop] *= d["jaw_friction"]
                setup.objects["primitive_"+prop] *= d["cube_friction"]
            for prop in ("stiffness", "damping"):
                setup.arm[prop] *= d[prop]
                setup.arm.gripper_drive[prop] *= d[prop]
            setup.objects["density"] = 1000*d["mass"]
        setup.arm["domain"] = d
    return d


def manifest(cfg, domain, a, b, offsets):
    def plain(item):
        return OmegaConf.to_container(item, resolve=True) if isinstance(item, DictConfig) else item
    model = "console-70b41d3" if cfg.setup.cameras.get("front_edge_radius_px") else FRONT_MODEL
    version = 4 if domain["profile"] in (*MOUNT_SCALE, "mixed") else RANGES_VERSION
    if domain["profile"] in ("mixed_v5", *WIDE.values()):
        version = 5
    if domain["profile"] in ("mixed_v6", "severe_v6", "sim2real_only"):
        version = 6
    return dict(**domain, front_model=model, ranges_version=version,
                gain=a.tolist(), bias_deg=b.tolist(), camera_offsets=offsets,
                scene=plain(cfg.setup.scene), table_rgb=list(cfg.setup.layout.table_rgb),
                tape_rgb=list(cfg.setup.layout.tape_rgb), appearance=cfg.reset_profile,
                home_deg={side: list(cfg.setup.arm[side+"_home_deg"]) for side in ("left", "right")})
