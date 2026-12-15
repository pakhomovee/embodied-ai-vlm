"""Seeded episode parameters shared by BC, closed-loop collection and replay."""
from contextlib import nullcontext
from functools import lru_cache

import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

from so101.simulator.lens import FRONT_MODEL

PROFILES = ("course", "legacy", "visual_dr", "sim2real", "stress")
GAIN_RANGE = {"course": 0, "legacy": .02, "visual_dr": 0, "sim2real": .06, "stress": .08}
RANGES_VERSION = 3


@lru_cache(maxsize=256)
def nominal_physics(group):
    return np.random.default_rng([group, 132]).permutation(200) < 50


def camera_effects(seed, views, profile="sim2real"):
    strength = 1.5 if profile == "stress" else 1.
    rng = np.random.default_rng([seed, 105])
    return [
        dict(exposure=rng.uniform(1-.35*strength, 1+.35*strength),
             balance=rng.uniform(1-.18*strength, 1+.18*strength, 3).tolist(),
             blur=rng.uniform(.25, 1.25*strength) if rng.random() < .5 else 0.,
             sigma=rng.uniform(0, 6*strength),
             jpeg=int(rng.integers(40 if profile == "stress" else 55, 96)) if rng.random() < .5 else 0)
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


def _lights(scene, rng, strength):
    # Approximate warm, daylight and cool tints independently of camera balance.
    kelvin = rng.uniform(2800, 8000)
    tint = [np.interp(kelvin, (2800, 6500, 8000), channel)
            for channel in ((1., 1., .87), (.68, 1., .91), (.42, 1., 1.))]
    for key, span in (("ambient_rgb", .45), ("light_rgb", .55)):
        span *= strength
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
    return dict(tint_kelvin_approx=kelvin, fill=rng.uniform(0, .5), shadow_scale=rng.uniform(1., 14.),
                spread=spread.tolist())


def configure(cfg, arms, seed, profile, visual, *, physics=None):
    """Apply extra settings to a private config copy. Never mutate cached base values."""
    strength = 1.5 if profile == "stress" else 1.
    if physics is None:
        physics = not nominal_physics(seed // 200)[seed % 200]
    physics = bool(physics and profile in ("sim2real", "stress"))
    visual = bool(visual and profile in ("visual_dr", "sim2real", "stress"))
    d = dict(seed=int(seed), profile=profile, physics=physics, cameras=[], latency=0)
    d["wrist_mount"] = "left" if profile in ("sim2real", "visual_dr", "stress") else "right"
    setup = cfg.setup
    with open_dict(cfg) if isinstance(cfg, DictConfig) else nullcontext():
        if visual:
            rng = np.random.default_rng([seed, 103])
            d["light"] = _lights(setup.scene, rng, strength)
            d["cameras"] = camera_effects(seed, len(arms)+1, profile)
            d["table"] = dict(roughness=rng.uniform(.45, 1), specular=rng.uniform(0, .35))
            d["robot"] = dict(roughness=rng.uniform(.5, 1), specular=rng.uniform(0, .30),
                              color=rng.uniform(.85, 1.15, 3).tolist())
            d["focal"] = rng.uniform(1-.05*strength, 1+.05*strength, 2).tolist()
            c = setup.cameras
            c.fx_px *= d["focal"][0]
            c.fy_px *= d["focal"][0]
            c.wrist_fovy_deg = float(np.rad2deg(2*np.arctan(
                np.tan(np.deg2rad(c.wrist_fovy_deg)/2) / d["focal"][1])))
        if physics:
            rng = np.random.default_rng([seed, 104])
            for name in ("jaw_friction", "table_friction", "cube_friction", "mass",
                         "stiffness", "damping"):
                delta = (.20 if name in ("stiffness", "damping") else .30) * strength
                d[name] = rng.uniform(1-delta, 1+delta)
            d["mount_xy_m"] = {side: (rng.uniform(-.005, .005, 2)*strength).tolist()
                               for side in ("left", "right")}
            d["jaw_bias_pct"] = {side: rng.uniform(-2*strength, 2*strength) for side in arms}
            d["joint_sigma_deg"] = rng.uniform(0, .35*strength)
            d["latency"] = int(rng.integers(0, 4 if profile == "stress" else 3))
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
    return dict(**domain, front_model=FRONT_MODEL, ranges_version=RANGES_VERSION,
                gain=a.tolist(), bias_deg=b.tolist(), camera_offsets=offsets,
                scene=plain(cfg.setup.scene), table_rgb=list(cfg.setup.layout.table_rgb),
                tape_rgb=list(cfg.setup.layout.tape_rgb), appearance=cfg.reset_profile,
                home_deg={side: list(cfg.setup.arm[side+"_home_deg"]) for side in ("left", "right")})
