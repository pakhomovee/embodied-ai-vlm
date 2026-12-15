"""Seeded episode parameters shared by BC, closed-loop collection and replay."""
from contextlib import nullcontext
from functools import lru_cache

import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

PROFILES = ("course", "legacy", "visual_dr", "sim2real", "stress")
GAIN_RANGE = {"course": 0, "legacy": .02, "visual_dr": 0, "sim2real": .04, "stress": .05}


@lru_cache(maxsize=256)
def nominal_physics(group):
    return np.random.default_rng([group, 132]).permutation(200) < 50


def camera_effects(seed, views, strength=1.):
    rng = np.random.default_rng([seed, 105])
    return [
        dict(exposure=rng.uniform(1-.2*strength, 1+.2*strength),
             balance=rng.uniform(1-.1*strength, 1+.1*strength, 3).tolist(),
             blur=rng.uniform(.35, .8)*strength if rng.random() < .5 else 0.,
             sigma=rng.uniform(0, 3)*strength,
             jpeg=int(rng.integers(70 if strength == 1 else 55, 96)) if rng.random() < .5 else 0)
        for _ in range(views)
    ]


def corrupt(images, effects, seed, step):
    """Operate at model resolution, with independent sensor noise per view and frame."""
    if not effects:
        return images
    rng = np.random.default_rng([int(seed), 106, int(step)])
    out = np.empty_like(images)
    for i, (im, p) in enumerate(zip(images, effects, strict=True)):
        gain = np.array(p["balance"], np.float32) * p["exposure"]
        if p["blur"]:
            im = cv2.GaussianBlur(im, (5, 5), p["blur"])
        x = im * gain + rng.standard_normal(im.shape, dtype=np.float32) * p["sigma"]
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
    # Warm-to-daylight tint, normalized at daylight. Independent of camera balance.
    kelvin = rng.uniform(3500, 6500)
    tint = np.array([1., .76, .55]) + (kelvin-3500)/3000 * np.array([0., .24, .45])
    for key, span in (("ambient_rgb", .30), ("light_rgb", .40)):
        span *= strength
        scene[key] = (np.array(scene[key]) * rng.uniform(1-span, 1+span) * tint).tolist()
    v = np.array(scene.light_direction, float)
    v /= np.linalg.norm(v)
    axis = np.cross(v, rng.standard_normal(3))
    axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(0, 30*strength))
    scene.light_direction = (cv2.Rodrigues(axis * angle)[0] @ v).tolist()
    # Unshadowed fill controls contrast. Map scale varies edge filtering.
    return dict(tint_kelvin_approx=kelvin, fill=rng.uniform(0, .3), shadow_scale=rng.uniform(2., 10.),
                spread=rng.uniform(-.12, .12, 3).tolist())


def configure(cfg, arms, seed, profile, visual, *, physics=None):
    """Apply extra settings to a private config copy. Never mutate cached base values."""
    strength = 1.5 if profile == "stress" else 1.
    if physics is None:
        physics = not nominal_physics(seed // 200)[seed % 200]
    physics = bool(physics and profile in ("sim2real", "stress"))
    visual = bool(visual and profile in ("visual_dr", "sim2real", "stress"))
    d = dict(seed=int(seed), profile=profile, physics=physics, cameras=[], latency=0)
    setup = cfg.setup
    with open_dict(cfg) if isinstance(cfg, DictConfig) else nullcontext():
        if visual:
            rng = np.random.default_rng([seed, 103])
            d["light"] = _lights(setup.scene, rng, strength)
            d["cameras"] = camera_effects(seed, len(arms)+1, strength)
            d["table"] = dict(roughness=rng.uniform(.65, 1), specular=rng.uniform(.02, .20))
            d["robot"] = dict(roughness=rng.uniform(.7, 1), specular=rng.uniform(.01, .15),
                              color=rng.uniform(.94, 1.06, 3).tolist())
            d["focal"] = rng.uniform(1-.02*strength, 1+.02*strength, 2).tolist()
            c = setup.cameras
            c.fx_px *= d["focal"][0]
            c.fy_px *= d["focal"][0]
            c.wrist_fovy_deg = float(np.rad2deg(2*np.arctan(
                np.tan(np.deg2rad(c.wrist_fovy_deg)/2) / d["focal"][1])))
        if physics:
            rng = np.random.default_rng([seed, 104])
            for name in ("jaw_friction", "table_friction", "cube_friction", "mass",
                         "stiffness", "damping"):
                delta = (.10 if name in ("stiffness", "damping") else .15) * strength
                d[name] = rng.uniform(1-delta, 1+delta)
            d["mount_xy_m"] = {side: (rng.uniform(-.002, .002, 2)*strength).tolist()
                               for side in ("left", "right")}
            d["jaw_bias_pct"] = {side: rng.uniform(-strength, strength) for side in arms}
            d["joint_sigma_deg"] = rng.uniform(0, .15*strength)
            d["latency"] = int(rng.integers(0, 2))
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
    return dict(**domain, gain=a.tolist(), bias_deg=b.tolist(), camera_offsets=offsets,
                scene=plain(cfg.setup.scene), table_rgb=list(cfg.setup.layout.table_rgb),
                tape_rgb=list(cfg.setup.layout.tape_rgb), appearance=cfg.reset_profile,
                home_deg={side: list(cfg.setup.arm[side+"_home_deg"]) for side in ("left", "right")})
