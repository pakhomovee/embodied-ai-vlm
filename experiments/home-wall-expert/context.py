"""Public, fixed-shape wall episode features in physical or normalized units.

This module deliberately accepts only data originating in EpisodeParams. It
has no access to a running scene, actuator queue, observations or noise tape.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from params import BIAS, COLORS, SCHEMA, SIGMA, START

ARM = ("pan", "lift", "elbow", "flex", "roll")
DRIVES = (*ARM, "jaw")
XYZ = ("x", "y", "z")
RGB = ("red", "green", "blue")


@dataclass(frozen=True)
class Field:
    name: str
    unit: str
    center: float = 0.0
    scale: float = 1.0


def channel(prefix, labels, unit, center=0.0, scale=1.0):
    n = len(labels)
    return [
        Field(prefix + "." + label, unit, float(a), float(b))
        for label, a, b in zip(labels, np.broadcast_to(center, n), np.broadcast_to(scale, n))
    ]


def lens(label, xyz, angles):
    return [
        *channel(label + ".position", XYZ, "mm", 0, xyz),
        *channel(label + ".rotation", XYZ, "degrees", 0, angles),
        Field(label + ".zoom", "factor", 1, 0.05),
        Field(label + ".exposure", "factor", 1, 0.35),
        *channel(label + ".balance", RGB, "factor", 1, 0.18),
        Field(label + ".blur", "px", 0.75, 0.50),
        Field(label + ".noise_sd", "RGB8", 3.0, 3.0),
        Field(label + ".jpeg", "quality", 75.0, 20.0),
    ]


@lru_cache(None)
def columns():
    dynamics = [
        *channel("gain", ARM, "factor", 1, 0.06),
        *channel("offset", ARM, "deg", 0, 6),
        *channel("bias", ARM, "deg", 0, np.maximum(5, 2 * BIAS)),
        Field("delay", "control periods", 4.0, 4.0),
        *channel("jitter_sd", ARM, "deg", 0, 2 * SIGMA),
        Field("jitter_correlation", "ratio"),
        *channel("stiffness", DRIVES, "factor", 1, 0.2),
        *channel("damping", DRIVES, "factor", 1, 0.2),
        Field("extra_servo_delay", "physics ticks", 4.0, 2.0),
        *channel("friction", ("wood", "jaw", "table"), "factor", 1, 0.3),
        Field("density", "kg/m^3", 550.0, 165.0),
        *channel("base_shift", XYZ, "mm", 0, [12.0, 12.0, 5.5]),
        Field("jaw_readout_bias", "points", 0.0, 2.0),
        Field("arm_readout_sd", "degrees", 0.175, 0.175),
    ]
    layout = [
        *channel("reference_offset", XYZ[:2], "mm", [2.5, 0.0], [17.5, 28.0]),
        *channel("copy_offset", XYZ[:2], "mm", [10.5, 0.0], [15.5, 19.0]),
        *channel("start", ARM, "reported degrees", START[:5], [16.0, 26.0, 13.5, 15.8, 18.0]),
        Field("start.jaw", "points", START[5], 9.0),
    ]
    for i in range(8):
        label = f"stock.{i}"
        layout.extend(
            [
                *channel(label + ".color", COLORS, "one hot"),
                Field(label + ".x", "mm", 200.5, 86.5),
                Field(label + ".y", "mm", 0.0, 222.0),
                Field(label + ".yaw_sin", "ratio"),
                Field(label + ".yaw_cos", "ratio"),
            ]
        )
    camera = [
        *lens("phone", 15, 5),
        *lens("wrist", 7.5, 10),
        *channel("registration", XYZ[:2], "px", 0.0, 6.0),
        Field("brightness", "factor", 0.95, 0.15),
    ]
    lights = [
        Field("temperature", "K", 5400.0, 2600.0),
        Field("ambient", "factor", 1, 0.45),
        Field("key", "factor", 1, 0.55),
        Field("tilt", "degrees", 22.5, 22.5),
        *channel("axis", XYZ, "Gaussian vector"),
        Field("fill", "factor", 0.25, 0.25),
        Field("shadow_half_size", "scene units", 7.5, 6.5),
        Field("table", "factor", 0.975, 0.325),
        *channel("table", RGB, "factor", 1, 0.12),
        *channel("robot", RGB, "factor", 1, 0.15),
        Field("table.roughness", "ratio", 0.725, 0.275),
        Field("robot.roughness", "ratio", 0.75, 0.25),
        Field("table.specular", "ratio", 0.175, 0.175),
        Field("robot.specular", "ratio", 0.15, 0.15),
    ]
    finish = [
        Field("present", "mask"),
        *channel("pigment", RGB, "factor", 0.975, 0.325),
        Field("grain", "plain=0 fine=1 end=2"),
        Field("fine_angle", "rad", 0.0, np.pi),
        *channel("turns", XYZ, "quarter turns", 0, 3),
    ]
    for i in range(3):
        finish.extend(channel(f"mark.{i}", ("x", "y", "radius"), "px", 0, [192.0, 192.0, 10.0]))
    return {
        k: tuple(v)
        for k, v in dict(
            dynamics=dynamics, layout=layout, camera=camera, lights=lights, finish=finish
        ).items()
    }


def schema():
    return dict(
        schema=SCHEMA,
        feature_version=1,
        goal=dict(shape=[8, 5], categories=["empty", *COLORS], order=["column", "level"]),
        fields={k: [asdict(f) for f in v] for k, v in columns().items()},
        finish_rows=dict(supply=[0, 7], reference=[8, 15], padding="present=0, all zeros"),
        normalization="(value - center) / scale. No clipping. Goal stays categorical.",
    )


@lru_cache(None)
def coefficients():
    return {
        k: (np.array([f.center for f in v], np.float32), np.array([f.scale for f in v], np.float32))
        for k, v in columns().items()
    }


def transform(features, *, inverse=False):
    """Normalize or decode the public features, keeping padding and categories intact."""
    res = {"goal": features["goal"].copy()}
    for name, (center, scale) in coefficients().items():
        field = features[name]
        expected = (16, 18) if name == "finish" else (len(center),)
        if field.shape != expected or not np.isfinite(field).all():
            raise ValueError(f"invalid {name} feature array")
        res[name] = field * scale + center if inverse else (field - center) / scale
    res["finish"][features["finish"][:, 0] == 0] = 0.0
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(schema(), indent=2, allow_nan=False))
