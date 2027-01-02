"""Wall Copy scene distributions. No simulator or renderer imports here.

All public lengths are mm, angles are degrees unless indicated, and velocities
are mm/s and rad/s. The internal simulator uses metres and radians.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import hypot, pi, radians

import numpy as np

from geometry import BASE, LIMITS, valid_pair

COLORS = ("blue", "green", "red", "yellow")
EDGE = 29.0
COPY = (235.0, 0.0)
REFERENCE = (370.0, 0.0)
START = (-3.6, -78.6, 91.65, 59.87, 3.91, 25.69)
ARM_LO = np.maximum([-119.25987, -104.66004, -90.26987, -94.25983, -160.21102], LIMITS[:, 0])
ARM_HI = np.minimum([100.73987, 101.34004, 103.38987, 95.73983, 159.78933], LIMITS[:, 1])
SIGMA = np.array([1.5, 5.0, 5.0, 3.0, 5.0])
BIAS = np.array([3.0, 10.0, 8.0, 3.0, 6.0])
TIERS = {"moderate": 0.0, "strong": 1.0, "large": 1.5, "extreme": 2.0}
SCHEMA = "wall-pilot-1"


def rng(seed, channel, variant=0):
    return np.random.default_rng([seed, 66489, channel, variant])


def vec(x):
    return tuple(float(v) for v in x)


def check_shape(h, regression=False):
    if (
        not (1 if regression else 2) <= len(h) <= 8
        or not all(type(n) is int and 1 <= n <= 5 for n in h)
        or sum(h) > 8
    ):
        raise ValueError(f"invalid heights {h!r} (2-8 adjacent columns, 1-5 high, at most 8 cubes)")
    return tuple(h)


def validate(wall, supply=None, regression=False):
    if not isinstance(wall, (list, tuple)) or not all(isinstance(c, (list, tuple)) for c in wall):
        raise ValueError("expected nested bottom-first color columns")
    check_shape(tuple(map(len, wall)), regression)
    target = [c for col in wall for c in col]
    if not all(c in COLORS for c in target):
        raise ValueError("unknown color or hole")
    if supply is not None:
        if not all(c in COLORS for c in supply):
            raise ValueError("unknown supply color")
        missing = Counter(target) - Counter(supply)
        if missing:
            raise ValueError(f"insufficient supply, missing {dict(missing)}")
        if len(supply) != 8:
            raise ValueError("expected exactly eight loose cubes")
    return tuple(tuple(col) for col in wall)


@lru_cache(None)
def shapes(total):
    def split(n):
        if not n:
            yield ()
        for i in range(1, min(n, 5) + 1):
            for suffix in split(n - i):
                yield (i,) + suffix

    return tuple(v for v in split(total) if 2 <= len(v) <= 8)


@lru_cache(2048)
def height_block(block):
    """Twenty is the largest common divisor of the 40- and 100-case panels."""
    return tuple(map(int, rng(block, 0).permutation([4] * 8 + [5] * 8 + [3] * 4)))


def default_level(seed):
    return height_block(seed // 20)[seed % 20]


@lru_cache(256)
def breadth_slots(hundred):
    """Reserve one example of each wide wall among the 20 short cases.

    The independent stream assigns required widths before placement or any
    motor, visual, color or material draws. Extra wide walls are permitted.
    """
    start = hundred * 100
    low = [i for i in range(start, start + 100) if default_level(i) == 3]
    return tuple((int(i), w) for i, w in zip(rng(hundred, 92).permutation(low), (6, 7, 8)))


def height_vector(seed, group=None, width=None):
    """A single stratified draw, with aligned groups of 20 and 100 indices."""
    r = rng(seed, 1)
    if group is None and width is None:
        width = dict(breadth_slots(seed // 100)).get(seed)
    group = default_level(seed) if group is None else group
    choices = {
        n: [
            h
            for h in shapes(n)
            if (max(h) == group if group > 3 else max(h) <= 3) and (width is None or len(h) == width)
        ]
        for n in range(2, 9)
    }
    counts = [n for n, v in choices.items() if v for _ in range(1 + (n >= 7))]
    if not counts:
        raise ValueError("no shape fits requested height and width")
    possible = choices[r.choice(counts)]
    w = r.choice(sorted({len(h) for h in possible}))
    possible = [h for h in possible if len(h) == w]
    return possible[r.integers(len(possible))]


@dataclass(frozen=True)
class Lens:
    xyz: tuple
    rot: tuple
    zoom: float
    exposure: float
    balance: tuple
    blur: float
    sigma: float
    jpeg: int

    def vector(self):
        return (
            *self.xyz,
            *self.rot,
            self.zoom,
            self.exposure,
            *self.balance,
            self.blur,
            self.sigma,
            self.jpeg,
        )


@dataclass(frozen=True)
class Finish:
    pigment: tuple
    grain: str
    angle: float
    marks: tuple
    turns: tuple


@dataclass(frozen=True)
class Appearance:
    phone: Lens
    wrist: Lens
    registration: tuple
    brightness: float
    kelvin: float
    ambient: float
    key: float
    tilt: float
    axis: tuple
    fill: float
    shadow: float
    table: float
    channels: tuple
    robot: tuple
    table_rough: float
    robot_rough: float
    table_spec: float
    robot_spec: float
    blocks: tuple

    def camera_vector(self):
        return np.array(
            [*self.phone.vector(), *self.wrist.vector(), *self.registration, self.brightness]
        )

    def features(self):
        lights = [
            self.kelvin,
            self.ambient,
            self.key,
            self.tilt,
            *self.axis,
            self.fill,
            self.shadow,
            self.table,
            *self.channels,
            *self.robot,
            self.table_rough,
            self.robot_rough,
            self.table_spec,
            self.robot_spec,
        ]
        cube = np.zeros((16, 18), np.float32)
        for i, b in enumerate(self.blocks):
            cube[i, :9] = [
                1,
                *b.pigment,
                ("plain", "fine", "end").index(b.grain),
                b.angle if b.grain == "fine" else 0.0,
                *b.turns,
            ]
            for j, mark in enumerate(b.marks):
                cube[i, 9 + 3 * j : 12 + 3 * j] = mark
        return dict(
            camera=self.camera_vector().astype(np.float32),
            lights=np.array(lights, np.float32),
            finish=cube,
        )


def appearance(seed, n):
    r = rng(seed, 2)
    u = r.uniform

    def lens(t, ang, extra=0):
        xyz = u(-t, t, 3) + u(-extra, extra, 3)
        return Lens(
            vec(xyz),
            vec(u(-ang, ang, 3)),
            u(0.95, 1.05),
            u(0.65, 1.35),
            vec(u(0.82, 1.18, 3)),
            u(0.25, 1.25),
            u(0, 6),
            int(r.integers(55, 96)),
        )

    def finish():
        marks = tuple(
            (int(r.integers(16, 176)), int(r.integers(16, 176)), int(r.integers(3, 11)))
            for _ in range(r.integers(4))
        )
        return Finish(
            vec(u(0.65, 1.3, 3)),
            str(r.choice(["plain", "fine", "end"])),
            u(0, pi),
            marks,
            tuple(map(int, r.integers(0, 4, 3))),
        )

    return Appearance(
        lens(15, 5),
        lens(5, 10, 2.5),
        vec(u(-6, 6, 2)),
        u(0.8, 1.1),
        u(2800, 8000),
        u(0.55, 1.45),
        u(0.45, 1.55),
        u(0, 45),
        vec(r.normal(size=3)),
        u(0, 0.5),
        u(1, 14),
        u(0.65, 1.3),
        vec(u(0.88, 1.12, 3)),
        vec(u(0.85, 1.15, 3)),
        u(0.45, 1),
        u(0.5, 1),
        u(0, 0.35),
        u(0, 0.3),
        tuple(finish() for _ in range(8 + n)),
    )


@dataclass(frozen=True)
class Dynamics:
    gain: tuple
    offset: tuple
    bias: tuple
    delay: int
    sigma: tuple
    rho: float
    k: tuple
    damping: tuple
    servo_ticks: int
    wood: float
    jaw: float
    table: float
    density: float
    base_delta: tuple
    jaw_bias: float
    readout_sigma: float

    def vector(self):
        return np.array(
            [
                *self.gain,
                *self.offset,
                *self.bias,
                self.delay,
                *self.sigma,
                self.rho,
                *self.k,
                *self.damping,
                self.servo_ticks,
                self.wood,
                self.jaw,
                self.table,
                self.density,
                *self.base_delta,
                self.jaw_bias,
                self.readout_sigma,
            ]
        )

    @property
    def base(self):
        return BASE + self.base_delta

    @property
    def material(self):
        return dict(
            wood_contact=(0.45 * self.wood, 0.36 * self.wood, 0.04),
            jaw_contact=(0.4 * self.jaw, 0.34 * self.jaw, 0.0),
            table_contact=(0.45 * self.table, 0.36 * self.table, 0.02),
        )

    @property
    def mass_g(self):
        return (
            self.density * (EDGE / 1000) ** 3 * 1000
        )  # bounding volume, use actual hull masses for control

    def bounds(self, lo=ARM_LO, hi=ARM_HI):
        return np.maximum(lo, lo * self.gain + self.offset), np.minimum(
            hi, hi * self.gain + self.offset
        )


def dynamics(seed, tier, overrides=None):
    m = TIERS[tier]
    b = BIAS * m if m else np.full(5, 5.0)
    sd = SIGMA * m if m else np.full(5, 0.1)
    r = rng(seed, 3)
    u = r.uniform
    d = Dynamics(
        vec(u(0.94, 1.06, 5)),
        vec(u(-6, 6, 5)),
        vec(u(-b, b)),
        int(r.integers(1 + int(4 * (m or 1)))),
        vec(sd),
        0.8 if m else 0.0,
        vec(u(0.8, 1.2, 6)),
        vec(u(0.8, 1.2, 6)),
        int(r.integers(2, 7)),
        *vec(u(0.7, 1.3, 3)),
        u(385, 715),
        vec(np.r_[u(-5, 5, 2), 0.0] + u(-1, 1, 3) * [7, 7, 5.5]),
        u(-2, 2),
        u(0, 0.35),
    )
    if overrides:
        d = replace(
            d, **{k: (vec(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in overrides.items()}
        )
    return d


@dataclass(frozen=True)
class Layout:
    reference: tuple
    copy: tuple
    start: tuple  # reported coordinates
    stock: tuple  # color,X,Y,yaw

    def vector(self):
        geo = np.r_[np.subtract(self.reference, REFERENCE), np.subtract(self.copy, COPY), self.start]
        scene = [
            [
                *(int(name == color) for color in COLORS),
                x,
                y,
                np.sin(radians(deg)),
                np.cos(radians(deg)),
            ]
            for name, x, y, deg in self.stock
        ]
        return np.r_[geo, np.ravel(scene)]


@dataclass(frozen=True)
class EpisodeParams:
    wall: tuple
    layout: Layout
    dynamics: Dynamics
    appearance: Appearance

    @property
    def n(self):
        return sum(map(len, self.wall))

    @property
    def horizon(self):
        return (15 + 30 * self.n) * 240

    @property
    def colors(self):
        return tuple(b[0] for b in self.layout.stock)

    @property
    def target(self):
        return tuple(c for col in self.wall for c in col)

    @property
    def cells(self):
        return tuple((j, z) for j, col in enumerate(self.wall) for z in range(len(col)))

    @property
    def grid(self):
        a = np.zeros((8, 5), np.uint8)
        for (j, z), c in zip(self.cells, self.target):
            a[j, z] = 1 + COLORS.index(c)
        return a

    def sites(self, reference=False):
        x, y = self.layout.reference if reference else self.layout.copy
        return np.array(
            [(x, y + EDGE * ((len(self.wall) - 1) / 2 - j), EDGE * (z + 0.5)) for j, z in self.cells]
        )

    def blocks(self):
        b = [(c, x, y, 0) for c, x, y, a in self.layout.stock]
        b.extend(
            (c, x, y, z) for c, (x, y, _), (_, z) in zip(self.target, self.sites(True), self.cells)
        )
        return b, [a for *_, a in self.layout.stock] + [0.0] * self.n

    def features(self):
        return dict(
            goal=self.grid,
            layout=self.layout.vector().astype(np.float32),
            dynamics=self.dynamics.vector().astype(np.float32),
            **self.appearance.features(),
        )

    def privileged_context(self, *, normalized=False):
        from context import transform

        fields = self.features()
        return transform(fields) if normalized else fields

    def dumps(self):
        return json.dumps(dict(schema=SCHEMA, **asdict(self)), sort_keys=True, allow_nan=False)

    @classmethod
    def loads(cls, txt):
        obj = json.loads(txt)
        if obj.pop("schema") != SCHEMA:
            raise ValueError("episode schema mismatch")

        def freeze(v):
            if isinstance(v, list):
                return tuple(map(freeze, v))
            if isinstance(v, dict):
                return {k: freeze(w) for k, w in v.items()}
            return v

        obj = freeze(obj)
        app = obj["appearance"]
        for name in ("phone", "wrist"):
            app[name] = Lens(**app[name])
        app["blocks"] = tuple(Finish(**v) for v in app["blocks"])
        ans = cls(obj["wall"], Layout(**obj["layout"]), Dynamics(**obj["dynamics"]), Appearance(**app))
        ans.check()
        return ans

    def check(self):
        validate(self.wall, self.colors, regression=True)
        d = self.dynamics
        assert self.layout.vector().shape == (74,) and d.vector().shape == (44,)
        if len(self.appearance.blocks) != 8 + self.n:
            raise ValueError("one appearance per rigid cube required")
        if not all(np.isfinite(v).all() for v in self.features().values()):
            raise ValueError("nonfinite parameters")
        if (
            not 0 <= d.delay <= 8
            or not 2 <= d.servo_ticks <= 6
            or not 0 <= d.rho < 1
            or min(d.gain) <= 0
            or min(d.k + d.damping) <= 0
            or min(d.wood, d.jaw, d.table, d.density) <= 0
        ):
            raise ValueError("invalid dynamics")
        lo, hi = d.bounds()
        q = np.array(self.layout.start[:5]) * d.gain + d.offset
        if np.any(q < lo) or np.any(q > hi):
            raise ValueError("invalid arm start")
        for i, (_, x, y, deg) in enumerate(self.layout.stock):
            if any(
                not valid_pair((x, y), (xx, yy), radians(deg), radians(a))
                for _, xx, yy, a in self.layout.stock[:i]
            ):
                raise ValueError("insufficient stock clearance")
        return self


def stock_positions(r, base, site, width):
    """Sample a loose, reachable two-sided scatter. Keep the wall corridor free."""
    pts = []
    left = r.choice([-1, 1])
    for j in range(8):
        side = left * (-1) ** j
        for attempt in range(600):
            x = r.uniform(114, 287)
            y = side * r.uniform(80, 222)
            dx, dy = x - base[0], y - base[1]
            if not 146 < hypot(dx, dy) < 257:
                continue
            if abs(x - site[0]) < 60 and abs(y - site[1]) < width * 14.5 + 41:
                continue
            if abs(y) < 88 and x < 220:
                continue
            if any(hypot(x - p[0], y - p[1]) < (75 if attempt < 110 else 63) for p in pts):
                continue
            a = r.uniform(-180, 180)
            pts.append((x, y, a))
            break
        else:
            return None
    return pts


class NoStart(ValueError):
    """No folded pose within the calibrated limits. No controller is running."""


@dataclass(frozen=True)
class WallEnvConfig:
    seed: int
    tier: str | None = None
    heights: tuple | None = None
    wall: tuple | None = None
    supply: tuple | None = None
    overrides: dict | None = None
    regression: bool = False

    def sample(self, variant=0):
        seed = self.seed
        tier = self.tier or ("strong" if rng(seed, 4).random() < 2 / 7 else "moderate")
        d = dynamics(seed, tier, self.overrides)
        # Some combinations of gain and zero offset put the entire folded
        # envelope below the table. Preserve all other draws if a fresh
        # calibration is required. Explicit overrides are never replaced.
        group = variant // 80
        if group:
            r = rng(seed, 91, group)
            change = {}
            if not self.overrides or "gain" not in self.overrides:
                change["gain"] = vec(r.uniform(0.94, 1.06, 5))
            if not self.overrides or "offset" not in self.overrides:
                change["offset"] = vec(r.uniform(-6, 6, 5))
            d = replace(d, **change)
        r = rng(seed, 5)
        if self.wall is None:
            h = check_shape(
                self.heights if self.heights is not None else height_vector(seed), self.regression
            )
            w = tuple(tuple(map(str, r.choice(COLORS, z))) for z in h)
        else:
            w = validate(self.wall, regression=self.regression)
        n = sum(map(len, w))
        order = [c for col in w for c in col] + list(map(str, r.choice(COLORS, 8 - n)))
        r.shuffle(order)
        if self.supply is not None:
            order = list(self.supply)
        validate(w, order, regression=self.regression)
        a = appearance(seed, n)
        lo, hi = d.bounds()
        init = rng(seed, 6, variant)
        for _ in range(100):
            s = init.uniform(-12, 26)
            start = np.array(START) + [
                init.uniform(-16, 16),
                s,
                init.uniform(-7, 7) - 0.25 * s,
                init.uniform(-8, 8) - 0.3 * s,
                init.uniform(-18, 18),
                init.uniform(-2, 9),
            ]
            q = start[:5] * d.gain + d.offset
            if (q >= lo).all() and (q <= hi).all():
                break
        else:
            raise NoStart("infeasible reported reset")
        r = rng(seed, 7, variant)
        for _ in range(64):
            ref = vec(r.uniform([355, -28], [390, 28]))
            site = vec(r.uniform([230, -19], [261, 19]))
            points = stock_positions(r, d.base, site, len(w))
            if points:
                return EpisodeParams(
                    w,
                    Layout(ref, site, vec(start), tuple((c, *p) for c, p in zip(order, points))),
                    d,
                    a,
                ).check()
        raise ValueError("no space to scatter stock around target")
