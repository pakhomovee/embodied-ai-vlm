"""One-factor simulated controls. Never edit a station or archived target."""

import json
from concurrent.futures import ProcessPoolExecutor

from scripts.phase4.physics import PROFILE, replay, run
from so101.simulator import fingers

from .track import OUT

TESTS = ("control", "geometry", "flex", "drive", "jaw", "low_cube", "high_cube")
# Eight development and four validation episodes per period; no reserved episodes.
PILOT = (
    0,
    5,
    12,
    15,
    22,
    25,
    32,
    40,
    1,
    16,
    31,
    46,
    50,
    55,
    62,
    65,
    72,
    75,
    85,
    95,
    51,
    66,
    81,
    96,
)


def factory(t, e, profile):
    env = replay.replay_env(t, e, PROFILE, unified_calibration=True)
    a = env.station.arm
    if profile in ("geometry", "flex"):
        fingers.configure(env, profile)
    elif profile == "drive":
        a.stiffness *= 1.25
        a.damping *= 1.25**0.5
    elif profile == "jaw":
        a.ta.left.jaw_damping *= 0.85
        a.jaw_damping *= 0.85
    elif profile in ("low_cube", "high_cube"):
        obj = env.station.objects
        factor = 0.7 if profile == "low_cube" else 1.3
        obj.primitive_static_friction *= factor
        obj.primitive_dynamic_friction *= factor
    elif profile != "control":
        raise ValueError(profile)
    return env


def work(args):
    e, name = args
    run("sort", e, name, factory=factory, directory=OUT / "pilot")


if __name__ == "__main__":
    (OUT / "pilot").mkdir(parents=True, exist_ok=True)
    (OUT / "pilot/manifest.json").write_text(
        json.dumps({"episodes": PILOT, "tests": TESTS})
    )
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(work, [(e, k) for e in PILOT for k in TESTS]))
