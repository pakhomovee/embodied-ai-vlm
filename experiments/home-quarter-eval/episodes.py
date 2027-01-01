"""Evaluation-only CameraStream input and 30 Hz command loop."""

from functools import partial

import numpy as np

from home import World
from layouts import check_world
from motion_audit import Recorder
from optics import Capture, observe


def initialize():
    global renderer
    import sapien

    renderer = sapien.render.RenderSystem()


def opened(c, visual=True, audit="run"):
    assert c.tier in ("native", "moderate", "strong")
    w = (
        World(c, audit=audit, visuals=visual, factory=partial(Capture, c))
        if visual
        else World(c, audit=audit)
    )
    assert not check_world(w)
    u = w.setup
    assert w.motor.delay <= 4 and np.all(u.lower < u.upper)
    np.testing.assert_allclose(
        [j.stiffness for j in w.sim.joints], u.cfg["servo"]["stiffness"], rtol=1e-6
    )
    np.testing.assert_allclose(
        [j.damping for j in w.sim.joints], u.cfg["servo"]["damping"], rtol=1e-6
    )
    return w


def physical(u, q):
    return u.g * np.asarray(q, dtype=float) + u.c


def history(d):
    return np.maximum(0, np.arange(d - 3, d + 1))


def pair_history(issued, readings, i):
    pairs = np.zeros((1, 16, 11), np.float32)
    k = min(i, 16)
    if k:
        pairs[0, -k:, :5] = issued[i - k : i]
        pairs[0, -k:, 5:10] = np.asarray(readings[i - k + 1 : i + 1])[:, :5]
        pairs[0, -k:, 10] = 1
    return pairs


def record(c, policy):
    """No teacher calls. Execute only the first five rows of each plan."""
    w = opened(c)
    speed = Recorder(w)
    u = w.setup
    issued, measure, bits, delivered, plans, times, states = [], [], [], [], [], [], []
    tid = ("lift", "stack").index(c.task)
    while not w.score.done:
        i = w.i
        reading = u.sensor_state(w.sim.state, w.sense[i])
        measure.append(reading)
        if i % 5 == 0:
            pair = pair_history(issued, measure, i)
            state = np.r_[reading, float(w.close)].astype("f4")[None]
            states.append(state)
            ob = observe(w)
            times.append(ob["times"])
            inp = (
                ob["rgb"],
                np.stack([states[j] for j in history(len(states) - 1)]),
                pair,
                tid,
            )
            plan = policy(inp)
            assert plan.shape == (30, 1, 6) and np.isfinite(plan).all()
            plans.append(plan.copy())
        row = plan[i % 5, 0]
        q = row[:5].astype(float)
        close = bool(row[5] > 0)
        applied = w.step(
            physical(u, q), close, phase="student", mode="live", hook=speed.before
        )
        issued.append(q.copy())
        bits.append(close)
        delivered.append(applied)
    data = dict(
        plans=np.asarray(plans),
        times=np.asarray(times),
        bits=bits,
        issued=np.asarray(issued),
        applied=np.asarray(delivered),
        native=np.asarray(w.native_requests),
    )
    report = w.report()
    _, report["motion"] = speed.finish(w, report)
    if w.i:
        encoded = w.sim.servo.encoder_targets(
            data["applied"], w.sim.servo.encoder_ranges
        )
        actual = encoded * w.sim.scale + w.sim.zero
        limited = actual.clip(*w.sim.bounds.T)
        np.testing.assert_array_equal(
            data["native"], (limited - w.sim.zero) / w.sim.scale
        )
        report.update(
            native_hits=int((actual[:, :5] != limited[:, :5]).any(1).sum()),
            native_by_joint=(actual[:, :5] != limited[:, :5]).sum(0),
        )
        assert np.array_equal(
            data["plans"][:, :5, 0, :5].reshape(-1, 5)[: w.i], data["issued"]
        )

    report.update(
        controls=w.i,
        decisions=len(plans),
        rendered_pairs=w.sim.captured // 2,
        time_limit=not w.score.won and w.score.ticks == 10800,
    )
    return w, data, report
