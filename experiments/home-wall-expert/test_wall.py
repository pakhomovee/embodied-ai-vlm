"""Offline contract tests. Use ./run -m unittest test_wall. No hardware paths."""

import unittest
from collections import Counter
from dataclasses import replace

import numpy as np

from environment import Action, Motor, WallCopyTask
from expert import Expert
from params import (
    ARM_HI,
    ARM_LO,
    COLORS,
    TIERS,
    EpisodeParams,
    WallEnvConfig,
    height_vector,
    validate,
)
from preflight import report
from scoring import DWELL, TABLE_BIT, Evidence, JitterGate, Score, WallGeometry


class ParameterTests(unittest.TestCase):
    def test_inventory(self):
        for bad in (
            [],
            [[]],
            [["blue"]],
            [["yellow"]] * 9,
            [["blue"] * 6, ["green"]],
            [["red"] * 5, ["red"] * 4],
            [["blue", None], ["red"]],
        ):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaisesRegex(ValueError, "red"):
            WallEnvConfig(73, wall=[["red"] * 5, ["red"] * 3], supply=["red"] * 7 + ["green"]).sample()
        p = WallEnvConfig(1, wall=[["red"] * 5, ["red"] * 3]).sample()
        self.assertEqual(p.colors, ("red",) * 8)
        self.assertEqual(p.horizon, 61200)
        self.assertEqual(p.target, ("red",) * 8)

    def test_distribution(self):
        for offset in range(0, 200, 40):
            maxima = [max(height_vector(i)) for i in range(offset, offset + 40)]
            self.assertEqual(Counter(min(h, 5) if h > 3 else 3 for h in maxima), {5: 16, 4: 16, 3: 8})
        self.assertEqual(height_vector(1, group=3, width=8), (1,) * 8)
        for w in range(2, 9):
            p = WallEnvConfig(w, heights=(1,) * w).sample()
            self.assertTrue((np.diff(p.sites()[:, 1]) < -28.99999).all())
            self.assertFalse(Counter(p.target) - Counter(p.colors))
            self.assertEqual(len(set(x[:2] for x in p.blocks()[0][:8])), 8)
            self.assertEqual(p.horizon, 240 * (15 + 30 * w))

    def test_hundred_case_distribution(self):
        for start in range(0, 2000, 100):
            panel = [height_vector(i) for i in range(start, start + 100)]
            self.assertEqual(Counter(max(3, max(h)) for h in panel), {5: 40, 4: 40, 3: 20})
            self.assertTrue({6, 7, 8} <= set(map(len, panel)))
            for i, h in enumerate(panel):
                self.assertGreaterEqual(len(h), 2)
                self.assertLessEqual(sum(h), 8)
                self.assertEqual(h, height_vector(start + i))

    def test_episode_record(self):
        for tier in TIERS:
            p = WallEnvConfig(7, tier, (5, 1, 2)).sample()
            self.assertEqual(p, EpisodeParams.loads(p.dumps()))
            self.assertEqual(p.features()["camera"].shape, (31,))
            self.assertEqual(p.features()["layout"].shape, (74,))
            self.assertEqual(p.features()["dynamics"].shape, (44,))
            self.assertEqual(np.count_nonzero(p.grid), 8)
            self.assertTrue((p.grid[3:] == 0).all())
            self.assertEqual(p.features()["finish"].shape, (16, 18))
            m = p.dynamics
            self.assertTrue(0.7 <= m.wood <= 1.3 and 2 <= m.servo_ticks <= 6)
            self.assertTrue(0 < m.readout_sigma < 0.35)
            self.assertTrue(0 < max(m.sigma))
            self.assertTrue(
                all(x not in p.dumps() for x in ('"seed"', '"queue"', '"score"', '"noise_seed"'))
            )
        p = WallEnvConfig(33, heights=(5,), regression=True).sample()
        self.assertEqual(np.count_nonzero(p.grid), 5)
        self.assertFalse(p.features()["finish"][13:].any())

    def test_normalized_context(self):
        from context import schema, transform

        for tier in TIERS:
            p = WallEnvConfig(214, tier, (3, 1, 2)).sample()
            n = p.privileged_context(normalized=True)
            raw = p.features()
            decoded = transform(n, inverse=True)
            self.assertEqual(set(raw), set(decoded))
            for label in raw:
                np.testing.assert_allclose(decoded[label], raw[label], rtol=2e-6, atol=2e-5)
            self.assertEqual(len(schema()["fields"]["dynamics"]), 44)
            np.testing.assert_array_equal(n["goal"], p.grid)
            self.assertTrue(np.all(n["finish"][8 + p.n :] == 0))
            self.assertTrue(np.all(n["finish"][: 8 + p.n, 0] == 1))

    def test_disturbance_statistics_and_clipping(self):
        for tier in TIERS:
            p = WallEnvConfig(500, tier, (5, 1, 2)).sample()
            m = Motor(p, 21)
            n = Motor(p, 22)
            self.assertEqual(m.p, n.p)
            self.assertFalse(np.array_equal(m.raw, n.raw))
            np.testing.assert_allclose(m.raw.std(axis=0), p.dynamics.sigma, rtol=0.09)
            rho = np.corrcoef(m.raw[:-1, 2], m.raw[1:, 2])[0, 1]
            self.assertAlmostEqual(rho, p.dynamics.rho, delta=0.05)
            issued = np.array([-90.0, -80.0, 30.0, 87.0, 80.0])
            for i in range(12):
                pre, off, actual = m.arrive(i, issued + i, ARM_LO, ARM_HI)
                expected = m.initial if i < m.delay else issued + (i - m.delay)
                np.testing.assert_array_equal(pre, expected)
                np.testing.assert_array_equal(
                    actual, np.clip(expected + m.bias + m.raw[i], ARM_LO, ARM_HI)
                )
                self.assertFalse(off)

    def test_held_heading(self):
        from geometry import BASE, HOME_ZERO, TWIST, fk
        from motion import flat_bearing, turn

        for tilt in (-30.0, 0.0, 18.0, 32.0, 40.0):
            for roll in (-130.0, -90.0, -12.0, 0.0, 33.0, 88.0, 149.0):
                q = np.array([-16.0, 11.0, 16.0, 90.0 - tilt - 27.0 + 8.64, roll])
                hand = fk(BASE, q)
                heading = np.radians(q[4] + HOME_ZERO[4] - q[0] - HOME_ZERO[0]) - TWIST
                self.assertAlmostEqual(turn(flat_bearing(hand[:3, :3]) - heading), 0.0, places=10)

    def test_future_innovations_are_private(self):
        from params import rng

        for tier in TIERS:
            p = WallEnvConfig(201, tier, (2, 1)).sample()
            a, b = Motor(p, 111), Motor(p, 111, (23, 222))
            np.testing.assert_array_equal(a.raw[:23], b.raw[:23])
            np.testing.assert_array_equal(a.measure, b.measure)
            self.assertFalse(np.array_equal(a.raw[23:], b.raw[23:]))
            rho = p.dynamics.rho
            expected = (
                rho * a.raw[22] + np.sqrt(1 - rho**2) * rng(222, 27).normal(size=5) * p.dynamics.sigma
            )
            np.testing.assert_allclose(b.raw[23], expected)
            np.testing.assert_array_equal(a.p.features()["dynamics"], b.p.features()["dynamics"])


def ideal(p):
    # Synthetic contact evidence for the independent scorer only.
    n = 8 + p.n
    pos = np.array([[x, y, 14.5] for c, x, y, a in p.layout.stock] + p.sites(True).tolist())
    on = [TABLE_BIT] * n
    remaining = list(range(8))
    ids = []
    for k, (c, pt, (_, z)) in enumerate(zip(p.target, p.sites(), p.cells)):
        j = next(i for i in remaining if p.colors[i] == c)
        remaining.remove(j)
        pos[j] = pt
        ids.append(j)
        if z:
            on[j] = 1 << ids[-2]
            on[8 + k] = 1 << (8 + k - 1)
    hand = np.eye(4)
    hand[:3, 3] = [140.0, 0.0, 175.0]
    return Evidence(
        pos,
        np.tile(np.eye(3), (n, 1, 1)),
        np.zeros((n, 3)),
        np.zeros((n, 3)),
        hand,
        hand.copy(),
        on,
        0,
        False,
        -1,
        np.zeros((n, 2)),
        np.ones(n, bool),
        np.full(n, 100.0),
    ), ids


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.p = WallEnvConfig(17, heights=(5, 1, 2)).sample()
        self.e, self.ids = ideal(self.p)
        self.s = Score(self.p, self.e)
        self.s.grasped = 255

    def test_exact_wall(self):
        g = self.s.g
        e = self.e
        self.assertTrue(g.inspect(e, 255).complete)
        self.assertFalse(g.inspect(e, 0).complete)
        # A wrong middle color, mirrored layout and geometric prop all fail.
        wrong = list(self.p.colors)
        wrong[self.ids[2]] = next(c for c in COLORS if c != self.p.target[2])
        g2 = WallGeometry(
            replace(
                self.p,
                layout=replace(
                    self.p.layout,
                    stock=tuple((c, *row[1:]) for c, row in zip(wrong, self.p.layout.stock)),
                ),
            )
        )
        self.assertFalse(g2.inspect(e, 255).complete)
        pos = e.pos.copy()
        pos[:8, 1] = 2 * self.p.layout.copy[1] - pos[:8, 1]
        self.assertFalse(g.inspect(replace(e, pos=pos), 255).complete)
        e.on[self.ids[3]] = 1 << self.ids[1]
        self.assertFalse(g.inspect(e, 255).complete)

    def test_boundaries(self):
        g = self.s.g
        e = self.e
        for k, i in enumerate(self.ids[:5]):
            e.pos[i, 0] += k * 0.8
        x = g.inspect(e, 255)
        self.assertLess(max(x.pair), 1.0)
        self.assertFalse(x.complete)
        self.assertIn("grid", x.issues[4])
        e, ids = ideal(self.p)
        e.pos[ids[4], 0] += 2.001
        self.assertFalse(g.inspect(e, 255).complete)
        e.pos[ids[4], 0] -= 0.002
        self.assertTrue(g.inspect(e, 255).complete)
        e.pos[ids[5], 1] += 0.8
        self.assertFalse(g.inspect(e, 255).complete)

    def test_clock(self):
        self.s.ticks = self.p.horizon - DWELL
        for _ in range(DWELL - 1):
            self.s.step(self.e)
        self.assertIsNone(self.s.end)
        self.s.step(self.e)
        self.assertEqual(self.s.end, "success")
        short = Score(self.p, self.e)
        short.grasped = 255
        short.ticks = self.p.horizon - DWELL + 1
        for _ in range(DWELL - 1):
            short.step(self.e)
        self.assertEqual(short.end, "timeout")

    def test_reference_and_dwell_resets(self):
        s = self.s
        e = self.e
        for _ in range(8):
            s.step(e)
        self.assertEqual(s.dwell, 8)
        s.step(replace(e, touched=1 << self.ids[-1]))
        self.assertEqual(s.dwell, 0)
        s.step(e)
        e.quiet[self.ids[0]] = False
        s.step(e)
        self.assertEqual(s.dwell, 0)
        e.pos[9, 0] += 10.001
        s.step(e)
        self.assertEqual(s.end, "reference moved")

    def test_protected_support_identity(self):
        self.e.on[9] = 1 << self.ids[0]
        self.s.step(self.e)
        self.assertEqual(self.s.end, "reference structure")
        e, ids = ideal(self.p)
        s = Score(self.p, e)
        # An inactive contact pair at the original geometric face is fine.
        e.on[9] = 0
        s.step(e)
        self.assertIsNone(s.end)
        e.pos[9, 2] += 1.1
        s.step(e)
        self.assertEqual(s.end, "reference structure")

    def test_settle_window(self):
        e = replace(self.e, steady=np.full(len(self.e.on), 24))
        self.assertTrue(e.settled(self.ids, 24))
        e.steady[self.ids[0]] = 23
        self.assertFalse(e.settled(self.ids, 24))
        self.assertFalse(replace(e, touched=1 << self.ids[1]).settled(self.ids, 23))

    def test_jitter_is_per_cube(self):
        gate = JitterGate(self.p)
        e = self.e
        for t in range(12):
            gate.step(replace(e, grip=t % 2), t)
        self.assertFalse(gate.suppressed)
        for t in range(12, 19):
            gate.step(replace(e, grip=0), t)
        self.assertFalse(gate.suppressed)
        gate.step(replace(e, grip=0), 19)
        self.assertTrue(gate.suppressed)
        for t in range(20, 53):
            gate.step(e, t)
        self.assertFalse(gate.suppressed)
        for t in range(53, 61):
            gate.step(replace(e, grip=2), t)
        self.assertEqual(gate.locked, 2)
        e.on[2] = 0
        for t in range(61, 69):
            gate.step(e, t)
        self.assertFalse(gate.suppressed)


class LiveTests(unittest.TestCase):
    def test_live_replay(self):
        w = WallCopyTask(
            WallEnvConfig(101, "strong", heights=(5, 1, 2), overrides={"delay": 4}), read_back=True
        )
        a = Expert()
        commands = []
        record = []
        self.assertEqual(w.sim.tick, 120)
        self.assertTrue(w.route["complete"])
        self.assertEqual(Counter(w.p.colors), w.inventory["available"])
        self.assertEqual(len({r["body"] for r in w.route["witness"]}), w.p.n)
        self.assertLess(report(w.state())["fk_mm"], 0.01)
        for _ in range(160):
            v = w.state()
            self.assertFalse(
                {"seed", "raw", "score", "gate", "queue", "rng"} & set(v.__dataclass_fields__)
            )
            np.testing.assert_array_equal(v.pending(), list(w.motor.queue))
            u = a.act(v)
            w.step(u, expert=True)
            commands.append(u)
            record.append((w.e.pos.copy(), w.e.on.copy(), w.sim.state.copy(), w.motor.gate.suppressed))
            np.testing.assert_allclose(w.pairs[-1, :5], u.arm, atol=1e-5)
            np.testing.assert_allclose(w.pairs[-1, 5:10], w.feedback()[:5], atol=1e-5)
            self.assertEqual(w.sim.tick, 120 + w.score.ticks)
            if w.done:
                break
        other = WallCopyTask(EpisodeParams.loads(w.p.dumps()), noise_seed=w.noise_seed)
        for act, (pos, on, q, off) in zip(commands, record):
            other.step(act, expert=True)
            np.testing.assert_array_equal(pos, other.e.pos)
            np.testing.assert_array_equal(q, other.sim.state)
            self.assertEqual(on, other.e.on)
            self.assertEqual(off, other.motor.gate.suppressed)
        self.assertEqual(w.score.ticks, other.score.ticks)

    def test_command_contract(self):
        w = WallCopyTask(WallEnvConfig(39))
        with self.assertRaises(ValueError):
            w.step(Action(np.full(5, 999.0), True), expert=True)
        with self.assertRaises(ValueError):
            w.step(Action(np.full(5, np.nan), False))
        self.assertEqual(w.sim.tick, 120)
        q = w.state()
        for k in range(7):
            u = q.action(q.last, True)
            w.step(u, expert=True)
        self.assertAlmostEqual(w.jaw_target, w.closed)
        self.assertFalse(w.motor.gate.suppressed)


if __name__ == "__main__":
    unittest.main()
