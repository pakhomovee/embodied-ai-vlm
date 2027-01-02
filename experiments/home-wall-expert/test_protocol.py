"""Independent negative controls for final dwell, time budgets and the sealed matrix."""

import unittest

import numpy as np

from dwell import SAMPLE, verify_interval
from params import WallEnvConfig
from protocol import SEVERITIES, build, cases_and_ranges
from scoring import DWELL, Score, Tolerance
from test_wall import ideal


class ClearanceTests(unittest.TestCase):
    """Synthetic evidence exercises controller predicates without touching a simulation."""

    def test_partial_final_tick_peak(self):
        from load_audit import peaks

        t = np.zeros(19, dtype=[("max_load", "f4")])
        t["max_load"][[3, 14, 18]] = [110.0, 52.0, 291.0]
        r = peaks(t, 1)
        self.assertEqual(r["peak_force"], 291.0)
        self.assertEqual(r["peak_tick"], 19)
        self.assertEqual(r["last_peak"], 291.0)
        self.assertEqual(r["prefix_peak"], 110.0)
        self.assertEqual(r["evaluated_peak"], 291.0)
        self.assertIsNone(peaks(t, None)["evaluated_peak"])
        self.assertEqual(peaks(t[:16], 1)["last_peak"], 52.0)
        self.assertIsNone(peaks(t[:0], 0)["peak_tick"])
        t["max_load"][-1] = np.nan
        with self.assertRaises(ValueError):
            peaks(t, 0)

    def test_waypoint_pacing_and_queue(self):
        from types import SimpleNamespace

        from pace import pressured, steady_hold

        p = WallEnvConfig(765, "large", (4, 2), overrides={"delay": 6}).sample()
        e, ids = ideal(p)
        i = ids[3]
        e.grip = i
        e.opposed_ticks = 32
        e.touched = 1 << i

        def sample():
            return (np.zeros(5), None, True, i, None, e.pos[:8].copy(), 1 << i, False)

        v = SimpleNamespace(
            e=e,
            params=p,
            remaining=p.horizon,
            last=np.zeros(5),
            dq=np.zeros(5),
            history=[sample() for _ in range(8)],
            recent_hits=1 << i,
        )
        self.assertFalse(pressured(v, 0))
        v.remaining = DWELL + 8 * (22 + 6 + 550)
        self.assertFalse(pressured(v, p.n - 1))
        self.assertTrue(pressured(v, p.n - 2))
        self.assertTrue(steady_hold(v, i))
        v.history[3][0][2] = 1.0
        self.assertFalse(steady_hold(v, i))
        v.history[3] = sample()
        v.history[0][5][i, 1] -= 2.0
        self.assertFalse(steady_hold(v, i))
        v.history[0] = sample()
        self.assertTrue(steady_hold(v, i))
        v.recent_hits |= 1 << ids[1]
        self.assertFalse(steady_hold(v, i))

    def test_braced_requires_quiet_and_persistent_contact(self):
        from types import SimpleNamespace

        from base_stock import braced

        p = WallEnvConfig(13, "large", (2, 1)).sample()
        e, ids = ideal(p)
        i = next(i for i in range(8) if i not in ids)
        e.pos[i, :2] = p.dynamics.base[:2] + [12.0, -63.0]
        e.touched = 1 << i

        def past(contact):
            return (None, None, False, -1, None, e.pos[:8].copy(), contact, False)

        v = SimpleNamespace(e=e, params=p, history=[past(1 << i) for _ in range(14)])
        self.assertTrue(braced(v, i))
        v.history[1] = past(0)
        self.assertFalse(braced(v, i))
        v.history[1] = past(1 << i)
        v.history[1][5][i, 0] += 1.0
        self.assertFalse(braced(v, i))
        v.history[1] = past(1 << i)
        e.close_by[i] = 42.0
        self.assertFalse(braced(v, i))
        e.close_by[i] = 85.0
        e.grip = i
        self.assertFalse(braced(v, i))
        e.grip = -1
        e.on[ids[1]] = 1 << i
        self.assertFalse(braced(v, i))

    def test_upper_hold_leaves_commands_and_limits_intact(self):
        from types import SimpleNamespace

        from scipy.spatial.transform import Rotation

        from scoring import WallGeometry
        from soft_land import SoftLanding

        p = WallEnvConfig(610, "extreme", (4, 2)).sample()
        e, ids = ideal(p)
        i = ids[3]
        e.grip = i
        e.touched = 1 << i
        e.opposed_ticks = 8
        e.rot[i] = Rotation.from_euler("y", 12.0, degrees=True).as_matrix()
        e.pos[i, 2] += 14.5 * (abs(e.rot[i, 2]).sum() - 1.0) + 0.35
        g = WallGeometry(p)
        last = np.array([12.0, -5.0, 20.0, 81.0, 6.0])
        v = SimpleNamespace(
            e=e,
            params=p,
            i=70,
            remaining=8 * 240,
            history=[(None,) * 5 + (e.pos[:8].copy(),)] * 5,
            last=last,
            pad_peak=e.load,
            recent_hits=1 << i,
            action=lambda a, c: (a, c),
        )

        def prepare():
            return SoftLanding.prepare(v, g, 3, i)

        op = prepare()
        self.assertIsNotNone(op)
        self.assertEqual(op.dz, 0.0)
        for _ in range(p.dynamics.delay + 7):
            point, closed = op.advance(v)
            np.testing.assert_array_equal(point, last)
            self.assertTrue(closed)
            v.i += 1
        self.assertIsNone(op.advance(v))
        self.assertEqual(op.reason, "command complete")
        op = prepare()
        v.recent_hits |= 1 << ids[2]
        self.assertIsNone(op.advance(v))
        self.assertIsNone(prepare())
        v.recent_hits = 1 << i
        e.opposed_ticks = 7
        self.assertIsNone(prepare())
        e.opposed_ticks = 12
        e.on[ids[2]] = 0
        self.assertIsNone(prepare())
        e.on[ids[2]] = 1 << ids[1]
        self.assertIsNotNone(prepare())
        v.remaining = 159 * 8
        self.assertIsNone(prepare())


class LocalGripTests(unittest.TestCase):
    def test_hold_and_opposition(self):
        from audit_grip import physical_grip, quiet_interval

        samples = np.zeros(
            96, dtype=[("grip", "i1"), ("quiet", "u1"), ("hit", "u4"), ("opposed", "f4", (2,))]
        )
        requests = np.zeros(12, dtype=[("close", "u1"), ("issue", "f8", (5,))])
        a, b, i = 4, 11, 3
        requests["close"][a:b] = 1
        samples["quiet"][: 8 * a] = 255
        samples["opposed"][(b - 1) * 8 : b * 8] = 0.002
        samples["grip"].fill(-1)
        samples["grip"][(b - 1) * 8 : b * 8] = i
        self.assertTrue(quiet_interval(samples, a, [i, 2, -1], 24))
        samples["hit"][9] = 4
        self.assertFalse(quiet_interval(samples, a, [i, 2, -1], 24))
        self.assertTrue(quiet_interval(samples, a, [i], 24))
        samples["quiet"][8] = 0
        self.assertFalse(quiet_interval(samples, a, [i], 24))
        self.assertEqual(physical_grip(samples, requests, a, b, i), (True, True))
        samples["opposed"][82, 1] = 0
        self.assertEqual(physical_grip(samples, requests, a, b, i), (True, False))
        samples["opposed"][82, 1] = 0.002
        samples["grip"][83] = 2
        self.assertEqual(physical_grip(samples, requests, a, b, i), (True, False))
        samples["grip"][83] = i
        requests["issue"][a, 3] = 0.018
        self.assertEqual(physical_grip(samples, requests, a, b, i), (False, True))

    def test_supported_high_regrasp_and_transverse_heading(self):
        from types import SimpleNamespace

        from local_grip import local_error
        from scoring import WallGeometry

        p = WallEnvConfig(558, "strong", (5, 2)).sample()
        e, ids = ideal(p)
        g = WallGeometry(p)
        k = 4
        i = ids[k]
        support = ids[k - 1]
        v = SimpleNamespace(e=e, params=p, remaining=9000)
        e.hand[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        e.hand[:3, 3] = e.pos[i] - [0, 15.5, 0]
        self.assertIsNone(local_error(v, g, k, i))
        e.pos[i, 0] += 2.45
        self.assertEqual(local_error(v, g, k, i)[0], support)
        e.on[i] = 0
        self.assertIsNone(local_error(v, g, k, i))
        e.on[i] = 1 << support
        e.touched = 1 << support
        self.assertIsNone(local_error(v, g, k, i))
        e.touched = 0
        e.on[ids[2]] = 0
        self.assertIsNone(local_error(v, g, k, i))
        e.on[ids[2]] = 1 << ids[1]
        self.assertIsNotNone(local_error(v, g, k, i))
        v.remaining = 8 * 204
        self.assertIsNone(local_error(v, g, k, i))

    def test_reject_adjacent_top_and_missing_alignment(self):
        from types import SimpleNamespace

        from local_grip import local_error
        from scoring import WallGeometry

        p = WallEnvConfig(558, "strong", (4, 4)).sample()
        e, ids = ideal(p)
        g = WallGeometry(p)
        i = ids[3]
        e.hand[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        e.hand[:3, 3] = e.pos[i] - [15.0, 0.0, 0.0]
        e.pos[i, 0] += 2.16
        v = SimpleNamespace(e=e, params=p, remaining=7000)
        self.assertIsNone(local_error(v, g, 3, i))
        e.hand[:3, 3] += [0.0, 14.0, 0.0]
        self.assertIsNone(local_error(v, g, 3, i))

    def test_only_exposed_unloaded_cell(self):
        from types import SimpleNamespace

        from local_grip import local_error
        from scoring import WallGeometry

        p = WallEnvConfig(558, "strong", (1, 1)).sample()
        e, ids = ideal(p)
        v = SimpleNamespace(e=e, params=p)
        g = WallGeometry(p)
        i, j = ids
        e.hand[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        e.hand[:3, 3] = e.pos[i] - [15.5, 0, 0]
        self.assertIsNone(local_error(v, g, 0, i))
        e.pos[i, 1] += 1.8
        self.assertIsNotNone(local_error(v, g, 0, i))
        e.on[j] = 1 << i
        self.assertIsNone(local_error(v, g, 0, i))
        e.on[j] = 1 << 16
        e.touched = 1 << j
        self.assertIsNone(local_error(v, g, 0, i))
        e.touched = 0
        e.grip = i
        self.assertIsNone(local_error(v, g, 0, i))
        e.grip = -1
        e.hand[:3, 3] -= np.array([25.0, 0.0, 0.0])
        self.assertIsNone(local_error(v, g, 0, i))


class SupportReinspectionTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        from fixture_driver import FixtureDriver
        from scoring import WallGeometry

        p = WallEnvConfig(1024, "strong", (5, 2)).sample()
        e, ids = ideal(p)
        a = FixtureDriver()
        a.geometry = g = WallGeometry(p)
        a.held = 4
        a.cell = 4
        a.i = i = ids[4]
        a.removing = a.repair = True
        a.phase = "lift"
        e.on[ids[1]] = 0
        a.current = g.inspect(e)
        self.assertEqual(a.current.issues[1], ("support",))
        e.on[ids[1]] = 1 << ids[0]
        e.grip = i
        e.opposed_ticks = 32
        e.touched = 1 << i
        e.pos[i, 2] += 38.0
        e.hand[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        e.hand[:3, 3] = e.pos[i] - [14.5, 0.0, 0.0]
        e.steady = np.full(len(e.pos), g.tol.settle - 1)
        self.a = a
        self.v = SimpleNamespace(e=e, tol=g.tol, i=200, remaining=8000)
        self.ids = ids

    def test_wait_recheck_and_replan(self):
        from unittest.mock import patch

        a, v = self.a, self.v
        with patch.object(a, "choose") as replan:
            self.assertTrue(a.reconsider_removal(v, raised=True))
            self.assertEqual(a.phase, "check_stack")
            replan.assert_not_called()
            v.e.steady += 1
            self.assertTrue(a.reconsider_removal(v, raised=True))
            replan.assert_called_once_with(v)
            self.assertEqual(a.top_rechecks[0]["recovered"], 1)

    def test_do_not_cancel_removal_on_drift(self):
        a, v = self.a, self.v
        self.assertTrue(a.reconsider_removal(v, raised=True))
        a.age = 15
        self.assertFalse(a.reconsider_removal(v, raised=True))
        v.e.steady += 1
        v.e.pos[self.ids[3], 0] += 3.5
        self.assertFalse(a.reconsider_removal(v, raised=True))
        v.e.pos[self.ids[3], 0] -= 3.5
        v.e.on[self.ids[1]] = 0
        self.assertFalse(a.reconsider_removal(v, raised=True))
        self.assertFalse(a.top_rechecks)


class LoadedColumnTests(unittest.TestCase):
    def test_chain_at_every_physics_tick(self):
        from audit_column import check_chain

        t = np.zeros(40, dtype=[("on", "u4", (8,))])
        t["on"][:, 3] = 1 << 16
        t["on"][:, 5] = 1 << 3
        t["on"][:, 2] = 1 << 5
        self.assertTrue(check_chain(t, [3, 5, 2]))
        self.assertFalse(check_chain(t, [3, 5, 5]))
        self.assertFalse(check_chain(t, [5, 3, 2]))
        t["on"][11, 2] = 1 << 3
        self.assertFalse(check_chain(t, [3, 5, 2]))
        t["on"][11, 2] = 1 << 5
        t["on"][15, 3] = 0
        self.assertFalse(check_chain(t, [3, 5, 2]))

    def test_pad_motion_without_jitter_credit(self):
        from audit_pad import check_pad

        ticks = np.zeros(
            24, dtype=[("hit", "u4"), ("grip", "i1"), ("max_load", "f4"), ("on", "u4", (8,))]
        )
        ticks["grip"] = -1
        ticks["on"][:, 1] = 1 << 16
        ticks["on"][:, 4] = 1 << 1
        ticks["hit"][8] = 1 << 1
        ticks["max_load"][8] = 0.13
        c = np.zeros(3, dtype=[("off", "u1")])
        p = np.zeros((4, 8, 7))
        p[-1, [1, 4], 0] = 0.002
        z = dict(controls=c, ticks=ticks, poses=p)
        op = dict(
            start=0,
            tick=3,
            body=1,
            axis=[1.0, 0.0],
            travel=2.0,
            planned=2.0,
            loaded=[4],
            support=None,
            kind="loaded",
            reason="reached",
        )
        self.assertTrue(check_pad(z, op)["verified_motion"])
        c["off"][0] = 1
        self.assertFalse(check_pad(z, op)["verified_motion"])
        c["off"][0] = 0
        ticks["hit"][10] = 1 << 4
        self.assertFalse(check_pad(z, op)["verified_motion"])
        ticks["hit"][10] = 0
        ticks["on"][10, 4] = 0
        self.assertFalse(check_pad(z, op)["verified_motion"])


class ConcurrentContacts(unittest.TestCase):
    def test_contact_order(self):
        from evidence import compare_contacts

        a = np.array(
            [(4, 1, 3, 0.0004), (4, 2, 3, 0.0001), (5, 1, 3, 0.0009)],
            dtype=[("tick", "i4"), ("a", "u1"), ("b", "u1"), ("impulse", "f4")],
        )
        compare_contacts(a, a[[1, 0, 2]])
        changed = a.copy()
        changed["impulse"][1] += 1e-7
        for other in (a[1:], a[:0], a[[0, 0, 2]], a[[0, 2, 1]], changed):
            with self.assertRaises(AssertionError):
                compare_contacts(a, other)


class OfflineInterval(unittest.TestCase):
    def setUp(self):
        self.p = WallEnvConfig(8888, "strong", (5, 1, 2)).sample()
        e, self.ids = ideal(self.p)
        self.raw = np.empty(DWELL, dtype=SAMPLE)
        self.raw[:] = (e.pos[:8], e.rot[:8], e.vel[:8], e.spin[:8], e.close_by[:8])
        self.tick = np.zeros(DWELL, dtype=[("on", "u4", (8,)), ("hit", "u4"), ("earned", "u1")])
        self.tick["on"] = e.on[:8]
        self.tick["earned"] = 255

    def check(self, raw=None, ticks=None):
        return verify_interval(
            self.p,
            self.raw if raw is None else raw,
            self.tick if ticks is None else ticks,
            vars(Tolerance()),
        )

    def test_dwell_every_tick(self):
        self.assertEqual(self.check()["ids"], self.ids)
        with self.assertRaisesRegex(ValueError, "720"):
            self.check(self.raw[1:], self.tick[1:])
        for key, bound in [("velocity", 10.0), ("spin", 0.2)]:
            with self.subTest(key):
                self.raw[key][356, self.ids[0], 0] = bound
                self.check()
                self.raw[key][356, self.ids[0], 0] = bound + 0.00001
                with self.assertRaisesRegex(ValueError, "speed"):
                    self.check()
                self.raw[key].fill(0)
        self.raw["hand_distance"][330, self.ids[2]] = 40.0
        self.check()
        self.raw["hand_distance"][330, self.ids[2]] = 39.999
        with self.assertRaisesRegex(ValueError, "withdrawal"):
            self.check()

    def test_one_tick_faults(self):
        for field, what in (("on", "support"), ("hit", "contact"), ("earned", "pickup")):
            with self.subTest(field):
                t = self.tick.copy()
                if field == "on":
                    t[field][553, self.ids[2]] = 1 << self.ids[0]
                elif field == "hit":
                    t[field][62] = 1 << self.ids[0]
                else:
                    t[field][4] = 255 ^ (1 << self.ids[4])
                with self.assertRaisesRegex(ValueError, what):
                    self.check(ticks=t)
        for body, shift, why in (
            (4, [2.05, 0.0, 0.0], "layer"),
            (5, [0.0, 1.0, 0.0], "face spacing"),
            (5, [0.0, 0.0, 2.02], "height"),
            (7, [3.2, 0.0, 0.0], "grid"),
        ):
            with self.subTest(why):
                raw = self.raw.copy()
                raw["pos"][157, self.ids[body]] += shift
                with self.assertRaisesRegex(ValueError, why):
                    self.check(raw)
        a = np.radians(5.1)
        c, s = np.cos(a), np.sin(a)
        self.raw["rot"][19, self.ids[1]] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "yaw"):
            self.check()

    def test_all_horizons(self):
        for n in range(1, 9):
            with self.subTest(n):
                p = WallEnvConfig(601234 + n, "strong", (1,) * n, regression=n == 1).sample()
                self.assertEqual(p.horizon, (15 + 30 * n) * 240)
                e, _ = ideal(p)
                for gap in (0, 1):
                    scorer = Score(p, e)
                    scorer.grasped = 255
                    scorer.ticks = p.horizon - 720 + gap
                    # Arbitrary takeover retains the first 291 valid samples.
                    for _ in range(291):
                        scorer.step(e)
                    self.assertEqual(scorer.dwell, 291)
                    for _ in range(429 - gap):
                        scorer.step(e)
                    self.assertEqual(scorer.end, "success" if not gap else "timeout")
                    self.assertEqual(scorer.ticks, p.horizon)


class MatrixTests(unittest.TestCase):
    def test_all_rows(self):
        cases, ranges = cases_and_ranges(build(0))
        self.assertEqual(len(cases), 8380)
        self.assertEqual(len(ranges), 92)
        held = [r for r in cases if r.suite == "qualification"]
        self.assertEqual(len(held), 8300)
        self.assertTrue(
            all(
                b - a == 100
                for k, (a, b) in ranges.items()
                if k.startswith(("distribution", "reset-", "takeover-", "recovery-", "nudge-"))
            )
        )
        reset = []
        for tier in SEVERITIES:
            a, b = ranges["reset-" + tier]
            reset.append([c.seed for c in cases[a:b]])
        self.assertTrue(all(s == reset[0] for s in reset))
        pilot, _ = cases_and_ranges(build(0, pilot=True, size=5))
        self.assertFalse({r.seed for r in held} & {r.seed for r in pilot})
        self.assertTrue(all(r.seed >= 1000000 for r in held))
        with self.assertRaises(ValueError):
            list(build(2, size=99))
        with self.assertRaises(ValueError):
            list(build(-1))


class MultiBodyTests(unittest.TestCase):
    def state(self, heights, tier="strong"):
        from types import SimpleNamespace

        from scoring import WallGeometry

        p = WallEnvConfig(918, tier, heights).sample()
        e, ids = ideal(p)
        g = WallGeometry(p)
        v = SimpleNamespace(
            e=e,
            params=p,
            i=540,
            mass=np.full(16, 12.0),
            tol=g.tol,
            remaining=p.horizon,
            close=True,
            jaw=11.0,
            hand_table=False,
            dq=np.zeros(5),
            last=np.zeros(5),
            history=[],
            recent_hits=0,
            side_loads={},
            recent_support=tuple(e.on[:8]),
            recent_opposition=False,
            pad_peak=e.load,
        )
        return v, g, ids

    def test_row_requires_an_actual_violation(self):
        from row_contact import RowContact

        v, g, (a, b, i) = self.state((1, 1, 1))
        v.e.grip = i
        v.e.opposed_ticks = 16
        v.e.touched = 1 << i
        v.e.pos[i, 1] -= 7.0
        v.e.pos[[a, b], 1] -= 1.95

        def ready():
            return RowContact.prepare(v, g, 2, i, b, -1.0)

        self.assertIsNone(ready())
        v.e.pos[[a, b], 1] -= 1.85
        v.e.opposed_ticks = 7
        self.assertIsNone(ready())
        v.e.opposed_ticks = 16
        op = ready()
        self.assertIsNotNone(op)
        self.assertEqual(op.ids, [b, a])
        self.assertAlmostEqual(op.distance, 3.8)
        op.update(v)
        self.assertLessEqual(op.max_step, 0.5)
        v.recent_hits = 1 << a
        _, ok = op.update(v)
        self.assertFalse(ok)
        self.assertEqual(op.reason, "jaw on row")
        v.recent_hits = 0
        v.recent_support = list(v.recent_support)
        v.recent_support[a] = 0
        op = ready()
        self.assertFalse(op.update(v)[1])
        self.assertEqual(op.reason, "row lost support")

    def test_each_pad_uses_its_own_separating_axis(self):
        from clearance import part_margin

        vertices = np.array(
            [[-1.0, 19.0, -1.0], [1.0, 22.0, 1.0], [-1.0, -1.0, 18.0], [1.0, 1.0, 24.0]]
        )
        centers = np.zeros((1, 3))
        orientations = np.eye(3)[None, :, :]
        self.assertLess(part_margin(vertices, (0,), centers, orientations), 0.0)
        self.assertAlmostEqual(part_margin(vertices, (0, 2), centers, orientations), 3.5)
        vertices[2, 2] = 14.6
        self.assertAlmostEqual(part_margin(vertices, (0, 2), centers, orientations), 0.1)
        vertices[2, 2] = 12.0
        self.assertLess(part_margin(vertices, (0, 2), centers, orientations), 0.0)
        self.assertLess(part_margin(vertices, (), centers, orientations), 0.0)

    def test_sequence_does_not_press_through_a_closed_interface(self):
        from seam import sequence

        self.assertIsNone(sequence([1.25, 0.32]))
        self.assertIsNone(sequence([2.20, 0.99]))
        self.assertIsNone(sequence([0.7, 1.0, 2.0, 2.3]))
        for gaps in ([0.75, 1.64, 1.11], [0.66, 1.35, 2.04], [0.7, 1.39, 2.19]):
            plan = sequence(gaps)
            self.assertIsNotNone(plan)
            self.assertTrue(np.all(np.diff(plan) >= 0))
            self.assertTrue(np.all(np.asarray(gaps) - plan >= 0.03))
            self.assertTrue(np.all(np.asarray(gaps) - plan <= 0.60))
            self.assertTrue(
                all(step >= 0.48 - 1e-8 for step in np.diff(np.r_[0.0, plan]) if step > 0.0)
            )

    def test_continuation_rechecks_tool_history_and_friction(self):
        from types import SimpleNamespace

        from end_slide import EndPlan, continuing_grip
        from geometry import fk

        p = WallEnvConfig(724, "strong", (4, 3)).sample()
        e, ids = ideal(p)
        k = 1
        i = ids[6]
        plan = EndPlan(k, ids[1:3], ids[5], i, 0.0, 1.0, 0.0)
        e.grip = i
        e.opposed_ticks = 180
        e.load[i] = np.array([6.1, 6.2]) / 240
        off = np.array([-13.8, -14.75, -0.6])
        q = np.array([0.0, -50.0, 35.0, 80.0, 0.0])
        mat = fk(p.dynamics.base, q)
        history = []
        for _ in range(16):
            positions = e.pos.copy()
            positions[i] = mat[:3, 3] + mat[:3, :3] @ off
            history.append((None, q, True, i, None, positions))
        v = SimpleNamespace(params=p, e=e, mass=np.full(8, 13.0), history=history)
        self.assertTrue(continuing_grip(v, plan, off, 0.14))
        self.assertFalse(continuing_grip(v, plan, off, 2.0))
        history[1][-1][i, 0] += 0.9
        self.assertFalse(continuing_grip(v, plan, off, 0.14))
        history[1][-1][i, 0] -= 0.9
        e.load[i, 0] = 0.12 / 240.0
        self.assertFalse(continuing_grip(v, plan, off, 0.14))
        e.load[i, 0] = 6.0 / 240
        e.opposed_ticks = 127
        self.assertFalse(continuing_grip(v, plan, off, 0.14))
        e.opposed_ticks = 190
        self.assertTrue(continuing_grip(v, plan, off, 0.14))
        self.assertFalse(continuing_grip(v, plan, off + [0.0, -0.35, 0.0], 0.14))

    def test_partial_gap_distinguishes_base_and_upper_levels(self):
        from scoring import TABLE_BIT
        from seam import correction, options

        v, g, ids = self.state((4, 3))
        e = v.e
        for idx in (2, 3, 6):
            e.pos[ids[idx]] = [108.0, 135.0 + idx * 20.0, 14.5]
            e.on[ids[idx]] = TABLE_BIT
        state = g.inspect(e)
        self.assertIsNone(correction(v, g, state))
        e.pos[ids[1], 1] += 0.90
        state = g.inspect(e)
        self.assertIn("gap", state.issues[5])
        self.assertEqual({u[0] for u in options(v, g, state)}, {1, 5})
        self.assertIsNone(correction(v, g, state, cell=0))
        self.assertEqual(correction(v, g, state, cell=1)[1], (ids[1],))
        e.pos[ids[0], 1] += 0.90
        state = g.inspect(e)
        self.assertEqual({u[0] for u in options(v, g, state)}, {0, 4})
        self.assertEqual(correction(v, g, state, cell=0)[1], (ids[0], ids[1]))
        e.on[ids[5]] = 0
        self.assertIsNone(correction(v, g, g.inspect(e)))

    def test_both_loaded_axes_and_drift(self):
        from column import goal
        from end_slide import request

        v, g, (lower, upper, neighbor) = self.state((2, 1))
        v.e.pos[[lower, upper], 0] -= 3.4
        s = g.inspect(v.e)
        self.assertIsNone(request(v, g, s))
        self.assertEqual(goal(v, g, s)[1], (lower, upper))
        v.e.pos[[lower, upper], 0] += 3.4
        v.e.pos[[lower, upper], 1] += 3.4
        s = g.inspect(v.e)
        self.assertIsNone(goal(v, g, s))
        self.assertEqual(request(v, g, s)[2], neighbor)
        self.assertAlmostEqual(request(v, g, s)[-1], 3.4)
        v.e.pos[upper, 1] += 0.8
        v.e.on[upper] = 0
        self.assertIsNone(request(v, g, g.inspect(v.e)))

    def test_outer_hold_requires_clear_hand(self):
        from fixture_driver import FixtureDriver

        v, g, ids = self.state((1, 4), "moderate")
        actor = FixtureDriver()
        v.history = [(v.last.copy(), None, True, -1, None, None, 0)] * 5
        status = g.inspect(v.e)
        self.assertTrue(actor.can_wait_clear(v, status, enter=True))
        v.e.close_by[ids[-1]] = v.tol.clear + 1.0
        self.assertFalse(actor.can_wait_clear(v, status, enter=True))
        v.e.close_by[ids[-1]] = v.tol.clear + 4.0
        v.recent_hits = 1 << ids[0]
        self.assertFalse(actor.can_wait_clear(v, status))
        v.recent_hits = 0
        v.close = False
        self.assertFalse(actor.can_wait_clear(v, status))


if __name__ == "__main__":
    unittest.main()
