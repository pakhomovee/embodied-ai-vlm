"""Behavioral tests for isolated teacher queries on real simulator snapshots."""

import pickle
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from environment import Action, WallCopyTask, WallEnvConfig
from expert import Expert
from query_check import assert_same, fingerprint
from supervision import label_only


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.w = WallCopyTask(WallEnvConfig(82000, "strong"))
        self.expert = Expert()

    def test_original_launch_regression(self):
        # Original wall-147 issued command. Its continuing and fresh
        # teachers disagreed by 4.095 degrees after this physical prefix.
        prior = Action(
            np.array(
                [
                    7.22543712539004,
                    -63.496294299398926,
                    80.51932647618062,
                    52.285250688823034,
                    14.399470548508855,
                ]
            ),
            False,
        )
        start = self.w.state()
        self.expert.decide(start)
        self.w.step(prior, expert=True)
        snapshot = self.w.state()
        expected = Expert().decide(snapshot)
        self.assertEqual(snapshot.i, 1)
        self.assertEqual(snapshot.history[-1][2], False)
        self.assertIsNone(expected.stop)
        other = WallCopyTask(WallEnvConfig(207178, "large", (2, 1)))
        self.expert.decide(other.state())
        copied = pickle.loads(pickle.dumps(snapshot, protocol=5))
        assert_same(expected, self.expert.decide(copied), 1)
        self.expert.decide(start)
        assert_same(expected, self.expert.decide(snapshot), 1)
        np.testing.assert_array_equal(self.expert.act(snapshot).arm, expected.action.arm)
        with self.assertRaises((AttributeError, FrozenInstanceError, TypeError)):
            self.expert.phase = "carry"

    def test_label_does_not_execute_or_replace_student_action(self):
        w = self.w
        # The actual history is produced entirely by an independent policy.
        for index in range(15):
            state = w.state()
            cmd = state.last.copy()
            cmd[index % 4] += (-1.0) ** index * 0.23
            student = state.action(cmd, index in (5, 6))
            if index in (3, 8, 14):
                prior = fingerprint(state)
                before = (w.sim.tick, w.i, w.score.ticks, w.jaw_target, w.motor.nclip, w.motor.off)
                queue = tuple(u.copy() for u in w.motor.queue)
                target = label_only(state)
                self.assertIsNotNone(target)
                self.assertFalse(target.arm.flags.writeable)
                self.assertEqual(fingerprint(state), prior)
                self.assertEqual(
                    before, (w.sim.tick, w.i, w.score.ticks, w.jaw_target, w.motor.nclip, w.motor.off)
                )
                self.assertEqual(fingerprint(w.state()), prior)
                np.testing.assert_array_equal(queue, list(w.motor.queue))
                out = self.expert.decide(state)
                np.testing.assert_array_equal(out.action.arm, target.arm)
                self.assertEqual(out.action.close, target.close)
            w.step(student)
            actual = w.history[-1]
            np.testing.assert_allclose(actual[0], student.arm * w.motor.g + w.motor.c, atol=1e-9)
            self.assertEqual(actual[2], student.close)

    def test_repeated_queries_and_stale_observations(self):
        w = self.w
        old = {}
        for _ in range(135):
            v = w.state()
            out = self.expert.decide(v)
            self.assertFalse(out.stop)
            if out.phase not in old:
                old[out.phase] = (v, fingerprint(v), out)
            assert_same(out, Expert().decide(v), v.i)
            w.step(out.action, expert=True)
        for v, key, out in reversed(list(old.values())):
            self.assertEqual(fingerprint(v), key)
            assert_same(out, self.expert.decide(v), v.i)
            self.assertEqual(fingerprint(v), key)
        self.assertIn("launch", old)
        self.assertGreaterEqual(len(old), 4)

    def test_audit_ignores_prefix_and_detects_changed_label(self):
        from evidence import Recorder
        from query_check import verify_pairs
        from telemetry import Rollout

        rec = Recorder(poses=False)
        w = WallCopyTask(WallEnvConfig(42, "strong", (2, 1)), recorder=rec)
        w.step(w.state().action(w.last, False))
        actor = Rollout(verify_calls=True)
        for _ in range(5):
            at = w.i
            act = actor.act(w.state())
            actor.mark_issued(at, act)
            rec.phase, rec.cell, rec.body = actor.phase, actor.cell, actor.i
            w.step(act, expert=True)
        row = dict(triggered=True, handoff=1, queries=actor.query_summary())
        controls = rec.c[: w.i].copy()
        self.assertEqual(row["queries"]["fresh_comparisons"], 5)
        verify_pairs(row, controls)
        controls[0]["close"] ^= 1
        verify_pairs(row, controls)
        for name in ("reported", "close", "cell", "body", "phase"):
            corrupted = controls.copy()
            if name == "reported":
                corrupted[2][name][2] += 0.00001
            elif name == "phase":
                corrupted[2][name] = b"dummy"
            else:
                corrupted[2][name] ^= 1
            with self.assertRaises(ValueError):
                verify_pairs(row, corrupted)

    def test_different_unseen_innovations_same_label(self):
        w = self.w
        for _ in range(20):
            w.step(self.expert.act(w.state()), expert=True)
        # Reproduce the exact executed prefix without a query on the
        # second simulator. The future private innovations differ.
        other = WallCopyTask(w.p, noise_seed=w.noise_seed, motor_tail=(w.i, 18))
        d = w.p.dynamics
        for issue, _, close, *_ in w.history:
            other.step(Action((issue - d.offset) / d.gain, close), expert=True)
        self.assertFalse(np.array_equal(w.motor.raw[w.i :], other.motor.raw[w.i :]))
        np.testing.assert_array_equal(w.e.pos, other.e.pos)
        assert_same(self.expert.decide(w.state()), Expert().decide(other.state()), w.i)


class HandoffTests(unittest.TestCase):
    def test_dwell_trigger_has_no_source_cube(self):
        from types import SimpleNamespace

        from environment import Action
        from handoffs import Prefix
        from scoring import DWELL

        record = SimpleNamespace(phase="finish", i=-1, cell=-1, age=0)
        w = SimpleNamespace(score=SimpleNamespace(dwell=209))
        state = SimpleNamespace(e=SimpleNamespace(grip=-1), i=87, remaining=510, jaw=44.0, close=False)
        fixture = Prefix("finish", 1)
        cmd = Action(np.zeros(5), False)
        self.assertFalse(fixture.control(w, record, state, cmd)[1])
        w.score.dwell = 210
        self.assertTrue(fixture.control(w, record, state, cmd)[1])
        self.assertEqual(fixture.handoff, 87)
        self.assertEqual(fixture.evidence["minimum_remaining_ticks"], DWELL - 210)
        self.assertIsNone(fixture.evidence["position"])
        self.assertIsNone(fixture.evidence["relative"])
        self.assertIsNone(fixture.rejected)


class GeometryTests(unittest.TestCase):
    def test_offset_base_needs_stationary_open_gripper(self):
        from types import SimpleNamespace

        from local_grip import local_error
        from scoring import WallGeometry
        from test_wall import ideal

        p = WallEnvConfig(558, "strong", (1, 1)).sample()
        e, ids = ideal(p)
        i, j = ids
        e.pos[i, 1] += 1.6
        g = WallGeometry(p)
        e.hand[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        e.hand[:3, 3] = e.pos[i] - [15.5, 11.2, 0.0]
        h = (None, None, False, -1, e.hand[:3, 3].copy())
        v = SimpleNamespace(e=e, params=p, history=(h,) * 4, dq=np.zeros(5))
        self.assertIsNone(local_error(v, g, 0, i))
        self.assertIsNotNone(local_error(v, g, 0, i, allow_edge=True))
        v.dq[3] = 35.0
        self.assertIsNone(local_error(v, g, 0, i, allow_edge=True))
        v.dq[3] = 0.0
        v.history = (h,) * 3
        self.assertIsNone(local_error(v, g, 0, i, allow_edge=True))

    def test_pinch_is_distinct_from_preparing_the_back_of_a_pad(self):
        from types import SimpleNamespace as Box

        from geometry import fk
        from pad import closing_on_cube

        d = Box(base=np.array([68.0, 4.0, 121.0]))
        q = np.array([15.0, -1.0, 40.0, 67.0, 22.0, 44.0])
        pose = fk(d.base, q)
        points = np.zeros((8, 3))
        h = (q[:5], q, False, -1, pose[:3, 3], points, 0, False)
        closing = (*h[:2], True, *h[3:])
        v = Box(params=Box(dynamics=d), close=True, history=(h, closing, closing))
        self.assertFalse(closing_on_cube(v))
        points[3] = pose[:3, 3] + pose[:3, :3] @ np.array([-19.0, 3.0, 9.0])
        self.assertTrue(closing_on_cube(v))
        v.history = (closing,) * 21
        self.assertFalse(closing_on_cube(v))

    def test_top_pickup_reserves_room_for_elbow(self):
        from types import SimpleNamespace

        from geometry import ik
        from mount import top_pitch

        d = SimpleNamespace(base=np.array([69.0, -6.0, 122.0]), bias=np.zeros(5))
        v = SimpleNamespace(
            params=SimpleNamespace(dynamics=d), upper=np.array([110.0, 100.0, 97.0, 92.0, 150.0])
        )
        yaw = np.radians(16.0)
        near = np.array([126.0, -141.0, 14.5])
        wide = np.array([232.0, -154.0, 14.5])
        start = ik(d.base, near, yaw, 25.0, 0.0, 3.0, np.radians(15.0))[0]
        self.assertGreater(start[2], 70.0)
        tip = top_pitch(v, near, yaw, 25.0, 0.0)
        self.assertLessEqual(ik(d.base, near, yaw, 25.0, 0.0, 3.0, tip)[0][2], 55.0)
        self.assertEqual(top_pitch(v, wide, yaw, 25.0, 0.0), np.radians(15.0))

    def test_batch_matches_scalar_kinematics(self):
        from geometry import ik
        from tilted_patch import batch_ik

        rng = np.random.default_rng(17)
        xy = rng.uniform([131.0, -170.0, 25.0], [285.0, 190.0, 130.0], size=(512, 3))
        yaw = rng.uniform(-3, 3, len(xy))
        tip = rng.uniform(0.1, 1.15, len(xy))
        base = np.array([55.0, 2.0, 114.0])
        for off in [np.array([-12.4, -1.62, -25.2]), np.array([-14.55, 10.6, 2.0])]:
            a, b = batch_ik(base, xy, yaw, off, tip)
            direct = [ik(base, pt, y, -off[0], off[1], off[2], t) for pt, y, t in zip(xy, yaw, tip)]
            np.testing.assert_allclose(a, [x[0] for x in direct], rtol=0, atol=2.0e-10)
            np.testing.assert_allclose(b, [x[1] for x in direct], rtol=0, atol=2.0e-10)


if __name__ == "__main__":
    unittest.main()
