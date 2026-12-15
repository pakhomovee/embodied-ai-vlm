import unittest

import numpy as np

from scripts.generate_multitask_bc import jobs
from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.expert_bc import episode_settings, feasible_command, report


class ExpertBcTests(unittest.TestCase):
    def test_quota_and_seed_ranges(self):
        schedule = list(jobs(1000, 4000000))
        self.assertEqual(len({job[2]+k*10000 for job in schedule for k in range(10)}), 30000)
        for task in ("lift", "stack", "sort"):
            flags = np.array([row[3:] for row in schedule if row[0] == task])
            np.testing.assert_array_equal(flags.sum(0), [250, 250])
            self.assertEqual(len(np.unique(flags, axis=0)), 4)

    def test_independent_randomization(self):
        base = compose_run("sort_env")
        arms = ("left", "right")
        cfg, a, b, mounts = episode_settings(base, arms, 88, False, False)
        other, _, _, other_mounts = episode_settings(base, arms, 88, True, False)
        self.assertEqual(other_mounts, mounts)
        self.assertEqual(cfg.setup.scene, other.setup.scene)
        self.assertEqual(other.setup.arm, base.setup.arm)
        for i, side in enumerate(arms):
            key = side + "_home_deg"
            np.testing.assert_allclose(cfg.setup.arm[key], a[i]*np.array(base.setup.arm[key])+b[i])
        default, a2, b2, offsets = episode_settings(base, arms, 88, False, True)
        self.assertEqual(default.setup.scene, base.setup.scene)
        self.assertTrue(all(not any(v) for v in offsets.values()))
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)

    def test_reported_and_physical_limits(self):
        targets = JointTargets(**compose_run("training").targets)
        previous = np.array([[0., 0., 0., 93., 0., 40.]], np.float32)
        proposed = np.array([[3., 0., 0., 94.99, 0., 37.]], np.float32)
        a = np.array([[.98, 1, 1, 1, 1]])
        b = np.array([[0., 0., 0., -1., 0.]])
        q = feasible_command(proposed, previous, targets, a, b)
        u = report(q, a, b)
        self.assertTrue((abs(u-report(previous, a, b)) <= targets.slew+1e-5).all())
        self.assertTrue((u <= targets.upper).all())
        self.assertEqual(u[0, 5], 37.)
        np.testing.assert_allclose(q[0, [0, 3]], [2.94, 93.99], atol=1e-5)
