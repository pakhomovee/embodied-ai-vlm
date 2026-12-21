import unittest

import numpy as np

from so101.config import compose_run
from so101.simulator.sort_env import SortEnv
from so101.simulator.timing import (
    CameraBuffer,
    Schedule,
    bootstrap,
    recorded_runs,
    schedule_for,
    stress,
)


class TimingTests(unittest.TestCase):
    def test_records(self):
        for task, expected in [
            ("sort", [1315, 890, 893]),
            ("lift", [2735, 1765]),
            ("stack", [2451, 1660]),
        ]:
            traces = recorded_runs(task)
            counts = sum(
                (np.diff(t.sources, axis=0) == 0).sum(axis=0) for t in traces.values()
            )
            np.testing.assert_array_equal(counts, expected)

    def test_simultaneous_and_asynchronous(self):
        for profile in ("ta_statistical", "stress_test", "demo_estimated"):
            config = compose_run("sort_env", [f"camera_timing.profile={profile}"])
            a = schedule_for(config, "sort", 42)
            b = schedule_for(config, "sort", 42)
            self.assertEqual(len(a.clock), config.max_steps + 1)
            np.testing.assert_array_equal(a.sources, b.sources)
            self.assertTrue(np.any(a.sources[:, 0] != a.sources[:, 1]))
            self.assertFalse(
                np.array_equal(a.sources, schedule_for(config, "sort", 77).sources)
            )

    def test_stale_splice(self):
        for seed in range(20):
            trace = bootstrap(recorded_runs("lift"), seed, 1500, 10)
            dropped = stress(trace, seed, 1.0)
            self.assertLessEqual(np.max(dropped.clock[:, :1] - dropped.sources), 400000)
            fresh = np.diff(dropped.sources, axis=0) != 0
            self.assertFalse(np.any(fresh & (np.diff(trace.sources, axis=0) == 0)))

    def test_invalid_profiles(self):
        self.assertIsNone(schedule_for(compose_run("lift_env"), "lift", 0))
        cfg = compose_run(
            "sort_env", ["camera_timing.profile=ta_recorded", "camera_timing.run=1"]
        )
        with self.assertRaises(ValueError):
            schedule_for(cfg, "sort", 0)
        with self.assertRaises(ValueError):
            CameraBuffer(recorded_runs("sort")[16], 240, -1)

    def test_negative_history_and_time_order(self):
        trace = Schedule(
            ("front", "wrist"),
            np.array([[-10, 0, 500], [9000, 10000, 11000], [19000, 20000, 21000]]),
            np.array([[-600, -70], [-600, 8600], [15000, 8600]]),
            None,
        )
        buf = CameraBuffer(trace, 1000, 1)
        calls = []
        for i in range(21):

            def render(views, tick=i):
                calls.append((tick, views))
                return {v: np.array([tick]) for v in views}

            buf.capture(i, render)
            if i % 10 == 0:
                buf.select(i // 10)
                x = buf.images()
                self.assertEqual(x["front"][0], 0 if i < 20 else 14)
                self.assertEqual(x["wrist"][0], 0 if not i else 7)
                x["front"][0] = 99
                self.assertNotEqual(buf.images()["front"][0], 99)
        self.assertEqual(
            calls, [(0, ("front", "wrist")), (7, ("wrist",)), (14, ("front",))]
        )
        self.assertFalse(buf.pending)

    def test_sort_real_render(self):
        env = SortEnv(
            compose_run(
                "sort_env",
                [
                    "setup=station_8490",
                    "camera_timing.profile=ta_recorded",
                    "camera_timing.run=16",
                    "max_steps=3",
                ],
            )
        )
        try:
            obs, info = env.reset(seed=8)
            self.assertEqual(info["camera_timing"]["index"], 0)
            for i in range(1, 4):
                command = np.concatenate(list(obs["state"].values()))
                prev = obs["images"]
                obs, _, _, truncated, info = env.step(command)
                self.assertEqual(truncated, i == 3)
                for role, meta in info["camera_timing"]["views"].items():
                    if meta["reused"]:
                        np.testing.assert_array_equal(prev[role], obs["images"][role])
                    np.testing.assert_array_equal(
                        obs["images"][role], env.inspect_images().raw_camera[role]
                    )
                self.assertEqual(info["writes_completed"], 2)
                self.assertEqual(
                    info["physics_ticks"], env.camera_buffer.measure_ticks[i]
                )
            _, reset = env.reset(seed=8)
            self.assertEqual(reset["camera_timing"]["index"], 0)
        finally:
            env.close()
