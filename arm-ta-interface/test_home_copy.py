"""Hardware-free tests of the home Luca entry, task selector and command path."""
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import run
from home_luca.tower import PROMPT, START, StopMotion, station_policy

ta = run.console
SIDE = run.SIDE
SPANS = [2697, 2382, 2197, 2334, 4095]


class HomeCopyAdapterTest(unittest.TestCase):
    def setUp(self):
        run.configure(luca=True)
        self.args = run.parse_args(["--luca", "--port", "/dev/null", "--phone", "Phone", "--wrist", "Wrist"])
        self.ctl = run.HomeController(self.args)
        self.phone = np.full((720, 1280, 3), 180, np.uint8)
        for x, y in station_policy().phone.marks.round().astype(int):
            self.phone[y-15:y+15, x-15:x+15] = 0
        self.wrist = np.full((480, 640, 3), (90, 120, 150), np.uint8)
        self.scale = ta.normalized_scale(SPANS)
        self.addCleanup(run.configure)

    def frames(self):
        now = time.monotonic()
        self.ctl.frames = {"Phone": (now, self.phone), "Wrist": (now, self.wrist)}

    def observation(self, state):
        self.frames()
        return dict(task=dict(prompt=PROMPT, name="tower"), images=self.ctl.images("tower"),
                    state={SIDE: state})

    def test_rejection_logged_on_stop(self):
        adapter = self.ctl.policy
        adapter.reset("tower")
        observation = self.observation(np.array(START))
        adapter.get_action(observation)
        tower = adapter.policy.tower
        tower.controller.log.append("rejected blue: outline")
        with (patch.object(ta.Controller, "action", side_effect=StopMotion("stopped")),
              patch.object(ta, "log_run") as log, self.assertRaises(StopMotion)):
            self.ctl.action(observation, 1)
        log.assert_called_once_with("home_copy", phase=tower.controller.phase, message="rejected blue: outline")
        self.assertEqual(tower.reported, 1)

    def test_selection(self):
        self.assertEqual(self.ctl.submission, run.LUCA_POLICY)
        self.assertEqual(list(ta.TASKS), ["lift", "stack", "tower"])
        self.assertEqual(ta.TASKS["tower"].run_seconds, 195)
        self.assertIsNone(ta.TASKS["stack"].run_seconds)
        self.assertEqual(self.ctl.initial_task, "lift")
        for flags in (["--home-copy"], ["--luca", "--home-copy"]):
            ctl = run.HomeController(run.parse_args(flags))
            self.assertEqual(ctl.initial_task, "tower")
            self.assertEqual(ctl.submission, run.LUCA_POLICY)
        run.configure()
        self.assertEqual(list(ta.TASKS), ["lift", "stack"])
        self.assertEqual(run.parse_args([]).policy, run.POLICY)

    def test_switch_tasks_without_restarting(self):
        adapter = self.ctl.policy
        adapter.reset("lift")
        adapter.reset("tower")
        obs = self.observation(np.array(START))
        self.assertEqual(obs["images"]["front"].shape, (480, 640, 3))
        np.testing.assert_array_equal(obs["images"]["wrist"][0, 0], [150, 120, 90])
        adapter.get_action(obs)
        obs["task"]["prompt"] = ta.TASKS["stack"].prompt
        with self.assertRaisesRegex(ValueError, "Reset"):
            adapter.get_action(obs)
        adapter.reset("stack")
        self.assertIsNone(adapter.policy.tower)
        self.assertIsNone(adapter.policy.task)
        self.assertEqual(set(self.ctl.images("stack")), {"front", "wrist"})

    def test_readiness_and_steps(self):
        for normalized in (True, False):
            with self.subTest(normalized=normalized):
                ctl = self.ctl
                ctl.normalized = normalized
                ctl.policy.reset(task_name="tower", normalized=normalized)
                scale = self.scale if normalized else np.ones(6)
                ctl.scales = {SIDE: scale}
                ctl.policy.set_normalized_scales(ctl.scales)
                state = (np.array(START) / scale).astype(np.float32)
                result = ctl.action(self.observation(state), 1)
                np.testing.assert_array_equal(result[0], state)
                controller = ctl.policy.policy.tower.controller
                self.assertIsNone(controller.last)
                self.assertIsNotNone(controller.phone.last_marks)
                for _ in range(20):
                    result = ctl.action(self.observation(state), 1)
                    self.assertEqual(result.shape, (1, 6))
                    self.assertLessEqual(np.max(abs((result[0] - state) * scale)[:5]), 1.501)
                    state = result[0]
                state[0] += 12 / scale[0]
                with self.assertRaisesRegex(StopMotion, "8 degrees"):
                    ctl.action(self.observation(state), 1)

    def test_bad_readiness_inputs(self):
        adapter = self.ctl.policy
        adapter.reset("tower", normalized=True)
        obs = self.observation(np.array(START) / self.scale)
        with self.assertRaisesRegex(ValueError, "calibration"):
            adapter.get_action(obs)
        adapter.set_normalized_scales({SIDE: self.scale * [1, .5, 1, 1, 1, 1]})
        with self.assertRaisesRegex(StopMotion, "travel"):
            adapter.get_action(obs)
        adapter.reset("tower")
        with self.assertRaisesRegex(StopMotion, "starting pose"):
            adapter.get_action(self.observation(np.zeros(6)))
        with self.assertRaisesRegex(StopMotion, "reading"):
            adapter.get_action(self.observation(np.full(6, np.nan)))
        obs = self.observation(np.array(START))
        obs["images"]["front_t"] -= 1
        with self.assertRaisesRegex(StopMotion, "fresh"):
            adapter.get_action(obs)
        self.phone.fill(150)
        with self.assertRaisesRegex(StopMotion, "five phone marks"):
            adapter.get_action(self.observation(np.array(START)))
        self.ctl.set_submission(run.POLICY)
        with self.assertRaisesRegex(RuntimeError, "Luca"):
            self.ctl.execute_operation("check", "tower")

    def test_console_check_sends_nothing_and_completion_disconnects(self):
        ctl = self.ctl
        robot = Mock(is_calibrated=True)
        robot.calibration = {j: Mock(range_min=0, range_max=n)
                             for j, n in zip(ta.JOINTS, SPANS + [1343])}
        robot.bus.sync_read.return_value = dict.fromkeys(ta.JOINTS, 0)
        robot.bus.read.return_value = ta.GRIPPER_MAX_TORQUE
        robot.send_action.side_effect = lambda target: target

        def read():
            self.frames()
            return dict(zip([j + ".pos" for j in ta.JOINTS], np.array(START) / ctl.scales[SIDE]))

        def complete(policy, obs):
            policy.done = True
            return obs["state"]

        robot.get_observation.side_effect = read
        with (patch("lerobot.robots.make_robot_from_config", return_value=robot),
              patch.object(type(station_policy()), "act", complete)):
            self.frames()
            self.assertIn("passed", ctl.execute_operation("check", "tower"))
            robot.send_action.assert_not_called()
            self.frames()
            self.assertIn("confirmed", ctl.execute_operation("run", "tower"))
            self.assertTrue(robot.send_action.called)
            self.assertEqual(robot.bus.disconnect.call_count, 2)


if __name__ == "__main__":
    unittest.main()
