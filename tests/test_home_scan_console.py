"""TA console calibration tests, no cameras, serial port or Tk window."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from console.mt06_b import home_scan as scan


class Follower:
    def __init__(self):
        self.q = scan.START.copy()
        self.bus = self
        self.commands = []
        self.settings = {
            "Present_Temperature": 25,
            "Present_Voltage": 120,
            "Status": 0,
            "Torque_Enable": 0,
            "Goal_Time": 0,
            "Torque_Limit": 1000,
            "Max_Torque_Limit": 1000,
            "Goal_Velocity": 0,
        }
        self.calibration = {
            k: SimpleNamespace(**v)
            for k, v in scan.arm.read(scan.mac.D / "installed-home-right.json").items()
        }

    def sync_read(self, name, **kwargs):
        if name == "Goal_Position":
            return dict(zip(scan.ta.JOINTS, self.q, strict=True))
        return dict.fromkeys(scan.ta.JOINTS, self.settings[name])

    def sync_write(self, name, values, **kwargs):
        self.settings[name] = values["gripper"]

    def get_observation(self):
        return {
            k + ".pos": float(v) for k, v in zip(scan.ta.JOINTS, self.q, strict=True)
        }

    def enable_torque(self, joint):
        self.settings["Torque_Enable"] = 1

    def send_action(self, action):
        self.q = np.array([action[k + ".pos"] for k in scan.ta.JOINTS])
        self.commands.append(self.q)
        return action

    def disconnect(self, disable_torque):
        assert not disable_torque


class TestPositionSelection(unittest.TestCase):
    def test_new_registration_supersedes_selection_without_fallback(self):
        import os

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with self.assertRaisesRegex(ValueError, "No saved position"):
            scan.arm.scan_position(root)
        old = root / "session-old"
        new = root / "session-new"
        for session in (old, new):
            session.mkdir()
            (session / "settings.json").touch()
            for index in ("01", "02"):
                path = session / f"reference-{index}"
                path.mkdir()
                (path / "measurement.json").touch()
        os.utime(old / "settings.json", (1, 1))
        self.assertEqual(scan.arm.scan_position(root), new)
        scan.arm.remember_position(old, root)
        self.assertEqual(scan.arm.scan_position(root), old.resolve())
        os.utime(root / "selected.json", (2, 2))
        self.assertEqual(scan.arm.scan_position(root), new)
        (new / "reference-02" / "measurement.json").unlink()
        with self.assertRaisesRegex(ValueError, "needs two"):
            scan.arm.scan_position(root)


class TestScan(unittest.TestCase):
    def setUp(self):
        self.cfg = scan.arm.settings()
        self.cfg.update(board_pixels=np.zeros((54, 2)).tolist(), bar_mm=96)
        self.q = scan.START.copy()
        self.robot = Follower()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ctrl = scan.Controller(self.root, self.cfg, None)
        self.ctrl.open_robots = lambda sides, robots: robots.update(
            right_arm=self.robot
        )
        self.now = 0.0
        self.enterContext(
            patch.object(scan.time, "monotonic", side_effect=lambda: self.now)
        )
        self.enterContext(
            patch.object(self.ctrl.gate.latched, "wait", side_effect=self.wait)
        )
        self.enterContext(
            patch.object(
                scan.arm, "match", return_value=({}, np.zeros((2, 2, 3), np.uint8))
            )
        )
        self.wait(0.0)

    def wait(self, delay):
        self.now += delay
        for path in scan.PORTS.values():
            self.ctrl.frames[path] = (self.now, np.zeros((2, 2, 3), np.uint8))

    def timed_setup(self, *, timed=True):
        self.robot.q = scan.pos.TARGET.copy()
        self.cfg.update(
            position_start=self.robot.q.tolist(),
            position_residual=[5, 1, 1],
            five_seconds=timed,
        )
        self.enterContext(
            patch.object(scan, "verify_sighting", return_value={"delta_mm": [5, 1, 1]})
        )
        self.enterContext(
            patch.object(scan, "check_saved_front", return_value=(26, 0.15))
        )
        self.ctrl.execute_operation("check", "lift")
        return self.enterContext(patch.object(scan.ta, "log_run"))

    def test_home_ta_trajectory(self):
        q = scan.pos.TARGET.copy()
        self.robot.q = q.copy()
        self.cfg.update(
            ta_scan=True, position_start=q.tolist(), position_residual=[5, 1, 1]
        )
        with (
            patch.object(scan, "verify_sighting", return_value={"delta_mm": [5, 1, 1]}),
            patch.object(scan, "check_saved_front", return_value=(26, 0.15)),
        ):
            self.ctrl.execute_operation("check", "lift")
            self.assertFalse(self.robot.commands)
            self.ctrl.execute_operation("run", "lift")
        self.assertTrue(self.ctrl.complete)
        self.assertEqual(self.robot.settings["Torque_Limit"], scan.LIMIT)
        self.assertEqual(self.robot.settings["Goal_Velocity"], scan.SPEED)
        self.assertEqual(len(list(self.root.glob("pose-*/front.png"))), 9)
        self.assertEqual(len(list(self.root.glob("pose-*/wrist.png"))), 9)
        np.testing.assert_allclose(
            [r[0][:5] for r in self.ctrl.sweep.frames], scan.arm.c.VIEWS, atol=1e-6
        )
        np.testing.assert_allclose(self.robot.q, q)
        self.assertLessEqual(
            abs(np.diff(self.robot.commands, axis=0)).max(),
            scan.arm.c.TA_SCAN.step_deg + 1e-6,
        )

    def test_home_ta_completes_with_frozen_feedback(self):
        q = scan.pos.TARGET.copy()
        self.cfg.update(ta_scan=True, position_start=q.tolist())
        targets, _ = scan.plan(q, self.cfg)
        sweep = scan.HomeTASweep(q, targets, self.cfg, 0.0)
        image = np.zeros((2, 2, 3), np.uint8)
        for i in range(1, int(30 * scan.arm.c.TA_SCAN.timeout_s)):
            sweep.advance(q, i / 30, image, i / 30)
            if sweep.done:
                break
        self.assertTrue(sweep.done)
        np.testing.assert_allclose(
            [frame[2][:5] for frame in sweep.frames], scan.arm.c.VIEWS, atol=1e-6
        )
        for measured, *_ in sweep.frames:
            np.testing.assert_array_equal(measured, q)

    def test_home_ta_preserves_checked_torque_during_nine_views(self):
        self.cfg.update(ta_scan=True, ta_torque=True)
        self.robot.settings["Torque_Limit"] = 350
        self.timed_setup(timed=False)
        with patch.object(
            self.robot, "sync_write", wraps=self.robot.sync_write
        ) as writes:
            self.ctrl.execute_operation("run", "lift")
        self.assertEqual(len(self.ctrl.samples), 9)
        self.assertEqual(
            [call.args[0] for call in writes.call_args_list], ["Goal_Velocity"]
        )
        self.assertEqual(self.robot.settings["Torque_Limit"], 350)

    def test_home_ta_rechecks_torque_before_nine_views(self):
        self.cfg.update(ta_scan=True, ta_torque=True)
        self.timed_setup(timed=False)
        self.robot.settings["Torque_Limit"] = 100
        with patch.object(self.robot, "sync_write") as writes:
            with self.assertRaisesRegex(RuntimeError, "Torque limits changed"):
                self.ctrl.execute_operation("run", "lift")
            writes.assert_not_called()
        self.assertFalse(self.robot.commands)

    def test_ta_preserves_runtime_limits(self):
        self.cfg["ta_torque"] = True
        self.robot.settings["Torque_Limit"] = 350
        self.timed_setup()
        with patch.object(
            self.robot, "sync_write", wraps=self.robot.sync_write
        ) as writes:
            self.ctrl.execute_operation("run", "lift")
        self.assertEqual(
            [call.args[0] for call in writes.call_args_list], ["Goal_Velocity"]
        )
        self.assertEqual(self.robot.settings["Torque_Limit"], 350)

    def test_ta_rejects_changed_limits_before_writes(self):
        self.cfg["ta_torque"] = True
        self.robot.settings["Torque_Limit"] = 100
        self.timed_setup()
        self.robot.settings["Torque_Limit"] = 1000
        with patch.object(self.robot, "sync_write") as writes:
            with self.assertRaisesRegex(RuntimeError, "Torque limits changed"):
                self.ctrl.execute_operation("run", "lift")
            writes.assert_not_called()
        self.assertEqual(self.robot.commands, [])

    def test_timed_scan(self):
        log = self.timed_setup()
        timestamps = []
        send = self.robot.send_action

        def record(action):
            timestamps.append(self.now)
            return send(action)

        self.robot.send_action = record
        result = self.ctrl.execute_operation("run", "lift")
        self.assertIn("Timed scan ended", result)
        self.assertGreater(timestamps[-1], 4.9)
        self.assertLess(max(timestamps), 5)
        self.assertFalse(self.ctrl.sweep.done)
        self.assertTrue(
            any(c.args[0] == "timed_scan_limit" for c in log.call_args_list)
        )
        self.assertEqual(self.robot.settings["Torque_Enable"], 1)

    def test_timed_scan_stall_first(self):
        log = self.timed_setup()
        self.robot.send_action = lambda action: action
        with self.assertRaisesRegex(RuntimeError, "stalled.*elbow_flex"):
            self.ctrl.execute_operation("run", "lift")
        self.assertLess(self.now, 5)
        self.assertFalse(self.ctrl.complete)
        tracking = [
            c.kwargs for c in log.call_args_list if c.args[0] == "calibration_tracking"
        ]
        self.assertGreater(tracking[-1]["lag_s"][2], 0.35)

    def test_health_logs_offending_readings(self):
        original = self.robot.sync_read

        def read(name, **kwargs):
            values = original(name, **kwargs)
            if name == "Present_Voltage":
                values["elbow_flex"] = 109
            if name == "Present_Temperature":
                values["wrist_flex"] = 48
            return values

        self.robot.sync_read = read
        with (
            patch.object(scan.ta, "log_run") as log,
            self.assertRaisesRegex(
                RuntimeError, "elbow_flex 10.9 V.*wrist_flex 12.0 V, 48 °C"
            ),
        ):
            self.ctrl.health(self.robot, False)
        self.assertEqual(log.call_args.kwargs["voltage_tenths"][2], 109)
        self.assertEqual(log.call_args.kwargs["temperature_c"][3], 48)
        self.assertEqual(self.robot.commands, [])

    def test_controller(self):
        self.ctrl.execute_operation("check", "lift")
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.robot.settings["Torque_Enable"], 0)
        self.ctrl.execute_operation("run", "lift")
        self.assertTrue(self.ctrl.complete)
        self.assertEqual(len(self.ctrl.samples), 12)
        commands = np.array(self.robot.commands)
        self.assertLessEqual(abs(np.diff(commands, axis=0)).max(), 0.171)
        np.testing.assert_allclose(commands[-1], self.q)
        np.testing.assert_allclose(commands[:, 5], self.q[5])
        self.assertEqual(self.robot.settings["Torque_Enable"], 1)

    def test_wrist_rotation_limit(self):
        row = {"rms_px": 1.44, "distance_mm": 9.28, "angle_deg": 4.0}
        with patch.object(scan.pos, "observe", return_value=(None, row, "")):
            self.assertIs(scan.verify_sighting(None, self.q, None, self.cfg), row)
            row["angle_deg"] = 4.001
            with self.assertRaisesRegex(RuntimeError, "max 4°"):
                scan.verify_sighting(None, self.q, None, self.cfg)

    def test_saved_overhead_partial_view(self):
        image = np.full((300, 400, 3), 220, np.uint8)
        for i, j in np.ndindex(10, 7):
            if (i + j) % 2 == 0:
                image[30 + j * 30 : 60 + j * 30, 40 + i * 30 : 70 + i * 30] = 20
        scan.arm.c.save_rgb(self.root / "front.png", image)
        self.cfg.update(
            board_folder=str(self.root),
            board_pixels=[[70 + i * 30, 60 + j * 30] for i, j in np.ndindex(9, 6)],
        )
        image[:, :185] = 110
        count, shift = scan.check_saved_front(self.cfg, image)
        self.assertTrue(12 <= count < 54)
        self.assertLess(shift, 0.2)
        with self.assertRaisesRegex(RuntimeError, "limit 2 px"):
            scan.check_saved_front(self.cfg, np.roll(image, 4, axis=1))
        with self.assertRaisesRegex(RuntimeError, "reliable iPhone matches"):
            scan.check_saved_front(self.cfg, np.zeros_like(image))

    def test_direct_position_scan(self):
        q = np.array([-13.93, -52.57, 38.46, 88.88, 8.66, 22.64])
        self.cfg.update(position_start=q.tolist(), position_residual=[5, 1, 1])
        self.robot.q = q.copy()
        observe = self.enterContext(
            patch.object(
                scan.pos,
                "observe",
                return_value=(
                    None,
                    {
                        "delta_mm": [5, 1, 1],
                        "rms_px": 1.3,
                        "distance_mm": 5.6,
                        "angle_deg": 1.8,
                    },
                    "",
                ),
            )
        )
        front = self.enterContext(
            patch.object(scan, "check_saved_front", return_value=(26, 0.15))
        )
        with self.assertRaisesRegex(RuntimeError, "Reset disabled"):
            self.ctrl.execute_operation("home", "lift")
        self.robot.q[2] += 1
        with self.assertRaisesRegex(RuntimeError, "Outside saved"):
            self.ctrl.execute_operation("check", "lift")
        self.robot.q = q.copy()
        self.ctrl.execute_operation("check", "lift")
        observe.return_value[1]["delta_mm"] = [1, 1, 1]
        with self.assertRaisesRegex(RuntimeError, "Wrist measurement changed"):
            self.ctrl.execute_operation("run", "lift")
        observe.return_value[1]["delta_mm"] = [5, 1, 1]
        front.side_effect = ValueError("board moved")
        with self.assertRaisesRegex(ValueError, "board moved"):
            self.ctrl.execute_operation("check", "lift")
        failure = next(self.root.glob("failed-check-*/front.png"))
        self.assertTrue(failure.with_name("wrist.png").exists())
        front.side_effect = None
        self.ctrl.execute_operation("check", "lift")
        self.wait(61)
        with self.assertRaisesRegex(RuntimeError, "Repeat Check"):
            self.ctrl.execute_operation("run", "lift")
        self.ctrl.execute_operation("check", "lift")
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.robot.settings["Torque_Enable"], 0)
        self.ctrl.execute_operation("run", "lift")
        self.assertTrue(self.ctrl.complete)
        self.assertEqual(len(self.ctrl.samples), 12)
        commands = np.array(self.robot.commands)
        np.testing.assert_allclose(commands[-1], q)
        np.testing.assert_allclose(commands[:, 5], q[5])
        self.assertLessEqual(abs(np.diff(commands, axis=0)).max(), 0.171)

    def test_reset_check_scan(self):
        self.robot.q = np.array([-6.4, -85, 75, 73.4, -7.2, 22.6])
        with patch.object(
            scan.arm, "check_board", side_effect=ValueError("grid hidden")
        ):
            self.assertIn(
                "Reset path checks passed", self.ctrl.execute_operation("check", "lift")
            )
        self.assertIsNone(self.ctrl.checked)
        self.assertEqual(self.robot.commands, [])
        self.ctrl.execute_operation("home", "lift")
        self.assertEqual(self.robot.settings["Torque_Enable"], 1)
        self.assertEqual(len(self.ctrl.sweep.frames), 0)
        np.testing.assert_allclose(self.robot.q[:5], self.q[:5])
        self.assertTrue((self.root / "reset.json").exists())
        n = len(self.robot.commands)
        with self.assertRaisesRegex(RuntimeError, "Repeat Check"):
            self.ctrl.execute_operation("run", "lift")
        self.ctrl.execute_operation("check", "lift")
        self.assertEqual(len(self.robot.commands), n)
        self.ctrl.execute_operation("run", "lift")
        self.assertEqual(len(self.ctrl.samples), 12)
        commands = np.array(self.robot.commands)
        self.assertLessEqual(abs(np.diff(commands, axis=0)).max(), 0.171)
        np.testing.assert_allclose(commands[:, 5], 22.6)

    def test_folded_reset_no_writes(self):
        self.robot.q = np.array([-6.4, -103.9, 96.2, 73.4, -7.2, 22.6])
        self.cfg.update(board_pixels=[], bar_mm=96)
        with (
            patch.object(scan.arm, "check_board", return_value={}),
            patch.object(scan.arm, "residual", return_value=np.zeros((20, 2))),
        ):
            self.assertIn("Run disabled", self.ctrl.execute_operation("check", "lift"))
        self.assertIsNone(self.ctrl.checked)
        data = scan.arm.read(next(self.root.glob("rest-*/rest.json")))
        self.assertFalse(data["motion_authorized"])
        self.assertEqual(data["manual_rms_mm"], 0)
        with self.assertRaisesRegex(
            RuntimeError,
            "Reset blocked.*No motion commanded.*shoulder lift.*elbow flex",
        ):
            self.ctrl.execute_operation("home", "lift")
        with self.assertRaises(RuntimeError):
            self.ctrl.execute_operation("run", "lift")
        self.assertEqual(self.robot.commands, [])
        self.assertEqual(self.robot.settings["Torque_Enable"], 0)
        self.assertEqual(self.robot.settings["Torque_Limit"], 1000)

    def test_stale_rest_check(self):
        self.robot.q = np.array([-6.4, -103.9, 96.2, 73.4, -7.2, 22.6])
        with (
            patch.object(
                self.ctrl.gate.latched,
                "wait",
                side_effect=lambda delay: setattr(self, "now", self.now + delay),
            ),
            self.assertRaisesRegex(RuntimeError, "fresh camera frames"),
        ):
            self.ctrl.execute_operation("check", "lift")
        self.assertIsNone(self.ctrl.checked)
        self.assertEqual(self.robot.commands, [])

    def test_rest_only_never_arms(self):
        self.ctrl.rest_only = True
        with patch.object(
            scan.arm, "check_board", side_effect=ValueError("grid hidden")
        ):
            self.assertIn("Run disabled", self.ctrl.execute_operation("check", "lift"))
        for op in ("home", "run", "release"):
            with self.assertRaisesRegex(RuntimeError, "Read-only"):
                self.ctrl.execute_operation(op, "lift")
        self.assertIsNone(self.ctrl.checked)
        self.assertEqual(self.robot.commands, [])

    def test_reset_lost_hold(self):
        self.robot.q = np.array([-4, -70, 68, 70, 0, 22.6])
        self.ctrl.execute_operation("home", "lift")
        n = len(self.robot.commands)
        self.robot.settings["Torque_Enable"] = 0
        with self.assertRaisesRegex(RuntimeError, "torque state"):
            self.ctrl.execute_operation("check", "lift")
        self.assertEqual(len(self.robot.commands), n)

    def test_reset_stop_latches(self):
        self.robot.q = np.array([-4, -70, 68, 70, 0, 22.6])
        send = self.robot.send_action

        def stop(action):
            result = send(action)
            if len(self.robot.commands) == 4:
                self.ctrl.gate.latched.set()
            return result

        self.robot.send_action = stop
        with self.assertRaises(scan.ta.Stopped):
            self.ctrl.execute_operation("home", "lift")
        self.assertEqual(len(self.robot.commands), 4)
        self.assertIsNone(self.ctrl.reset_goal)
        self.ctrl.gate.latched.clear()
        with self.assertRaisesRegex(RuntimeError, "new calibration"):
            self.ctrl.execute_operation("run", "lift")

    def test_gate(self):
        self.ctrl.execute_operation("check", "lift")
        original = self.robot.send_action

        def stop(action):
            result = original(action)
            if len(self.robot.commands) == 5:
                self.ctrl.gate.latched.set()
            return result

        self.robot.send_action = stop
        with self.assertRaises(scan.ta.Stopped):
            self.ctrl.execute_operation("run", "lift")
        self.assertEqual(len(self.robot.commands), 5)
        self.assertFalse(self.ctrl.complete)

    def test_bad_start_and_modes(self):
        with self.assertRaises(RuntimeError):
            self.ctrl.execute_operation("run", "lift")
        self.robot.q[2] += 5
        for op, task in (("check", "sort"), ("home", "lift"), ("run", "sort")):
            with self.assertRaises(RuntimeError):
                self.ctrl.execute_operation(op, task)
        self.assertEqual(self.robot.commands, [])

    def test_feedback_stops(self):
        targets, _ = scan.plan(self.q, self.cfg)
        for t, stamp, reason in [(0.1, -1, "Stale"), (0.3, 0.3, "timing")]:
            sweep = scan.Sweep(self.q, targets, self.cfg, 0.0)
            with self.assertRaisesRegex(RuntimeError, reason):
                sweep.advance(self.q, stamp, None, t)
        sweep = scan.Sweep(self.q, targets, self.cfg, 0.0)
        with (
            patch.object(scan.ta, "log_run") as log,
            self.assertRaisesRegex(RuntimeError, "stalled.*elbow_flex"),
        ):
            for t in np.arange(0.03, 1, 0.03):
                sweep.advance(self.q, t, None, t)
        self.assertEqual(sweep.index, 0)
        self.assertEqual(log.call_args.args, ("calibration_tracking",))
        last = log.call_args.kwargs
        self.assertGreater(last["lag_s"][2], 0.35)
        self.assertEqual(last["measured"], self.q.tolist())
        self.assertLess(last["error"][2], -0.42)
        self.assertEqual(last["commanded"], sweep.goal.tolist())

    def test_short_lag_recovers_without_advancing_while_behind(self):
        targets, _ = scan.plan(self.q, self.cfg)
        sweep = scan.Sweep(self.q, targets, self.cfg, 0.0)
        for t in (0.05, 0.10, 0.15, 0.20):
            sweep.advance(self.q, t, None, t)
        held = sweep.goal.copy()
        sweep.advance(self.q, 0.3, None, 0.3)
        np.testing.assert_array_equal(sweep.goal, held)
        sweep.advance(held, 0.4, None, 0.4)
        self.assertLess(sweep.goal[2], held[2])
        self.assertTrue(np.isnan(sweep.lag_since).all())
