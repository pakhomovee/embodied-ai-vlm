"""Saved logs and analytic camera geometry only. No robot, display or renderer."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import mt01_grasp_study as study
from scripts.mt01_grasp_alignment import alignment, steering


def fixture(commands=7, stride=5):
    rows = [
        dict(event="front_projection", zoom=1.04),
        dict(event="operation_started", operation="check", task="lift"),
        dict(event="mt01_grip_plan", first_step=1, stride=5, close_logits=[1] * 30),
        dict(event="operation_finished"),
        dict(event="operation_started", operation="run", task="lift"),
        dict(event="policy_angle_offset", degrees=[6.34, -4.3, -5.1, -0.8, 0]),
    ]
    for i in range(commands):
        rows.extend([
            dict(event="camera_age", seconds=dict(front=0.012, wrist=0.020)),
            dict(event="measured", time=i * 0.05, joints=dict(right_arm=[4, 1, 21, 70, 5, 46])),
        ])
        if i % stride == 0:
            s = [-2.0] * 30
            s[14 if i == 0 else 2] = 1.0
            rows.append(dict(event="mt01_grip_plan", first_step=i + 1, stride=stride, close_logits=s))
        rows.extend([
            dict(event="camera_age", seconds=dict(front=0.014, wrist=0.026)),
            dict(event="command_sent", arm="right_arm", time=i * 0.05 + (0.04 if i % stride == 0 else 0.001)),
        ])
    rows.extend([dict(event="operation_stopped"), dict(event="operation_started", operation="home", task="lift")])
    return rows


def parse(rows, run_number=None, *, include_errors=False):
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder) / "run.jsonl"
        f.write_text("\n".join(map(json.dumps, rows)))
        return study.read_session(f, run_number, include_errors=include_errors)


class GripStudy(unittest.TestCase):
    def test_failed_run_requires_opt_in_and_drops_unsent_plan(self):
        rows = fixture(5)[:-2]
        rows.extend([
            dict(event="mt01_grip_plan", first_step=6, stride=5, close_logits=[1.] * 30),
            dict(event="operation_error", operation="run", message="No fresh frame from wrist"),
        ])
        with self.assertRaises(ValueError):
            parse(rows)
        failed = parse(rows, include_errors=True)
        self.assertEqual(len(failed.times), 5)
        self.assertEqual(len(failed.logits), 1)
        self.assertEqual(failed.summary()["positive_steps_executed"], 0)

    def test_21_action_run_counts_only_delivered_gripper_intents(self):
        session = parse(fixture(43, stride=21))
        self.assertEqual(session.stride, 21)
        self.assertEqual(len(session.ages), 3)
        self.assertEqual(session.summary()["positive_steps_executed"], 2)
        short = parse(fixture(7, stride=21)).summary()
        self.assertIsNone(short["median_plan_period_ms"])
        self.assertEqual(short["positive_steps_executed"], 0)

    def test_steering_uses_last_sent_target_and_the_next_measured_pose(self):
        rows = fixture()
        for row in rows:
            if row["event"] == "mt01_grip_plan":
                row["red_region_front"] = dict(xy=[.2, .5], pixels=130)
            elif row["event"] == "command_sent":
                row["target"] = [4, 1, 21, 70, 5, 46]
        commands = [row for row in rows if row["event"] == "command_sent"]
        commands[4]["target"][0] = 5
        commands[6]["target"][0] = 3
        session = parse(rows)
        original = session.offset.copy()
        result = steering(session)
        first, partial = result["approach"]
        self.assertEqual(first["last_sent_step"], 5)
        self.assertEqual(first["pan_target_minus_read_deg"], 1)
        self.assertEqual(first["pan_next_read_minus_read_deg"], 0)
        self.assertEqual(partial["last_sent_step"], 7)
        self.assertEqual(partial["pan_target_minus_read_deg"], -1)
        self.assertIsNone(partial["pan_next_read_minus_read_deg"])
        self.assertEqual(result["pan_offset_deg"], 8.3407)
        np.testing.assert_array_equal(session.offset, original)
        session.offset[0] += 2
        self.assertEqual(steering(session), result)
        session.logits[1, 0] = 1
        self.assertEqual(steering(session)["approach"], [first])

    def test_steering_requires_a_reference_and_sent_targets(self):
        session = parse(fixture())
        self.assertFalse(steering(session)["available"])
        session.targets = session.angles
        self.assertFalse(steering(session)["available"])

    def test_alignment_ignores_checks_and_does_not_invent_missing_pixels(self):
        rows = fixture()
        rows[2]["red_region_front"] = {"xy": [.5, .5], "pixels": 200}
        self.assertFalse(alignment(parse(rows))["available"])
        for row in rows:
            if row["event"] == "mt01_grip_plan":
                row["red_region_front"] = {"xy": [.2, .5], "pixels": 125}
                row["red_region_wrist"] = {"xy": [.7, .4], "pixels": 2}
        result = alignment(parse(rows))
        self.assertEqual(result["wrist_samples"], 0)
        self.assertIsNone(result["median_wrist_minus_front_mm"])

    def test_alignment_recovers_a_known_displacement_in_rendered_policy_images(self):
        # Two SAPIEN wrist centroids rendered at the same arm pose. The
        # second cube is 4 mm farther from the chair and 9 mm farther left.
        rows = fixture(26)
        rows.insert(6, dict(event="mt01_home_correction", wrist_plane_mm=110))
        for row in rows:
            if row["event"] == "measured":
                row["joints"]["right_arm"] = [.3956, 14.6813, 19.7363, 72.7074, 1.7593, 45.4952]
            if row["event"] == "mt01_grip_plan":
                row["red_region_front"] = dict(xy=[29.0493 / 192, 78.9155 / 144], pixels=142)
        last = [r for r in rows if r["event"] == "mt01_grip_plan"][-1]
        for u, v, expected in [(111.8629, 93.7617, [0, 0]), (117.044, 83.4503, [4, 9])]:
            last["red_region_wrist"] = dict(xy=[u / 192, v / 144], pixels=2144)
            session = parse(rows)
            self.assertEqual(session.wrist_plane_mm, 110)
            result = alignment(session)
            self.assertEqual(result["wrist_samples"], 1)
            np.testing.assert_allclose(result["median_wrist_minus_front_mm"], expected, atol=.5)
            low, = result["both_tips_below_cube_top"]
            self.assertEqual(low["step"], 26)
            self.assertAlmostEqual(low["cube_left_mm_from_wrist"], 9 + expected[1], delta=1)

    def test_partial_final_block_and_readiness_do_not_count_as_executed(self):
        session = parse(fixture())
        summary = session.summary()
        self.assertEqual(summary["commands"], 7)
        self.assertEqual(summary["plans_with_any_close"], 2)
        self.assertEqual(summary["positive_steps_executed"], 0)
        self.assertEqual(summary["max_executed_logit"], -2)
        self.assertEqual(summary["median_send_to_replan_read_ms"], 49)
        self.assertIsNone(summary["min_gap_after_25_mm"])
        self.assertIsNone(summary["min_target_after_25_mm"])
        np.testing.assert_allclose(session.ages, [[0.012, 0.02]] * 2)
        np.testing.assert_allclose(session.command_ages, [[0.012, 0.02]] * 7)
        self.assertEqual(session.zoom, 1.04)
        self.assertEqual(session.times[0, 1], 0)

    def test_select_individual_lift_runs_and_skip_the_low_start(self):
        first, last = fixture(26), fixture()
        for row in first:
            if row["event"] == "command_sent":
                row["target"] = [4, 1, 21, 70, 5, 46]
        first[-3]["target"][0] = 55
        last_read = [row for row in first if row["event"] == "measured"][-1]
        last_read["joints"]["right_arm"][0] = 51
        last[0]["zoom"] = 1.07
        rows = first + last
        self.assertEqual(parse(rows).zoom, 1.07)
        self.assertEqual(parse(rows, 1).zoom, 1.04)
        self.assertEqual(parse(rows, 2).zoom, 1.07)
        with self.assertRaisesRegex(ValueError, "No Lift run 3"):
            parse(rows, 3)
        session = parse(rows, 1)
        with patch.object(study, "heights", side_effect=lambda q: [q[0] - session.offset[0], 100]):
            summary = session.summary()
        self.assertEqual(summary["min_estimated_gap_mm"], 4)
        self.assertEqual(summary["min_gap_after_25_mm"], 51)
        self.assertEqual(summary["min_target_after_25_mm"], 55)

    def test_plan_and_sent_command_alignment(self):
        rows = fixture()
        last = [r for r in rows if r["event"] == "mt01_grip_plan"][-1]
        last["close_logits"][1] = 0.01
        self.assertEqual(parse(rows).summary()["positive_steps_executed"], 1)
        last["first_step"] += 1
        with self.assertRaisesRegex(ValueError, "sequence"):
            parse(rows)

    def test_virtual_clocks_preserve_inference_cost(self):
        session = parse(fixture())
        for mode in ("recorded", "paced", "limited"):
            t = study.virtual_clock(session.times, mode)
            np.testing.assert_allclose(t[:, 1] - t[:, 0], np.diff(session.times).ravel())
            self.assertTrue(np.all(np.diff(t.ravel()) >= 0))
            if mode == "limited":
                self.assertGreaterEqual(np.diff(t[:, 1]).min(), 1/30 - 1e-10)
            events = study.events(session, mode, 33)
            self.assertEqual(events[0][0], 0)
            self.assertEqual(sum(event[1] == 0 for event in events), 4)
            self.assertEqual(sum(event[1] == 2 for event in events), 7)

    def test_steady_clock_keeps_initial_and_nonprediction_costs_and_never_bunches(self):
        session = parse(fixture())
        original = session.times.copy()
        t = study.virtual_clock(session.times, "steady", 23)
        expected = np.diff(original, axis=1).ravel()
        expected[5] = .023
        np.testing.assert_allclose(np.diff(t, axis=1).ravel(), expected)
        np.testing.assert_array_equal(session.times, original)
        self.assertTrue(np.all(np.diff(t[:, 1]) >= 1/30 - 1e-10))
        with self.assertRaises(ValueError):
            study.virtual_clock(session.times, "steady", np.nan)

    def test_next_prediction_never_overwrites_a_send_on_the_same_physics_tick(self):
        session = parse(fixture())
        session.times[5, 0] = session.times[4, 1] + .0001
        sequence = [(step, op) for _, op, _, step in study.events(session, "recorded", 0) if op]
        self.assertEqual(sequence, [(step, op) for step in range(7) for op in (1, 2)])

    def test_camera_grid_identity_and_known_plane_points(self):
        lens = json.loads(study.LENS.read_text())
        fit = json.loads(study.FIT.read_text())
        ref = study.geo.mount(lens)
        same = {**fit, "gripper_from_opencv_camera_mm": ref.tolist()}
        uv = np.indices((480, 640))[::-1].transpose(1, 2, 0)
        np.testing.assert_allclose(study.wrist_grid(lens, same), uv, atol=1e-5)
        grid = study.wrist_grid(lens, fit)
        self.assertTrue(np.isfinite(grid).all())
        k = np.array(lens["K"])
        points = np.array([[-10, 0, -100], [18, 12, -100], [25, 30, -100]], dtype=float)
        projected = study.geo.project(ref, points, k, None)
        desired = study.geo.project(np.array(fit["gripper_from_opencv_camera_mm"]), points, k, None)
        sampled = study.cv.remap(grid, projected[None].astype("float32"), None, study.cv.INTER_LINEAR)
        np.testing.assert_allclose(sampled[0], desired, atol=.03)
