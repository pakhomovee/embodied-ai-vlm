"""Diagnose MT-01 close plans in a saved home session. Optional SAPIEN replay only."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import verify_follower_pose as geo
from scripts.check_home_lift import LENS, front_map, home_correction
from scripts.lift_reset_path import heights
from scripts.mt01_wrist_projection import FIT, matches_home_offset, remap_wrist, wrist_grid


@dataclass
class Session:
    angles: np.ndarray
    offset: np.ndarray
    times: np.ndarray
    ages: np.ndarray
    logits: np.ndarray
    stride: int
    zoom: float
    targets: np.ndarray | None = None
    regions: tuple = ()
    wrist_plane_mm: float | None = None
    command_ages: np.ndarray | None = None
    ensemble_seed: int | None = None
    front_destination: str = "nominal"

    def summary(self):
        positive = self.logits > 0
        first = 1 + np.argmax(positive[positive.any(axis=1)], axis=1)
        used = positive[:, :self.stride].ravel()[:len(self.angles)]
        gaps = [min(heights(q + self.offset)) for q in self.angles]
        # A low starting pose can hide an approach that never descends. Use
        # the same post-launch window as the SAPIEN comparison below.
        replans = np.arange(self.stride, len(self.times), self.stride)
        wait = self.times[replans, 0] - self.times[replans - 1, 1]
        goals = [] if self.targets is None else [min(heights(q + self.offset)) for q in self.targets[25:]]
        return {
            "commands": len(self.angles),
            "commands_per_second": round((len(self.angles) - 1) / self.times[-1, 1], 2)
            if self.times[-1, 1] > 0 else None,
            "median_plan_period_ms": round(float(np.median(np.diff(self.times[::self.stride, 0]))) * 1000, 1)
            if len(replans) else None,
            "median_send_to_replan_read_ms": round(float(np.median(wait)) * 1000, 2) if len(wait) else None,
            "plans": len(positive),
            "plans_with_any_close": len(first),
            "earliest_close_in_plan": int(first.min()) if len(first) else None,
            "median_first_close_in_positive_plans": float(np.median(first)) if len(first) else None,
            "positive_steps_executed": int(used.sum()),
            "max_executed_logit": round(float(self.logits[:, :self.stride].ravel()[:len(used)].max()), 3),
            "min_estimated_gap_mm": round(float(min(gaps)), 2),
            "lowest_step": int(np.argmin(gaps)) + 1,
            "min_gap_after_25_mm": round(float(min(gaps[25:])), 2) if len(gaps) > 25 else None,
            "min_target_after_25_mm": round(float(min(goals)), 2) if goals else None,
        }


def read_session(path, run_number=None, *, include_errors=False):
    """Select a Lift run with sent commands. Failed runs count only when explicitly requested."""
    endings = {"operation_stopped", "operation_finished"}
    if include_errors:
        endings.add("operation_error")
    zoom = 1.0
    destination = "nominal"
    count = 0
    run = complete = None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        event = row["event"]
        if event == "front_projection":
            zoom = row["zoom"]
            destination = row.get("destination", "nominal")
        elif event == "operation_started":
            run = [] if row["operation"] == "run" and row["task"] == "lift" else None
        elif run is not None and event.startswith("operation_"):
            if event in endings and any(
                r["event"] == "command_sent" for r in run
            ):
                count += 1
                if run_number is None or count == run_number:
                    complete = run, zoom, destination
            run = None
        elif run is not None:
            run.append(row)
    if complete is None:
        if run_number is not None:
            raise ValueError(f"No Lift run {run_number}. Found {count} completed or stopped runs with commands.")
        raise ValueError("No completed or stopped Lift run with commands")
    rows, zoom, destination = complete
    q, times, ages, plans, targets, regions, command_ages = [], [], [], [], [], [], []
    wrist_plane_mm = None
    ensemble_seed = None
    offset = stride = reading = age = plan = None
    for row in rows:
        event = row["event"]
        if event == "mt06_ensemble":
            ensemble_seed = row["episode_seed"]
        elif event in ("mt01_home_correction", "mt06_home_correction"):
            wrist_plane_mm = row["wrist_plane_mm"]
        elif event == "policy_angle_offset":
            offset = np.r_[row["degrees"], 0.0]
        elif event == "camera_age":
            age = [row["seconds"][role] for role in ("front", "wrist")]
        elif event == "measured":
            reading = row
            read_age = age
        elif event in ("mt01_grip_plan", "mt06_grip_plan"):
            plan = row
        elif event == "command_sent":
            if reading is None or row["arm"] != "right_arm":
                raise ValueError("Missing or unexpected right arm measurement")
            if plan is not None:
                if plan["first_step"] != len(q) + 1 or (stride and stride != plan["stride"]):
                    raise ValueError("Plan sequence does not match sent commands")
                stride = plan["stride"]
                if len(q) != len(plans) * stride or read_age is None:
                    raise ValueError("Missing prediction or frame age")
                plans.append(plan["close_logits"])
                ages.append(read_age)
                regions.append((plan.get("red_region_front"), plan.get("red_region_wrist")))
                plan = None
            if not stride or len(q) >= len(plans) * stride:
                raise ValueError("This session lacks grip plans")
            q.append(reading["joints"]["right_arm"])
            command_ages.append(read_age)
            if "target" in row:
                targets.append(row["target"])
            times.append([reading["time"], row["time"]])
            reading = None
    if offset is None or not plans:
        raise ValueError("Need a fitted home session with at least one prediction")
    if ensemble_seed is not None:
        if stride != 5 or np.shape(plans) != (len(plans), 5) or not np.isfinite(plans).all():
            raise ValueError("Expected finite five-step MT-06 plans")
    elif stride not in (5, 21) or np.shape(plans) != (len(plans), 30) or not np.isfinite(plans).all():
        raise ValueError("Expected finite 30-step MT-01 plans with stride 5 or 21")
    times = np.array(times) - times[0][1]
    if np.any(np.diff(times.ravel()) < 0) or not np.isfinite(times).all():
        raise ValueError("Invalid clock in session")
    if targets and (np.shape(targets) != (len(q), 6) or not np.isfinite(targets).all()):
        raise ValueError("Missing or invalid sent targets")
    return Session(np.array(q), offset, times, np.array(ages), np.array(plans), stride, zoom,
                   np.array(targets) if targets else None, tuple(regions), wrist_plane_mm,
                   np.array(command_ages) if all(a is not None for a in command_ages) else None,
                   ensemble_seed, destination)


def virtual_clock(times, mode, plan_ms=None, *, stride=5):
    """Simulated timestamps in seconds. No sleeping or real arm scheduling."""
    if mode == "recorded":
        return times.copy()
    cost = times[:, 1] - times[:, 0]
    if mode == "steady":
        if plan_ms is None or not np.isfinite(plan_ms) or plan_ms <= 0:
            raise ValueError("Provide a positive prediction time in milliseconds")
        # Keep the cold start cost. Override only subsequent planning instants.
        cost[stride::stride] = plan_ms / 1000
    sent = np.zeros(len(times))
    for i in range(1, len(sent)):
        if mode == "paced":
            # Average 30 Hz, with 4 ms of observation overhead. Can bunch sends.
            sent[i] = max(i / 30, sent[i - 1] + cost[i] + 0.004)
        elif mode in ("limited", "steady"):
            read_duration = max(0.001, times[i, 0] - times[i - 1, 1] - 1 / 30)
            sent[i] = sent[i - 1] + max(1 / 30, read_duration + cost[i])
        else:
            raise ValueError("Unknown virtual clock")
    return np.column_stack((sent - cost, sent))


def virtual_front(env, zoom):
    import sapien
    from scripts.align_iphone import shelf_calibration

    calibration = shelf_calibration()
    for i in range(2):
        calibration["raw_K"][i][i] *= zoom
    k = np.array(calibration["raw_K"])
    t = np.array(calibration["camera_to_table_sapien_m"])
    t[:3, :3] = t[:3, :3] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    cam = env.world.scene.add_camera("side", 1280, 720, 2 * np.arctan(360 / k[1, 1]), 0.01, 10.0)
    cam.entity.pose = sapien.Pose(t.astype(np.float32))
    cam.set_perspective_parameters(0.01, 10.0, k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5, 0.0)
    grid = front_map(env.station, calibration=calibration)
    dist = np.array(calibration["raw_distortion_k1_k2_p1_p2_k3"])
    source = cv.undistortPoints(grid.reshape(-1, 1, 2), k, dist, P=k).reshape(grid.shape)
    source[np.any((grid < 0) | (grid > [1279, 719]), axis=2)] = -10
    return cam, source


def events(session, clock, age_ms, plan_ms=None, *, sample_steps=None):
    stamps = np.rint(virtual_clock(session.times, clock, plan_ms, stride=session.stride) * 240).astype(int)
    stamps[0, 0] = 0
    timeline = []
    for i, (read, send) in enumerate(stamps):
        capture = i % session.stride == 0 if sample_steps is None else i in sample_steps
        if capture:
            age = session.ages[i // session.stride] if sample_steps is None else session.command_ages[i]
            ages = np.maximum(0, age + age_ms / 1000)
            for view, delay in enumerate(ages):
                timeline.append((max(0, read - round(delay * 240)), 0, view, i))
        timeline.extend([(read, 1, 0, i), (send, 2, 0, i)])
    # Rounding to 240 Hz can put the next read on the prior send's tick.
    # Finish each earlier command before consuming a new prediction.
    return sorted(timeline, key=lambda event: (event[0], event[3], event[1], event[2]))


def replay(session, xy, clock, align, age_ms=0, plane_mm=None, plan_ms=None, *, execution=None,
           policy_source=None, target_view=None, render_training_view=False):
    """Execute one closed-loop SAPIEN experiment with the unmodified home policy."""
    from scripts import replay_lift_control as r
    from scripts.mt01_course_policy import DummyPolicy, DummyPolicyConfig
    from scripts.mt01_home_ta import FittedLift
    from policy_adapter import SINGLE_LIMITS_DEG

    lens = json.loads(LENS.read_text())
    fit = json.loads(FIT.read_text())
    if plane_mm is not None:
        fit["projection_plane_z_mm"] = -plane_mm
    if session.ensemble_seed is not None and policy_source is None and target_view is None:
        from scripts.mt06_wrist import training_view
        target_view = training_view(lens)
    profile = r.read("installed-home-right.json")
    offset = session.offset
    if not matches_home_offset(offset, fit) or not np.allclose(home_correction(profile)[:5], fit["offset_degrees"]):
        raise ValueError("The archived session and wrist fit use different joint calibrations")
    grid = wrist_grid(lens, fit, target_view=target_view) if align else None
    camera = geo.simulation_camera(lens, {**fit, "tip_projection_px": None})
    if render_training_view:
        mount, k = target_view
        camera = geo.simulation_camera({**lens, "K": k}, {
            "gripper_from_opencv_camera_mm": mount, "tip_projection_px": None,
        })
    if policy_source is None and session.ensemble_seed is not None:
        from scripts.mt06_course_policy import DummyPolicy as Ensemble
        policy_source = Ensemble(DummyPolicyConfig(), episode_seed=session.ensemble_seed)
    source = DummyPolicy(DummyPolicyConfig()) if policy_source is None else policy_source
    if session.stride == 21 and execution is None:
        from scripts.mt01_chunk_study import ChunkExecution

        execution = ChunkExecution(21)
    if source.stride != 5:
        raise ValueError("Logged policy stride differs from checkpoint")
    samples = None
    if execution is not None:
        samples = execution.prepare(source, session)
    policy = FittedLift(source if execution is None else execution, offset)
    env = r.LiftEnv()
    env.capture_images = False
    env.config.max_steps = 5 * len(session.times)
    start = session.angles[0] + offset
    env.station.arm.right_home_deg = start[:5].tolist()
    env.station.arm.right_open_pct = float(start[5])
    frames = {}
    first_close = None
    peak = 0.0
    min_goal = np.inf
    min_gap = np.inf
    reason = "budget"
    grasped = table_contact = False

    def observe(metrics, tick):
        nonlocal grasped, peak, table_contact
        grasped |= bool(metrics["grasped"])
        peak = max(peak, 1000 * metrics["bottom_height_m"])
        if not table_contact:
            for contact in env.world.scene.get_contacts():
                bodies = contact.bodies
                if env.table_body in bodies and any(body in env.jaws for body in bodies):
                    if any(p.separation <= 1e-5 or env.loaded(p) for p in contact.points):
                        table_contact = True
                        break

    try:
        r.home.reset_home(env, {"red": list(xy)})
        drive = r.SimulatedReadout(env.drives["right"], offset)
        env.drives["right"] = drive
        wrist = r.extra_views(env, camera)["fitted"]
        front, source = virtual_front(env, session.zoom)
        for t, kind, view, i in events(session, clock, age_ms, plan_ms, sample_steps=samples):
            if t > env.physics_ticks:
                env.substeps = int(t - env.physics_ticks)
                _, _, _, _, info = env.step(target, observe_tick=observe)
                if env.done:
                    reason = info["reason"]
                    break
            if kind == 0:
                env.world.scene.update_render()
                cam = wrist if view else front
                cam.take_picture()
                im = (cam.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
                if view:
                    if align:
                        im = remap_wrist(im, grid)
                    frames.setdefault(i, {})["wrist"] = im
                else:
                    frames.setdefault(i, {})["front"] = cv.remap(
                        im, source, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT,
                        borderValue=(187, 179, 168)
                    )
            elif kind == 1:
                q = r.normalized(profile, r.encoders(profile, drive.read()))
                if i in frames:
                    current = frames.pop(i)
                obs = dict(images=current, state={"right_arm": q.astype(np.float32)}, prompt="lift the cube")
                goal = np.clip(policy.get_action(obs).astype(np.float32), *SINGLE_LIMITS_DEG.T)
            else:
                target = goal
                if first_close is None and policy.policy.close:
                    first_close = i + 1
                if i >= 25:
                    min_gap = min(min_gap, *heights(q + offset))
                    min_goal = min(min_goal, *heights(goal + offset))
        return dict(
            clock=clock, aligned=align, xy_mm=list(xy), extra_age_ms=age_ms,
            plan_ms=plan_ms if clock == "steady" else None,
            plane_mm=-fit["projection_plane_z_mm"] if align else None,
            first_close=first_close, grasped=grasped, outcome=reason, peak_mm=round(peak, 2),
            table_contact=table_contact,
            min_gap_after_25_mm=round(float(min_gap), 2) if np.isfinite(min_gap) else None,
            min_target_after_25_mm=round(float(min_goal), 2) if np.isfinite(min_goal) else None,
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--run-number", type=int, help="One-based Lift run with commands (default last)")
    parser.add_argument("--steering", action="store_true",
                        help="Compare sent and measured approaches using the current home pan calibration")
    parser.add_argument("--alignment", action="store_true",
                        help="Estimate lateral error from the logged red regions for a stationary 29 mm cube")
    parser.add_argument("--simulate", action="store_true", help="Run the paired SAPIEN comparison")
    parser.add_argument("--xy", nargs=2, type=float, default=[250, 2], metavar=("X_MM", "Y_MM"))
    parser.add_argument("--extra-age-ms", type=float, default=0.0)
    parser.add_argument("--plane-mm", type=float, choices=(90, 100, 110),
                        help="Distance from the gripper origin to the virtual alignment plane")
    parser.add_argument("--plan-ms", type=float,
                        help="Also test minimum send spacing with this warm prediction time in ms")
    args = parser.parse_args()
    if args.plan_ms is not None and (not np.isfinite(args.plan_ms) or args.plan_ms <= 0):
        parser.error("--plan-ms must be positive and finite")
    session = read_session(args.log, args.run_number)
    summary = session.summary()
    if args.alignment:
        from scripts.mt01_grasp_alignment import alignment

        summary["alignment"] = alignment(session)
    if args.steering:
        from scripts.mt01_grasp_alignment import steering

        summary["steering"] = steering(session)
    print(json.dumps(summary, indent=2))
    if args.simulate:
        clocks = ["recorded", "paced", "limited"]
        if args.plan_ms is not None:
            clocks.append("steady")
        for clock in clocks:
            for align in (False, True):
                result = replay(session, args.xy, clock, align, args.extra_age_ms, args.plane_mm, args.plan_ms)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
