"""Verify the integrated TA simulator against the saved demonstration replays.

Run with the real LeRobot v3 archive and the lerobot-data extra. No policy, video
files or hardware are needed. The fixture fixes the original top-view estimates.
"""

import argparse
import csv
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import sapien

from so101.actuator.ta import demo_degrees
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "experiments/records/ta-fixed-replays.csv"
ARCHIVE_CASES = FIXTURES.with_name("ta-refined-replays.csv")
ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}
WALKTHROUGHS = ("station_8490", "station_8491")
EXAMPLES = {("lift", 0), ("stack", 13), ("sort", 43), ("sort", 68)}


@lru_cache(maxsize=3)
def archive(task):
    import duckdb

    files = ROOT / "dataset/lerobot-v3/real" / task / "data" / "*" / "*.parquet"
    if not any(files.parents[1].glob("*/*.parquet")):
        raise FileNotFoundError(f"Missing TA joint recordings at {files}")
    return (
        duckdb.read_parquet(str(files))
        .project('episode_index, frame_index, "observation.state", action')
        .order("episode_index, frame_index")
        .fetchnumpy()
    )


def initialize(env, row):
    env.capture_images = False
    env.reset(seed=9000000)
    for role, cube in env.cubes.items():
        x, y, yaw = (float(row[f"{role}_{key}"]) for key in ("x_m", "y_m", "yaw_rad"))
        cube.body.entity.pose = sapien.Pose(
            [x, y, 0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        )
        cube.body.linear_velocity = np.zeros(3)
        cube.body.angular_velocity = np.zeros(3)

    data = archive(row["task"])
    mask = data["episode_index"] == int(row["episode"])
    frames = data["frame_index"][mask]
    if not len(frames) or not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("Missing or non-contiguous TA frames")
    readings = demo_degrees(np.stack(data["observation.state"][mask]), env.station.arm)
    requests = np.stack(data["action"][mask]).astype(float)[:, 5::6]
    paths = []
    for i, d in enumerate(env.drives.values()):
        values = readings[:, 6 * i : 6 * i + 6]
        values[:, 5] = np.clip(values[:, 5], *d.limits[-1])
        initial = d.arm.qpos.copy()
        # Match the recording replay's SAPIEN qpos precision *before* taking
        # finite differences. Tiny velocity changes can affect contact.
        path = d.model_angles(values).astype(initial.dtype)
        initial[d.indices] = path[0]
        d.arm.set_qpos(initial)
        d.arm.set_qvel(np.zeros_like(initial))
        paths.append(path)
    return np.stack(paths, axis=1), requests


def replay_env(task, episode, setup, *, lighting="archive", fixed_wrists=False, archive_top=False, geometry=False, demo_motion=False, wrist_fit=False, paired_arm=False, mount_fit=False, unified_calibration=False):
    overrides = [f"setup={setup}"]
    if sum(map(bool, (geometry, demo_motion, wrist_fit, paired_arm, mount_fit, unified_calibration))) > 1:
        raise ValueError("Choose one replay calibration")
    if geometry or demo_motion or wrist_fit or paired_arm or mount_fit or unified_calibration:
        if setup not in WALKTHROUGHS or fixed_wrists or archive_top:
            raise ValueError("Geometry fit requires a native walkthrough profile")
        group = "unified" if unified_calibration else "mount_fit" if mount_fit else "paired_arm" if paired_arm else "wrist_fit" if wrist_fit else ("demo_motion" if demo_motion else "geometry")
        overrides.append(f"+{group}@setup={task}")
    if task == "sort" and episode is not None and episode < 49:
        overrides.append("setup.front_view=sort_A")
    if archive_top and setup in WALKTHROUGHS:
        overrides.extend(["top_alignment@setup=archive", "setup.cameras.high_fidelity=false"])
    if lighting != "archive":
        overrides.append(f"+illumination@setup.scene={lighting}")
    config = compose_run(task + "_env", overrides)
    if fixed_wrists and task != "sort":
        # One rigid transform and pinhole per side. Preserve task-specific
        # servo calibration, focus, color response and front camera pose.
        reference = compose_run("sort_env", [f"setup={setup}"]).setup.arm.ta
        for side in ("left", "right"):
            for key in ("wrist_delta_gripper_mm", "wrist_delta_optical_rotvec_deg", "wrist_focal_px"):
                config.setup.arm.ta[side][key] = reference[side][key]
    if (setup == "ta_contact" and episode is not None) or setup in WALKTHROUGHS:
        # The archive supplies yaw but no printed-face identity. Use one visual
        # orientation per task and color, independent of episode and outcome.
        from omegaconf import open_dict

        with open_dict(config):
            specimens = config.setup.get("walkthrough_specimens", {"red": "red_cube", "green": "green_cube"})
            config.red_specimens = [specimens["red"]]
            if task != "lift":
                config.green_specimens = [specimens["green"]]
            config.replay_face_wxyz = {
                "red": [0.5, -0.5, 0.5, 0.5],
                "green": ([2**-0.5, 2**-0.5, 0, 0] if task == "sort"
                          else [2**-0.5, 0, 2**-0.5, 0]),
            }
    return ENVS[task](config)


def replay_frames(env, path, requests, *, stop_at_terminal=True, observe_tick=None):
    """Score at every tick. Only visual audits continue to the recording's end."""
    for t in range(1, len(path)):
        start = path[t - 1]
        delta = path[t] - start
        velocity = delta * (env.station.scene.physics_hz / env.substeps)
        velocity[:, 5] = 0
        reason = None
        for j in range(env.substeps):
            targets = start + delta * (j / env.substeps)
            for i, d in enumerate(env.drives.values()):
                opening = np.clip(requests[t - 1, i], *d.limits[5])
                span = d.gripper_max - d.gripper_min
                targets[i, 5] = d.gripper_min + span * opening / 100
                for joint, target, v in zip(
                    d.joints, targets[i], velocity[i], strict=True
                ):
                    joint.set_drive_target(target)
                    joint.set_drive_velocity_target(v)
            env.world.scene.step()
            env.physics_ticks += 1
            metrics, event = env.measure_tick()
            if observe_tick is not None:
                observe_tick(env.physics_ticks, targets, metrics, event)
            reason = reason or event
            if reason and stop_at_terminal:
                break
        yield reason
        if reason and stop_at_terminal:
            return


def replay(row, setup="ta_fixed"):
    """Track measured motion with finite drives. Score at every physics tick."""
    env = replay_env(row["task"], int(row["episode"]), setup)
    try:
        for reason in replay_frames(env, *initialize(env, row)):
            if reason:
                return reason == "success"
        return False
    finally:
        env.close()


def refit_green(row, estimate):
    """Experimental Sort replay placement. Keep the archived yaw and red pose."""
    result = row.copy()
    for axis in "xy":
        key = f"green_{axis}_m"
        original = float(row[key])
        measured = float(estimate[f"{axis}_m"])
        result[key] = original + 0.75 * (measured - original)
    return result


def cases(setup="ta_refined", *, green_fit=False):
    if green_fit and setup not in ("ta_contact", *WALKTHROUGHS):
        raise ValueError("--refit-green requires ta_contact or a walkthrough station")
    with ARCHIVE_CASES.open() as stream:
        rows = {(r["task"], int(r["episode"])): r for r in csv.DictReader(stream)}
    if setup == "ta_contact" or setup in WALKTHROUGHS:
        with FIXTURES.with_name("ta-contact-outcomes.csv").open() as stream:
            outcomes = {(r["task"], int(r["episode"])): r["expected_pass"]
                        for r in csv.DictReader(stream)}
        if outcomes.keys() != rows.keys():
            raise ValueError("Contact replay fixture must cover the original archive")
        for key, row in rows.items():
            row["expected_pass"] = outcomes[key]
    if green_fit:
        with FIXTURES.with_name("ta-green-centers.csv").open() as stream:
            centers = {int(r["episode"]): r for r in csv.DictReader(stream)}
        with FIXTURES.with_name("ta-green-outcomes.csv").open() as stream:
            expected = {int(r["episode"]): r["expected_pass"] for r in csv.DictReader(stream)}
        if centers.keys() != expected.keys() or centers.keys() != {i for t, i in rows if t == "sort"}:
            raise ValueError("Missing or unexpected Sort replay records")
        for i, center in centers.items():
            row = refit_green(rows["sort", i], center)
            row["expected_pass"] = expected[i]
            rows["sort", i] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setup", choices=["ta_fixed", "ta_refined", "ta_contact", *WALKTHROUGHS], default="ta_fixed"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", action="store_true", help="Run the original 52 cases")
    group.add_argument(
        "--archive", action="store_true", help="Run all 250 recorded cases"
    )
    group.add_argument(
        "--held-out",
        action="store_true",
        help="Run the 40 Stack and Sort validation cases",
    )
    parser.add_argument("--refit-green", action="store_true", help="Experimental Sort replay placement")
    args = parser.parse_args()
    if args.refit_green and args.setup not in ("ta_contact", *WALKTHROUGHS):
        parser.error("--refit-green requires ta_contact or a walkthrough station")
    selected = None
    if args.suite:
        with FIXTURES.open() as stream:
            selected = {(r["task"], int(r["episode"])) for r in csv.DictReader(stream)}
    elif not (args.archive or args.held_out):
        selected = EXAMPLES
    rows = cases(args.setup, green_fit=args.refit_green)
    expected = "baseline_pass" if args.setup == "ta_fixed" else "expected_pass"
    changed = []
    counts, passes = Counter(), Counter()
    for key, row in rows.items():
        if selected is not None and key not in selected:
            continue
        if args.held_out and row["sample"] != "held_out":
            continue
        result = replay(row, args.setup)
        counts[row["task"]] += 1
        passes[row["task"]] += int(result)
        print(*key, "success" if result else "miss", flush=True)
        if result != bool(int(row[expected])):
            changed.append(key)
    for task, total in counts.items():
        print(f"{args.setup} {task} successes {passes[task]}/{total}")
    total = 250 if args.archive else 40 if args.held_out else len(selected)
    if counts.total() != total:
        raise SystemExit(f"Expected {total} cases, found {counts.total()}")
    if changed:
        raise SystemExit(
            f"Changed outcomes relative to the calibration trial: {changed}"
        )
    print("All requested outcomes match the saved simulator results.")


if __name__ == "__main__":
    main()
