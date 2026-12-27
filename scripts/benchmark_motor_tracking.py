"""Compare physical arm trajectories on the fixed SO-101 command recordings.

Each trial runs twice. A normal replay supplies its scored outcome. A separate
unscored replay measures the full recording, including the return to rest.
Only the initial reading is supplied to either replay. Later measurements are
used by the error calculation after both runs have finished.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.motor_contact_trace import ContactTrace
from scripts.replay_motor_response import recording, start_scene
from so101.actuator.ta import demo_degrees
from so101.policy.scripted.kinematics import GRASP_OFFSET, TOOL_LINK, ArmKinematics
from so101.simulator.motor_driver import PROFILES, SimDriver
from so101.simulator.motor_physics import prepare_station

SPLIT_FILE = replay.ROOT / "experiments/records/motor-tracking-split.json"
STATION = "station_8490"


def episodes(part):
    manifest = json.loads(SPLIT_FILE.read_text())
    for task in ("lift", "stack", "sort"):
        yield from ((task, ep) for ep in manifest[task][part])


def rollout(env, profile, commands, *, full, trace=None):
    """Capture physical feedback. Never use an inferred setpoint as an observation."""
    driver = SimDriver(env, profile=profile)
    tools = [
        next(link for link in d.arm.links if link.name == TOOL_LINK)
        for d in driver.drives
    ]
    actual = []
    centers = []
    held = []
    objects = []
    setpoints = []
    tick = None
    event = None
    if full:
        # Suppress early stopping only in this second, unscored replay. Retain
        # the first event to verify that the original scored run agrees.
        measure = env.measure_tick

        def observe_full():
            nonlocal event, tick
            metrics, reason = measure()
            if reason and event is None:
                event, tick = reason, env.physics_ticks
            return metrics, None

        env.measure_tick = observe_full
    try:
        for command in commands:
            obs, _, terminal, timeout, info = driver.step(
                command, observe_tick=trace.tick if trace is not None else None
            )
            actual.append(np.concatenate(list(obs["state"].values())))
            if full:
                setpoints.append(info["applied_action"])
                centers.append(
                    np.stack(
                        [
                            (
                                tool.entity_pose.to_transformation_matrix()
                                @ np.r_[GRASP_OFFSET, 1]
                            )[:3]
                            for tool in tools
                        ]
                    )
                )
                objects.append(np.stack([obj.pose.p for obj in env.cubes.values()]))
                if env.task == "sort":
                    held.append(
                        [
                            side in info["objects"][role]["held_by"]
                            for side, role in (("left", "green"), ("right", "red"))
                        ]
                    )
                else:
                    held.append([info["grasped"]])
            if terminal or timeout:
                if terminal:
                    event, tick = info["reason"], env.physics_ticks
                break
    finally:
        if full:
            del env.measure_tick
    return (
        event or "end",
        tick or env.physics_ticks,
        np.stack(actual),
        centers,
        held,
        objects,
        setpoints,
    )


def rms(v):
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else None


def original_kinematics(env, drive, side):
    """Reconstruct the original mount for a shared proximity mask and frame."""
    layout = env.station.layout
    old = env._physical_station[side]
    center = layout.mount_edge_margin_m + layout.mount_width_m / 2
    origin = np.array(
        [layout.root_forward_m, layout.working_width_m - center if side == "left" else center, layout.root_height_m]
    )
    root = sapien.Pose(origin + old["root_delta_world_mm"] / 1000)
    return ArmKinematics(
        root, drive.limits[:5], drive.names, offset_deg=old["joint_delta_deg"]
    )


def benchmark(task, ep, profile, output):
    row = replay.cases(STATION)[task, ep]
    data, ids = recording(task, ep)
    env = replay.replay_env(task, ep, STATION, wrist_fit=True)
    try:
        if profile == "physical":
            prepare_station(env)
        scale = demo_degrees(np.ones(6 * len(env.arms)), env.station.arm)
        commands = np.stack(data["action"][ids[:-1]]).astype(float) * scale
        initial = np.asarray(data["observation.state"][ids[0]], dtype=float) * scale
        env.config.max_steps = len(commands)
        start_scene(env, row, initial)
        reason, ticks, scored, *_ = rollout(env, profile, commands, full=False)
        start_scene(env, row, initial)
        start = np.concatenate([d.read() for d in env.drives.values()])
        trace = ContactTrace(env, len(commands)) if output else None
        first, at, actual, centers, held, objects, setpoints = rollout(
            env, profile, commands, full=True, trace=trace
        )
        if (first, at) != (reason, ticks) or len(actual) != len(commands):
            raise RuntimeError("Full-length trace disagrees with the scored event")
        # A terminal event can end a command between two measurement times.
        common = ticks // env.substeps
        np.testing.assert_array_equal(actual[:common], scored[:common])
        measured = np.stack(data["observation.state"][ids[1:]]).astype(float) * scale
        ref_tools = []
        near = []
        common_ref = []
        common_tools = []
        centers = np.stack(centers) * 1000.0
        for i, (side, d) in enumerate(env.drives.items()):
            fk = ArmKinematics.for_follower(d.arm, d)
            role = "green" if side == "left" else "red"
            xyz = (
                np.array([float(row[f"{role}_x_m"]), float(row[f"{role}_y_m"]), 0.015])
                * 1000
            )

            def points(states, fk=fk, i=i):
                return (
                    np.stack([fk.grasp_center(q) for q in states[:, 6 * i : 6 * i + 5]])
                    * 1000
                )

            # Cross-check that physical tool poses agree with reported joints.
            np.testing.assert_allclose(points(actual), centers[:, i], atol=0.01, rtol=0)
            ref = points(measured)
            ref_tools.append(ref)
            if profile == "physical":
                original = original_kinematics(env, d, side)
                common_ref.append(points(measured, original))
                common_tools.append(points(actual, original))
            else:
                common_ref.append(ref)
                common_tools.append(points(actual))
            near.append(np.linalg.norm(common_ref[-1] - xyz, axis=1) < 40)
        common_ref = np.stack(common_ref, axis=1)
        common_tools = np.stack(common_tools, axis=1)
        ref_tools = np.stack(ref_tools, axis=1)
        near = np.stack(near, axis=1)
        error = np.linalg.norm(centers - ref_tools, axis=-1)
        same_frame = np.linalg.norm(common_tools - common_ref, axis=-1)
        original_ref = np.linalg.norm(centers - common_ref, axis=-1)
        diff = (actual - measured).reshape(-1, 6)
        deg = np.abs(diff[:, :5])
        motion = np.diff(actual - measured, axis=0).reshape(-1, 6)[:, :5]
        metrics = {
            "task": task,
            "episode": ep,
            "profile": profile,
            "frames": len(actual),
            "reason": reason,
            "ticks": ticks,
            "initial_jaw_max_change_pp": float(np.max(np.abs(start[5::6] - initial[5::6]))),
            "near_samples": int(near.sum()),
            "arm_mae_deg": float(deg.mean()),
            "arm_rms_deg": rms(deg),
            "jaw_mae_pp": float(np.abs(diff[:, 5]).mean()),
            "step_mae_deg": float(np.abs(motion).mean()),
            "tool_rms_mm": rms(error),
            "near_rms_mm": rms(error[near]),
            "same_fk_rms_mm": rms(same_frame),
            "same_fk_near_rms_mm": rms(same_frame[near]),
            "original_ref_rms_mm": rms(original_ref),
            "original_ref_near_rms_mm": rms(original_ref[near]),
            "tool_median_mm": float(np.median(error)),
            "tool_p95_mm": float(np.percentile(error, 95)),
        }
        if trace is not None:
            if trace.count != env.substeps * len(commands):
                raise RuntimeError("Incomplete solver contact trace")
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output / f"{task}-{ep}-{profile}.npz",
                initial=initial,
                initial_simulated=start,
                command=commands,
                setpoint=setpoints,
                measured=measured,
                simulated=actual,
                tool_mm=centers,
                reference_mm=ref_tools,
                fixed_reference_mm=common_ref,
                fixed_tool_mm=common_tools,
                near=near,
                held=held,
                cubes_m=objects,
                reason=reason,
                ticks=ticks,
                **trace.output,
            )
        return metrics
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test", "train"), default="test")
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=PROFILES,
        default=("response", "tracking"),
        help="One or more drives to evaluate",
    )
    parser.add_argument("--task", choices=replay.ENVS)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--traces",
        action="store_true",
        help="Save aligned arrays under the output directory",
    )
    parser.add_argument(
        "--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1)
    )
    args = parser.parse_args()
    i, n = args.shard
    if not 0 <= i < n:
        parser.error("Use a zero-based shard index below the shard count")
    if args.episode is not None and not args.task:
        parser.error("Choose a task with --episode")
    cases = [
        (t, k)
        for t, k in episodes(args.split)
        if (not args.task or t == args.task)
        and (args.episode is None or k == args.episode)
    ]
    if not cases[i::n]:
        parser.error("No matching recordings in this split and shard")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Provide each profile only once")
    if set(args.profiles) != {"physical"}:
        import torch

        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.split}-{i}-of-{n}.csv"
    with dest.open("x", newline="") as stream:
        writer = None
        for t, k in cases[i::n]:
            for profile in args.profiles:
                row = benchmark(
                    t, k, profile, args.out / "traces" if args.traces else None
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    t,
                    k,
                    profile,
                    row["reason"],
                    round(row["arm_mae_deg"], 4),
                    "deg",
                    flush=True,
                )
    print(dest)


if __name__ == "__main__":
    main()
