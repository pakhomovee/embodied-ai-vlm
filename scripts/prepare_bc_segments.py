"""Reconstruct and verify additional training-only Stack segments from the original archive."""
import argparse
import gzip
import json
from pathlib import Path

import duckdb
import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.lerobot_download import collection_files
from so101.data.recording import sampled_poses
from so101.data.segments import cuts, file_hash, RAW_CHECKSUM, RESET_SHIFTS, TOLERANCE, CONTEXT
from so101.evaluation.placement import released_stack
from so101.policy.observation import resize_views
from so101.simulator.pickup import PickupTracker
from so101.simulator.stack_env import StackEnv
from so101.trainer.runtime import write_json


def verify_archive(root):
    files = collection_files((root / "SHA256SUMS").read_bytes(), "lerobot-v3", [("sim", "stack")], RAW_CHECKSUM)
    for item in files:
        if file_hash(root / item["path"]) != item["sha256"]:
            raise ValueError(f"Original release checksum mismatch for {item['path']}")


def candidates(root):
    """Select by original parent. Never promote a held-out scene, even after a reset."""
    p = root / "sim/stack"
    episodes = json.loads((p / "provenance.json").read_text())["episodes"]
    annotations = cuts()
    with duckdb.connect() as db:
        for record in episodes:
            name = record["original_episode"]
            row = annotations.get(name)
            if not row or row["split"] == "validation":
                continue
            meta = record["recording"]
            timeout = row["split"] == "outside" and meta["outcome"] == "timeout"
            if not timeout and not row["second_candidate_start"]:
                continue
            if (meta["source"] != "leader" or meta["outcome"] != row["outcome"]
                    or meta["config"]["control_hz"] != 30 or meta["steps"] != int(row["original_length"])):
                raise ValueError(f"Unexpected Stack parent {name}")
            data = db.execute('SELECT frame_index,"observation.state",action FROM read_parquet(?) '
                              'WHERE episode_index=? ORDER BY frame_index',
                              [str(p / "data/*/*.parquet"), record["episode_index"]]).fetchall()
            if [r[0] for r in data] != list(range(meta["steps"])):
                raise ValueError(f"Misaligned recording {name}")
            states, commands = (np.asarray([r[k] for r in data], np.float32) for k in (1, 2))
            with gzip.open(p / record["diagnostics"]) as f:
                rows = [json.loads(line) for line in f]
            if timeout:
                yield name, meta, states, commands, rows, 0, int(row["original_stop_exclusive"])
            if row["second_candidate_start"]:
                yield (name, meta, states, commands, rows, int(row["second_candidate_start"]),
                       int(row["second_candidate_stop_exclusive"]))


def settled(rows):
    return all(r["released"] and r["stable"] and r["green_supported_by_table"]
               and not r["red_supported_by_green"] and max(map(abs, r["bottom_heights_m"].values())) < .001
               for r in rows)


def restore(env, states, commands, rows, start):
    """Approximate a settled scene. Replay incoming context and regenerate both RGB views."""
    import sapien
    i = start - CONTEXT
    sample = rows[i-1]
    if i < 1 or not settled(rows[i-1:i+14]):
        raise ValueError("Secondary attempt does not start on a settled table")
    for color, cube in env.cubes.items():
        pose = sample["object_poses"][color]
        cube.body.entity.set_pose(sapien.Pose(pose[:3], pose[3:]))
        cube.body.set_linear_velocity(np.zeros(3))
        cube.body.set_angular_velocity(np.zeros(3))
    drive = env.drives["right"]
    q = drive.arm.qpos.copy()
    angles = np.deg2rad(states[i])
    angles[-1] = drive.gripper_min + (drive.gripper_max - drive.gripper_min) * states[i, -1] / 100
    q[drive.indices] = angles
    drive.arm.set_qpos(q)
    drive.arm.set_qvel(np.zeros_like(q))
    previous = drive.apply(commands[i-1])
    env.pickup = PickupTracker(env.station.scene.physics_hz, env.measure()[0])
    return env.observe(), previous


def replay(candidate, targets, size=None):
    """Stop at the first qualifying dwell. Never train on a removal or on a verification hold."""
    name, meta, states, commands, rows, start, stop = candidate
    context = CONTEXT if start else 0
    seed = meta["reset"]["seed"]
    env = StackEnv(OmegaConf.create(meta["config"]))
    env.capture_images = size is not None
    samples, actions, images, dwell = [], [], [], []
    def tick(info, _):
        if released_stack(info):
            dwell.append(info["center_offset_m"])
        else:
            dwell.clear()
    try:
        obs, reset = env.reset(seed=seed)
        if env.required_ticks != 120 or env.substeps != 8 or sampled_poses(reset["spawn"]) != sampled_poses(meta["reset"]["spawn"]):
            raise ValueError(f"Incompatible Stack reset {name}")
        targets.validate_drive(env.drives["right"])
        previous = obs["state"]["right_arm"]
        if start:
            obs, previous = restore(env, states, commands, rows, start)
        initial = previous.copy()
        for i in range(start-context, stop+30):
            action = targets.demonstration(commands[min(i, stop-1)], previous)
            samples.append(obs["state"]["right_arm"])
            actions.append(action)
            if size:
                images.append(resize_views(obs["images"], size))
            obs, _, term, trunc, info = env.step(action, observe_tick=tick)
            previous = np.asarray(info["applied_action"], np.float32)
            if not np.array_equal(action, previous):
                raise ValueError(f"Clipped action in {name}")
            if i < start and (info["grasped"] or not info["released"] or not info["stable"]
                              or max(map(abs, info["bottom_heights_m"].values())) >= .001):
                return "unstable_reset"
            if len(dwell) >= env.required_ticks:
                offset = max(dwell[:env.required_ticks])
                if offset > TOLERANCE:
                    return "outside_tolerance"
                if not env.pickup.first_pickup_tick or env.pickup.first_pickup_tick <= context*env.substeps:
                    return "no_fresh_pickup"
                if not term:
                    for _ in range(30):
                        if env.done:
                            return "incomplete_hold"
                        _, _, done, _, check = env.step(action, observe_tick=tick)
                        if len(dwell) < env.required_ticks or max(dwell) > TOLERANCE:
                            return "unstable_hold"
                        if done and check["reason"] == "success":
                            break
                details = dict(parent=name, seed=seed, source="secondary" if start else "timeout",
                               start=start, stop=stop, context=context, steps=len(actions),
                               pickup_tick=env.pickup.first_pickup_tick, max_offset_mm=offset*1000)
                return details, dict(states=np.stack(samples), actions=np.stack(actions), initial=initial,
                                     rgb=np.stack(images) if images else None)
            if term or trunc:
                break
        return "no_stable_stack"
    finally:
        env.close()


def build(root, destination, size):
    verify_archive(root)
    targets = JointTargets(**compose_run("training").targets)
    results = []
    destination.parent.mkdir(exist_ok=True, parents=True)
    for candidate in candidates(root):
        name, meta, _, _, rows, first, stop = candidate
        trials = []
        for shift in RESET_SHIFTS if first else (0,):
            # Only slide within the SAME released table interval. Keep the
            # first verified reconstruction, never the one with lowest error.
            if shift and not settled(rows[first-CONTEXT-1:first+shift-CONTEXT+14]):
                break
            start = first + shift
            attempt = (*candidate[:-2], start, stop)
            result = replay(attempt, targets)
            if not isinstance(result, str):
                break
            trials.append(dict(start=start, reason=result))
        record = dict(parent=name, start=start, seed=meta["reset"]["seed"], rejected_starts=trials)
        if isinstance(result, str):
            record["rejected"] = result
        else:
            check, expected = result
            rendered = replay(attempt, targets, size)
            if (isinstance(rendered, str) or rendered[0] != check
                    or any(not np.array_equal(rendered[1][k], expected[k]) for k in ("states", "actions", "initial"))):
                record["rejected"] = "render_divergence"
            else:
                path = destination.parent / f"{name}-{start}.npz"
                # The supplemental sampler can access every clip in one batch.
                # Memory-map images so workers need no repeated decompression.
                np.save(path.with_suffix(".npy"), rendered[1].pop("rgb"))
                np.savez_compressed(path, **rendered[1])
                record.update(check, file=path.name, sha256=file_hash(path),
                              rgb_sha256=file_hash(path.with_suffix(".npy")))
        results.append(record)
        print(record, flush=True)
    if not any("file" in r for r in results):
        raise ValueError("No verified additions for D6. Refusing to duplicate D5.")
    write_json(destination, dict(version=1, archive_sha256=RAW_CHECKSUM, size=size, candidates=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = compose_run("training").model
    build(args.archive.resolve(), args.output.resolve(), (model.width, model.height))
