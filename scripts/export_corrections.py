"""Verify intervention successes and export a separate prepared LeRobot v3 collection."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.lerobot_export import encode, load_episodes, publish_episodes
from so101.data.recording import replay


def prepare(episode, task, targets):
    meta = episode.metadata
    start = meta["expert_start"]
    previous = episode.steps[0]["state"]["right_arm"]
    phases = []
    first_grasp = None
    for i, row in enumerate(episode.steps):
        action = np.asarray(row["applied_action"], np.float32)
        if not np.array_equal(action, targets.command(targets.label(action), previous)):
            raise ValueError(f"{episode.directory}: command mismatch at {i}")
        previous = action
        if row["grasped"] and first_grasp is None:
            first_grasp = i
        phase = "approach" if first_grasp is None else "lift"
        if task == "lift" and row["first_crossing_tick"] is not None:
            phase = "hold"
        elif task == "stack" and row["first_pickup_tick"] is not None:
            phase = "release" if row["released"] or row["red_supported_by_green"] else "carry"
        phases.append(phase)
    if first_grasp is not None:
        for i in range(max(0, first_grasp - 15), first_grasp + 1):
            phases[i] = "closure"
    meta.update(source="bc_replay", source_digest=episode.digest, original_steps=len(phases),
                phases=phases, verified_intervention=True, criterion="hold" if task == "lift" else "stack",
                recovery=dict(kind="intervention", operator=meta["operator"], operator_start=start,
                              policy_sha256=meta["policy_sha256"]))
    meta.setdefault("first_pickup_tick", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["lift", "stack"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("dataset/lerobot-v3-bc-v1/sim"))
    args = parser.parse_args()
    task = args.task
    if task == "lift":
        from so101.simulator.lift_env import LiftEnv as Environment
    else:
        from so101.simulator.stack_env import StackEnv as Environment
    reference = args.reference.resolve() / task
    args.output = args.output.resolve()
    if args.output.exists() or reference.parent.parent in args.output.parents:
        parser.error("Choose a fresh output directory outside the reference release")
    specs = json.loads((reference / "meta/info.json").read_text())
    cameras = [key for key, feature in specs["features"].items() if feature["dtype"] == "video"]
    all_trials = load_episodes(args.source.resolve(), task, specs["features"]["action"]["names"], cameras, 30)
    targets = JointTargets(**compose_run("training").targets)
    expected = OmegaConf.to_container(compose_run("lift_hold_env" if task == "lift" else "stack_env"), resolve=True)
    verified, seen = [], set()
    for trial in all_trials:
        meta = trial.metadata
        if (meta["source"] != "intervention" or meta["outcome"] != "success"
                or not 0 < meta.get("expert_start", 0) < len(trial.steps)):
            continue
        seed = meta["reset"]["seed"]
        if not 800000 <= seed < 900000 or seed in seen or meta["config"] != expected:
            raise ValueError(f"{trial.directory}: duplicate seed or incompatible scene")
        replay(trial.directory, Environment)
        prepare(trial, task, targets)
        verified.append(trial)
        seen.add(seed)
    if not verified:
        parser.error("No verified interventions to export")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as cache, duckdb.connect() as conn:
        stats = {(i, cam): encode(args.output, Path(cache), i, ep, cam, 30)
                 for i, ep in enumerate(verified) for cam in cameras}
        publish_episodes(conn, reference, args.output, task, verified, stats)
    files = sorted(p for p in args.output.rglob("*") if p.is_file())
    with (args.output / "SHA256SUMS").open("x") as f:
        for p in files:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.output)}\n")
    print(f"Verified {len(verified)} of {len(all_trials)} nonempty trials in {args.output}")


if __name__ == "__main__":
    main()
