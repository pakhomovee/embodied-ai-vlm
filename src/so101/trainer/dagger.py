"""Train a Lift chunk actor on aggregated teacher corrections and its original BC examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Subset

from so101.actuator.targets import JointTargets
from so101.data.alignment import executable
from so101.data.demonstrations import DemonstrationDataset
from so101.data.lerobot_demos import load_sim_demos
from so101.evaluation.rollouts import evaluate, make_env, seed_sequence
from so101.expert.branches import branch_state, label_episode, recovery_windows
from so101.expert.lift import LiftExpert
from so101.policy.actor import InferencePolicy, load_actor, save_actor, save_checkpoint
from so101.policy.observation import ObservationHistory
from .bc import chunk_loss
from .runtime import add_run_options, metrics, start_run, write_json


def query_steps(config, execute, rng):
    """Draw once per time stratum, always at the start of an executed chunk."""
    decisions = np.arange(0, config.max_query_step + 1, execute)
    if len(decisions) < config.queries_per_episode:
        raise ValueError("More queries than available student decisions")
    return [int(rng.choice(group)) for group in np.array_split(decisions, config.queries_per_episode)]


@torch.inference_mode()
def student_prefix(env, policy, seed, steps):
    """Stop at the last query, without ever applying a teacher action."""
    policy.actor.eval()
    block = policy.execute == policy.history.stride
    history = ObservationHistory(policy.history.targets, policy.history.size,
                                 1 if block else policy.history.stride)
    env.capture_images = True
    obs, _ = env.reset(seed=seed)
    history.targets.validate_drive(env.drives["right"])
    commands, inputs, states = [], [], []
    while not env.done:
        item = history.encode(obs)
        if env.steps in steps:
            inputs.append(item)
            states.append(branch_state(env))
            if env.steps == steps[-1]:
                break
        batch = {key: torch.as_tensor(value, device=policy.device)[None] for key, value in item.items()}
        plan = policy.actor(**batch)[0, :policy.execute].cpu().numpy()
        for i, proposal in enumerate(plan):
            last = i + 1 == policy.execute
            env.capture_images = last or not block
            command = history.command(proposal)
            obs, _, _, _, info = env.step(command)
            if not np.array_equal(info["applied_action"], command):
                raise RuntimeError("Student target changed at the simulator drive")
            commands.append(command)
            if env.done:
                break
            if not block and not last:
                history.encode(obs)
    return inputs, states, np.asarray(commands, dtype=np.float32).reshape(-1, 6)


def collect(policy, checkpoint, seeds, config, overrides, rng, folder):
    """Generate student-only RGB histories and pair them with replayed expert branches."""
    folder.mkdir(parents=True)
    env = make_env("lift", overrides)
    pending, rows, examples = [], [], []
    try:
        if env.config.control_hz != 30 or not env.required_ticks or config.max_query_step >= env.config.max_steps:
            raise ValueError("Require Lift hold at 30 Hz with query steps inside the episode")
        with ProcessPoolExecutor(config.workers, mp_context=get_context("spawn")) as pool:
            for seed in seeds:
                steps = query_steps(config, policy.execute, rng)
                inputs, states, commands = student_prefix(env, policy, seed, steps)
                steps = steps[:len(inputs)]
                job = None
                if steps:
                    job = pool.submit(label_episode, seed, commands, steps, states,
                                      checkpoint["model"]["horizon"], checkpoint["targets"], overrides)
                windows, reason = [], None
                if steps and config.recovery_per_phase and not env.done:
                    prev = commands[-1] if len(commands) else env.drives["right"].read()
                    windows, reason = recovery_windows(env, LiftExpert(policy.history.targets), prev,
                                                       checkpoint["model"], config.recovery_per_phase)
                pending.append((seed, steps, inputs, commands, job, windows, reason))
            for seed, steps, inputs, commands, job, windows, reason in pending:
                row = dict(episode=f"dagger-{seed}", seed=seed, split="train", source="dagger",
                           steps=len(commands), queries=len(steps), recovery=reason, recovery_windows=len(windows))
                rows.append(row)
                if job is None:
                    continue
                actions, mask = job.result()
                path = folder / f"{seed}.npz"
                phases = ["student"] * len(steps)
                if windows:
                    offsets, labels, extra, future, valid = zip(*windows, strict=True)
                    steps = steps + [steps[-1] + offset for offset in offsets]
                    phases.extend(labels)
                    inputs.extend(extra)
                    actions = np.concatenate([actions, np.stack(future)])
                    mask = np.concatenate([mask, np.stack(valid)])
                np.savez_compressed(path, steps=steps, phases=phases, commands=commands, actions=actions, mask=mask,
                                    **{key: np.stack([item[key] for item in inputs]) for key in inputs[0]})
                row.update(file=str(path.relative_to(folder.parent)),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                examples.extend(zip(inputs, actions, mask, strict=True))
    finally:
        env.close()
    if not examples:
        raise RuntimeError("No student decisions reached the selected query steps")
    return examples, rows


def original_data(root, manifest, targets, model):
    """Preserve the exact parent split, including excluded episodes."""
    expected = {row["episode"]: row for row in manifest["episodes"]
                if row["split"] == "train" and row["used_steps"] > 0}
    demos = []
    for demo in load_sim_demos(root, "lift", targets):
        row = expected.get(demo.directory.name)
        if row is None:
            continue
        if (row["metadata_and_rows_sha256"] != demo.digest or demo.seed != row["seed"]
                or len(demo.actions) != row["used_steps"] or not executable(demo, targets)):
            raise ValueError(f"BC manifest or command mismatch for {demo.directory.name}")
        demos.append(demo)
    if not demos or len(demos) != len(expected):
        raise ValueError("Missing original Lift training episodes from the BC manifest")
    return DemonstrationDataset(demos, targets, (model["width"], model["height"]),
                                horizon=model["horizon"], history_stride=model["history_stride"],
                                video_cache_size=len(demos))


def train_epoch(actor, optimizer, corrections, originals, config, rng, device):
    # Match the aggregate size without duplicating the original images in RAM.
    indices = rng.integers(len(originals), size=len(corrections))
    anchors = Subset(originals, sorted(indices))
    mixed = ConcatDataset([anchors, corrections])
    loader = DataLoader(mixed, batch_size=config.batch_size, shuffle=True)
    actor.train()
    if config.freeze_encoder:
        actor.encoder.eval()  # also freeze running batch-normalization statistics
    total = 0
    for inputs, action, mask in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        loss = chunk_loss(actor(**inputs), action.to(device), mask.to(device))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite DAgger loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        optimizer.step()
        total += float(loss.detach()) * len(action)
    return total / len(mixed)


def round_schedule(cfg, excluded):
    """Preserve student seeds across paired runs, drawing optional demos after them."""
    n = cfg.episodes_per_round
    groups = cfg.rounds * n
    seeds = seed_sequence(cfg.seed_start, groups + cfg.initial_expert_episodes, excluded)
    if cfg.initial_expert_episodes:
        if not cfg.recovery_per_phase:
            raise ValueError("Expert pretraining requires positive recovery_per_phase")
        warmup = OmegaConf.merge(cfg, {"queries_per_episode": 1, "max_query_step": 0})
        yield "expert", seeds[groups:], warmup
    for start in range(0, groups, n):
        yield "student", seeds[start:start+n], cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--bc-checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1/sim/lift"))
    args = parser.parse_args(argv)
    actor, checkpoint = load_actor(args.bc_checkpoint, "cpu")
    if args.task != "lift" or checkpoint["task"] != "lift" or checkpoint["version"] != 2:
        parser.error("DAgger requires a v2 Lift chunk checkpoint")
    path = args.manifest or args.bc_checkpoint.with_name("dataset.json")
    if not path.is_file() or not (args.data / "provenance.json").is_file():
        parser.error("Provide the BC dataset.json via --manifest and the prepared Lift directory via --data")
    manifest = json.loads(path.read_text())
    model, targets = checkpoint["model"], checkpoint["targets"]
    originals = original_data(args.data, manifest, JointTargets(**targets), model)
    settings, device, output = start_run(args, preset="dagger")
    cfg = settings.dagger
    if (min(cfg.rounds, cfg.episodes_per_round, cfg.queries_per_episode, cfg.workers,
            cfg.epochs, cfg.batch_size, cfg.learning_rate, cfg.evaluation_episodes) <= 0
            or min(cfg.initial_expert_episodes, cfg.max_query_step, cfg.seed_start,
                   cfg.evaluation_seed_start, cfg.recovery_per_phase) < 0):
        parser.error("Use positive counts and learning rate, nonnegative steps and seeds")
    rng = np.random.default_rng(args.seed)
    excluded = {row["seed"] for row in manifest["episodes"]}
    validation = seed_sequence(cfg.evaluation_seed_start, cfg.evaluation_episodes, excluded)
    schedule = list(round_schedule(cfg, excluded.union(validation)))
    manifest.update(data_root=str(args.data.resolve()), validation_seeds=validation,
                    bc_checkpoint_sha256=hashlib.sha256(args.bc_checkpoint.read_bytes()).hexdigest())
    write_json(output / "dataset.json", manifest)
    actor.to(device)
    if cfg.freeze_encoder:
        actor.encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate, weight_decay=1e-4)
    policy = InferencePolicy(actor, "lift", model, targets, device)
    corrections, best = [], None
    for iteration in range(len(schedule) + 1):
        entry = {"round": iteration}
        if iteration:
            stage, seeds, collection_cfg = schedule[iteration - 1]
            entry["stage"] = stage
            new, rows = collect(policy, checkpoint, seeds, collection_cfg, args.env_override, rng,
                                output / f"round-{iteration:03}")
            if stage == "expert":
                for row in rows:
                    row["source"] = "expert_reset"
            corrections.extend(new)
            manifest["episodes"].extend(rows)
            write_json(output / "dataset.json", manifest)
            entry["new_queries"] = sum(r["queries"] for r in rows)
            entry["recovery_windows"] = sum(r["recovery_windows"] for r in rows)
            entry["train_l1"] = [train_epoch(actor, optimizer, corrections, originals, cfg, rng, device)
                                 for _ in range(cfg.epochs)]
            save_actor(output / "latest.pt", actor, "lift", model, targets)
            save_checkpoint(output / "training.pt", {"round": iteration, "actor": actor.state_dict(),
                                                      "optimizer": optimizer.state_dict()})
        actor.eval()
        report = evaluate(policy, validation, args.env_override,
                          decision_frames=policy.execute == policy.history.stride)
        write_json(output / f"validation-{iteration:03}.json", report)
        keys = ("success_rate", "height_success_rate_by_300", "pickup_rate_by_300", "grasp_rate")
        score = tuple(report[key] for key in keys)
        if best is None or score > best:
            best = score
            save_actor(output / "best.pt", actor, "lift", model, targets)
            write_json(output / "best.json", {"round": iteration, "selection_score": score})
        entry.update(aggregate_windows=len(corrections), **{key: report[key] for key in keys})
        metrics(output / "metrics.jsonl", entry)
