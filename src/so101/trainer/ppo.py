"""Train residual PPO on frozen BC chunks or fine-tune a single-command BC actor."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import torch
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from so101.evaluation.rollouts import evaluate, seed_sequence
from so101.policy.actor import InferencePolicy, ResidualActor, load_actor, save_actor, save_checkpoint
from . import grpo, residual
from .parallel import EnvironmentPool
from .runtime import add_run_options, metrics, start_run, write_json


LOG_PROB = "action_log_prob"


def make_critic(features, device):
    critic_net = nn.Sequential(nn.Linear(features, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                               nn.Linear(128, 1)).to(device)
    nn.init.zeros_(critic_net[-1].weight)
    nn.init.zeros_(critic_net[-1].bias)
    return ValueOperator(critic_net, in_keys=["critic_state"])


def operators(actor, features, config, device):
    policy = ProbabilisticActor(TensorDictModule(actor, ["rgb", "joints"], ["loc", "scale"]),
                                in_keys=["loc", "scale"], out_keys=["action"], return_log_prob=True,
                                log_prob_key=LOG_PROB, distribution_class=TanhNormal,
                                distribution_kwargs={"event_dims": 1})
    critic = make_critic(features, device)
    objective = ClipPPOLoss(policy, critic, clip_epsilon=config.clip, entropy_bonus=False,
                            normalize_advantage=False, functional=False)
    objective.set_keys(sample_log_prob=LOG_PROB)
    return policy.eval(), critic, objective


@torch.no_grad()
def collect(pool, policy, config, device, next_seed, *, execute=None, close_after=False):
    steps = []
    episodes = []
    observations = pool.observations
    for step in range(config.rollout_steps):
        current = TensorDict({key: torch.from_numpy(np.stack([observation[key] for observation in observations]))
                              for key in observations[0]}, batch_size=(len(observations),))
        if execute is not None:
            current, commands = residual.sample(policy, current, device, config.residual_std, execute)
        else:
            with set_exploration_type(ExplorationType.RANDOM):
                proposal = policy(current.select("rgb", "joints").to(device))
            current["action"] = proposal["action"].cpu()
            current[LOG_PROB] = proposal[LOG_PROB].cpu()
            commands = current["action"].numpy()
        replies = pool.step(commands)
        current["steps_to_next_obs"] = torch.tensor([row["controls"] for row in replies])
        current["limited_axes"] = torch.tensor([row["limited_axes"] for row in replies])
        following, rewards, terminated, truncated, applied = [], [], [], [], []
        finished = []
        for index, reply in enumerate(replies):
            following.append(reply["critic"])
            rewards.append(reply["reward"])
            terminated.append(reply["terminated"])
            truncated.append(reply["truncated"])
            applied.append(reply["applied_action"])
            if reply["terminated"] or reply["truncated"]:
                episodes.append({"worker": index, **reply["episode"]})
                finished.append(index)
            else:
                observations[index] = reply["inputs"]
        if close_after and step == config.rollout_steps - 1:
            if len(finished) < pool.count:
                for index, row in enumerate(pool.summaries()):
                    if row and not row["completed"]:
                        episodes.append({"worker": index, **row})
        elif finished:
            pool.reset_at(finished, [next_seed() for _ in finished])
        terminal = torch.tensor(terminated).unsqueeze(-1)
        timeout = torch.tensor(truncated).unsqueeze(-1)
        current["applied_action"] = torch.from_numpy(np.stack(applied))
        current["next"] = TensorDict({"critic_state": torch.from_numpy(np.stack(following)),
                                      "reward": torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1),
                                      "terminated": terminal, "truncated": timeout,
                                      "done": terminal | timeout}, batch_size=(len(observations),))
        steps.append(current)
    return torch.stack(steps).contiguous(), episodes


@torch.no_grad()
def calculate_advantage(rollout, critic, gae, device):
    # Keep images on host memory and evaluate the value function on real next states,
    # including the final observation before an automatic reset at a timeout.
    for data in (rollout, rollout["next"]):
        values = critic(data.select("critic_state").to(device))["state_value"]
        data["state_value"] = values.cpu()
    gae(rollout, time_dim=0)
    advantage = rollout["advantage"]
    rollout["advantage"] = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    return rollout.reshape(-1)


def update(rollout, objective, optimizer, config, device, train_actor):
    total_loss = total_kl = 0.0
    batches = 0
    for _ in range(config.epochs):
        for indices in torch.randperm(len(rollout)).split(config.batch_size):
            batch = rollout[indices].to(device)
            losses = objective(batch)
            if train_actor:
                loss = losses["loss_objective"] + losses["loss_critic"]
            else:
                loss = losses["loss_critic"]
            kl = float(losses["kl_approx"].detach())
            if not torch.isfinite(loss) or not np.isfinite(kl):
                raise RuntimeError("Non-finite PPO loss or KL")
            if kl > config.target_kl and batches:
                return total_loss / batches, kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(objective.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            total_kl += kl
            batches += 1
            if kl > config.target_kl:
                return total_loss / batches, total_kl / batches
    return total_loss / batches, total_kl / batches


def restore_training(critic, optimizer, resume_state, device):
    if critic is not None:
        critic.load_state_dict(resume_state["critic"])
    optimizer.load_state_dict(resume_state["optimizer"])
    torch.set_rng_state(resume_state["torch_rng"])
    if device == "cuda" and "cuda_rng" in resume_state:
        torch.cuda.set_rng_state(resume_state["cuda_rng"])


def score(report):
    return (report["success_rate"], report.get("hold_1s_rate", 0),
            report.get("height_success_rate_by_300", 0), report.get("pickup_rate_by_300", 0),
            report.get("grasp_rate", 0))


def log_episodes(output, iteration, episodes):
    with (output / "episodes.jsonl").open("a") as stream:
        for row in episodes:
            stream.write(json.dumps({"update": iteration, **row}, allow_nan=False) + "\n")
    completed = [row for row in episodes if row["completed"]]
    milestones = ("contact", "grasped", "pickup", "height_crossing", "hold_1s", "success")
    return {"episodes": len(completed), "interrupted": len(episodes) - len(completed),
            "outcomes": dict(Counter(row["reason"] for row in completed)),
            "stages": dict(Counter(row["stage"] for row in completed)),
            "milestones": {key: sum(row.get(key, False) for row in completed) for key in milestones}}


def main(argv=None, *, algorithm="ppo"):
    grouped = algorithm == "grpo"
    parser = argparse.ArgumentParser(description=grpo.__doc__ if grouped else __doc__)
    add_run_options(parser)
    parser.add_argument("--bc-checkpoint", required=True)
    parser.add_argument("--manifest", help="Defaults to dataset.json beside the BC checkpoint")
    parser.add_argument("--resume", action="store_true", help="Continue from training.pt in the output directory")
    args = parser.parse_args(argv)
    if not Path(args.bc_checkpoint).is_file():
        parser.error(f"Missing BC checkpoint: {args.bc_checkpoint}")
    base, checkpoint = load_actor(args.bc_checkpoint, "cpu")
    if checkpoint["task"] != args.task or checkpoint["version"] not in (1, 2):
        parser.error("Supply a matching v1 or v2 BC checkpoint. For resume use the original BC file.")
    chunk = checkpoint["version"] == 2
    if grouped and not chunk:
        parser.error("GRPO requires a v2 chunk BC checkpoint")
    model, targets = checkpoint["model"], checkpoint["targets"]
    manifest = Path(args.manifest) if args.manifest else Path(args.bc_checkpoint).with_name("dataset.json")
    if not manifest.is_file():
        parser.error(f"Missing demonstration manifest: {manifest}. Use --manifest to specify its path.")
    dataset = json.loads(manifest.read_text())
    demo_seeds = {row["seed"] for row in dataset["episodes"]}
    preset = "grpo" if grouped else ("chunk_ppo" if chunk else "training")
    settings, device, output = start_run(args, resume=args.resume, preset=preset)
    config = settings[algorithm]
    if (min(config.updates, config.environments, config.epochs, config.evaluation_interval) < 1
            or config.evaluation_episodes < 0):
        parser.error("Training counts must be positive, except evaluation_episodes may be zero")
    if grouped:
        if config.group_size < 2 or config.groups_per_update < 1:
            parser.error("GRPO needs at least one group with at least two trajectories")
        if not 0 <= config.curriculum_groups <= config.groups_per_update:
            parser.error("curriculum_groups must be between zero and groups_per_update")
        if config.curriculum_groups and (args.task != "lift" or not config.curriculum_episodes):
            parser.error("The optional curriculum requires Lift and grpo.curriculum_episodes")
        if not 0 < config.clip < 1 or config.actor_learning_rate <= 0:
            parser.error("GRPO needs a clip in (0, 1) and a positive learning rate")
    elif min(config.rollout_steps, config.batch_size, config.get("critic_epochs", 1)) < 1:
        parser.error("PPO needs positive rollout_steps, batch_size and critic_epochs")
    if chunk and (config.residual_std <= 0 or config.target_kl <= 0):
        parser.error("Residual training requires positive residual_std and target_kl")

    standardize = grouped and config.standardize_features
    actor = (ResidualActor(base, targets, standardize_features=standardize) if chunk else base).to(device).eval()
    trainable = actor.head if chunk else actor
    inference = InferencePolicy(actor, args.task, model, targets, device)
    with Path(args.bc_checkpoint).open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    seeds = seed_sequence(config.get("evaluation_seed_start", 300_000), config.evaluation_episodes, demo_seeds)
    rng = np.random.default_rng(args.seed)

    def next_seed():
        while True:
            seed = int(rng.integers(10_000_000, 2**32))
            if seed not in demo_seeds and seed not in seeds:
                return seed

    resume_state = None
    completed = 0
    if args.resume:
        resume_path = output / "training.pt"
        if not resume_path.exists():
            parser.error(f"No training checkpoint in {output}")
        resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_state.get("algorithm", "ppo") != algorithm:
            parser.error("Resume with the same training algorithm")
        if resume_state.get("bc_sha256", fingerprint) != fingerprint or dataset != json.loads(
                (output / "dataset.json").read_text()):
            parser.error("Resume requires the original BC checkpoint and dataset")
        if grouped:
            metadata = json.loads((output / "run.json").read_text())
            previous = metadata["training"]["grpo"]
            previous.setdefault("curriculum_criterion", "hold_1s")
            previous.setdefault("standardize_features", False)
            if (any(previous.get(k) != v for k, v in config.items() if k != "updates")
                    or metadata["arguments"]["env_override"] != args.env_override
                    or metadata["seed"] != args.seed):
                parser.error("Resume GRPO with the original seed and settings. Only the update budget can change.")
            if previous["updates"] != config.updates:
                previous["updates"] = config.updates
                metadata["arguments"]["overrides"] = args.overrides
                write_json(output / "run.json", metadata)
        completed = int(resume_state["update"])
        rng.bit_generator.state = resume_state["seed_generator"]
    else:
        write_json(output / "dataset.json", dataset)

    curriculum = []
    if grouped and config.curriculum_groups:
        if resume_state is None:
            curriculum = grpo.curriculum_seeds(
                config.curriculum_episodes, demo_seeds.union(seeds), criterion=config.curriculum_criterion)
            write_json(output / "curriculum.json", curriculum)
        else:
            curriculum = json.loads((output / "curriculum.json").read_text())
        if len(curriculum) < config.curriculum_groups or demo_seeds.union(seeds).intersection(curriculum):
            parser.error("Insufficient eligible training seeds or overlap with demo/validation seeds")

    reward = {"success_only": True} if grouped else {
        "shaping": float(config.shaping), "gamma": float(config.gamma), "fall_penalty": float(config.fall_penalty)
    }
    best = max((score(json.loads(path.read_text())) for path in output.glob("validation-*.json")), default=())

    def validate(iteration):
        nonlocal best
        report = evaluate(inference, seeds, args.env_override, workers=int(config.environments))
        write_json(output / f"validation-{iteration:03}.json", report)
        if score(report) > best:
            best = score(report)
            save_actor(output / "best.pt", actor, args.task, model, targets)
            write_json(output / "best.json", {"update": iteration, "metric": "success_rate",
                                              "value": report["success_rate"], "score": best})
        print(json.dumps({"validation": iteration, "success_rate": report["success_rate"],
                          "grasp_rate": report["grasp_rate"], "pickup_rate": report["pickup_rate"],
                          "hold_1s_rate": report.get("hold_1s_rate")}), flush=True)
        return report

    if resume_state is not None:
        trainable.load_state_dict(resume_state["actor"])
    validation_due = chunk if resume_state is None else resume_state.get("validation_due", True)
    if seeds and validation_due and not (output / f"validation-{completed:03}.json").exists():
        validate(completed)
    if completed >= config.updates:
        return

    def open_pool():
        opened = EnvironmentPool(int(config.environments), args.task, dict(model), dict(targets), reward,
                                 args.env_override)
        try:
            if not grouped:
                opened.reset(next_seed() for _ in range(config.environments))
            return opened
        except BaseException:
            opened.close()
            raise

    pool = open_pool()
    try:
        critic = None
        params = [{"params": trainable.parameters(), "lr": config.actor_learning_rate}]
        if not grouped:
            features = pool.observations[0]["critic_state"].size
            if chunk:
                policy, critic = actor, make_critic(features, device)
            else:
                policy, critic, objective = operators(actor, features, config, device)
            # TorchRL raises gamma to steps_to_next_obs, including short terminal chunks.
            gae = GAE(gamma=config.gamma, lmbda=config.gae_lambda, value_network=None, vectorized=False)
            params.append({"params": critic.parameters(), "lr": config.critic_learning_rate})
        optimizer = torch.optim.Adam(params)
        if resume_state is not None:
            restore_training(critic, optimizer, resume_state, device)
        for iteration in range(completed + 1, config.updates + 1):
            checkpoint_due = iteration % config.evaluation_interval == 0 or iteration == config.updates
            close_after = checkpoint_due and (bool(seeds) or iteration == config.updates)
            start = perf_counter()
            if grouped:
                selected = []
                if curriculum:
                    selected = rng.choice(curriculum, config.curriculum_groups, replace=False).tolist()
                batch, episodes, controls, limited = grpo.collect(
                    pool, actor, config, device, next_seed, model["execute"], curriculum=selected)
                collection_s = perf_counter() - start
                if iteration == 1 and standardize:
                    # The last layer is still zero, so fitting cannot change the
                    # behavior policy. Resume always restores these frozen buffers.
                    actor.head[0].fit(batch["features"])
                stats = grpo.update(batch, episodes, actor, optimizer, config)
            else:
                rollout, episodes = collect(pool, policy, config, device, next_seed,
                                            execute=model.get("execute"), close_after=close_after)
                collection_s = perf_counter() - start
                controls = int(rollout["steps_to_next_obs"].sum())
                batch = calculate_advantage(rollout, critic, gae, device)
                limited = int(batch["limited_axes"].sum())
                train_actor = iteration > config.critic_warmup_updates
                if chunk:
                    stats = residual.update(batch.to(device), actor, critic, optimizer, config, train_actor)
                else:
                    loss, kl = update(batch, objective, optimizer, config, device, train_actor)
                    stats = {"loss": loss, "kl": kl}
                stats["reward"] = float(batch["next", "reward"].mean())
            summary = log_episodes(output, iteration, episodes)
            entry = {"algorithm": algorithm, "update": iteration, "transitions": len(batch),
                     "controls": controls, **summary, **stats, "limited_fraction": limited / (6 * controls),
                     "collection_steps_s": controls / collection_s}
            if device == "cuda":
                entry["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
            if not chunk or checkpoint_due:
                save_actor(output / "latest.pt", actor, args.task, model, targets)
            if chunk or checkpoint_due:
                # Residual checkpoints are small enough to save after every update.
                state = {"update": iteration, "actor": trainable.state_dict(), "bc_sha256": fingerprint,
                         "algorithm": algorithm, "validation_due": checkpoint_due,
                         "optimizer": optimizer.state_dict(),
                         "torch_rng": torch.get_rng_state(), "seed_generator": rng.bit_generator.state}
                if critic is not None:
                    state["critic"] = critic.state_dict()
                if device == "cuda":
                    state["cuda_rng"] = torch.cuda.get_rng_state()
                save_checkpoint(output / "training.pt", state)
            if checkpoint_due and seeds:
                # Avoid overlapping training and validation camera buffers on 16 GB GPUs.
                pool.close()
                entry["success_rate"] = validate(iteration)["success_rate"]
            metrics(output / "metrics.jsonl", entry)
            if close_after and iteration < config.updates:
                pool = open_pool()
    finally:
        pool.close()
