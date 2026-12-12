"""Fine-tune a BC actor directly with PPO in the physics simulator."""
import argparse
from collections import Counter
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
from so101.policy.actor import InferencePolicy, load_actor, save_actor, save_checkpoint
from .runtime import add_run_options, metrics, start_run, write_json
from .task import TrainingTask


LOG_PROB = "action_log_prob"


def operators(actor, features, config, device):
    policy = ProbabilisticActor(TensorDictModule(actor, ["rgb", "joints"], ["loc", "scale"]),
                                in_keys=["loc", "scale"], out_keys=["action"], return_log_prob=True,
                                log_prob_key=LOG_PROB, distribution_class=TanhNormal,
                                distribution_kwargs={"event_dims": 1})
    critic_net = nn.Sequential(nn.Linear(features, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                               nn.Linear(128, 1)).to(device)
    critic = ValueOperator(critic_net, in_keys=["critic_state"])
    objective = ClipPPOLoss(policy, critic, clip_epsilon=config.clip, entropy_bonus=False,
                            normalize_advantage=False, functional=False)
    objective.set_keys(sample_log_prob=LOG_PROB)
    return policy.eval(), critic, objective


@torch.no_grad()
def collect(tasks, policy, config, device, next_seed):
    steps = []
    outcomes = Counter()
    n = len(tasks)
    for _ in range(config.rollout_steps):
        current = TensorDict({key: torch.from_numpy(np.stack([task.inputs[key] for task in tasks]))
                              for key in tasks[0].inputs}, batch_size=(n,))
        with set_exploration_type(ExplorationType.RANDOM):
            proposal = policy(current.select("rgb", "joints").to(device))
        current["action"] = proposal["action"].cpu()
        current[LOG_PROB] = proposal[LOG_PROB].cpu()
        following, rewards, terminated, truncated, applied = [], [], [], [], []
        for task, action in zip(tasks, current["action"].numpy(), strict=True):
            state, reward, terminal, timeout, info = task.step(action)
            following.append(state)
            rewards.append(reward)
            terminated.append(terminal)
            truncated.append(timeout)
            applied.append(info["applied_action"])
            if terminal or timeout:
                outcomes[info["reason"]] += 1
                task.reset(next_seed())
        terminal = torch.tensor(terminated).unsqueeze(-1)
        timeout = torch.tensor(truncated).unsqueeze(-1)
        current["applied_action"] = torch.tensor(applied, dtype=torch.float32)
        current["next"] = TensorDict({"critic_state": torch.from_numpy(np.stack(following)),
                                      "reward": torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1),
                                      "terminated": terminal, "truncated": timeout,
                                      "done": terminal | timeout}, batch_size=(n,))
        steps.append(current)
    return torch.stack(steps).contiguous(), dict(outcomes)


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


def update(rollout, objective, optimizer, config, device):
    total_loss = total_kl = 0.0
    batches = 0
    for _ in range(config.epochs):
        for indices in torch.randperm(len(rollout)).split(config.batch_size):
            batch = rollout[indices].to(device)
            losses = objective(batch)
            loss = losses["loss_objective"] + losses["loss_critic"]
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--bc-checkpoint", required=True)
    parser.add_argument("--manifest", help="Defaults to dataset.json beside the BC checkpoint")
    args = parser.parse_args(argv)
    settings, device, output = start_run(args)
    config = settings.ppo
    if min(config.updates, config.environments, config.rollout_steps, config.batch_size,
           config.epochs, config.evaluation_interval) < 1 or config.evaluation_episodes < 0:
        parser.error("PPO counts must be positive, except evaluation_episodes may be zero")
    actor, checkpoint = load_actor(args.bc_checkpoint, device)
    if checkpoint["task"] != args.task:
        parser.error("BC checkpoint task differs from --task")
    model, targets = checkpoint["model"], checkpoint["targets"]
    manifest = Path(args.manifest) if args.manifest else Path(args.bc_checkpoint).with_name("dataset.json")
    dataset = json.loads(manifest.read_text())
    write_json(output / "dataset.json", dataset)
    demo_seeds = {row["seed"] for row in dataset["episodes"]}
    seeds = seed_sequence(300_000, config.evaluation_episodes, demo_seeds)
    rng = np.random.default_rng(args.seed)

    def next_seed():
        while True:
            seed = int(rng.integers(10_000_000, 2**32))
            if seed not in demo_seeds:
                return seed

    tasks = []
    try:
        for _ in range(config.environments):
            task = TrainingTask(args.task, model, targets, config, args.env_override)
            tasks.append(task)
            task.reset(next_seed())
        features = tasks[0].inputs["critic_state"].size
        policy, critic, objective = operators(actor, features, config, device)
        gae = GAE(gamma=config.gamma, lmbda=config.gae_lambda, value_network=None, vectorized=False)
        optimizer = torch.optim.Adam([
            {"params": actor.parameters(), "lr": config.actor_learning_rate},
            {"params": critic.parameters(), "lr": config.critic_learning_rate},
        ])
        inference = InferencePolicy(actor, args.task, model, targets, device)
        best = -1.0
        for iteration in range(1, config.updates + 1):
            start = perf_counter()
            rollout, outcomes = collect(tasks, policy, config, device, next_seed)
            collection_s = perf_counter() - start
            batch = calculate_advantage(rollout, critic, gae, device)
            loss, kl = update(batch, objective, optimizer, config, device)
            entry = {"update": iteration, "transitions": len(batch), "outcomes": outcomes,
                     "reward": float(batch["next", "reward"].mean()), "loss": loss, "kl": kl,
                     "collection_steps_s": len(batch) / collection_s}
            save_actor(output / "latest.pt", actor, args.task, model, targets)
            if iteration % config.evaluation_interval == 0 or iteration == config.updates:
                save_checkpoint(output / "training.pt", {"update": iteration, "actor": actor.state_dict(),
                                "critic": critic.state_dict(), "optimizer": optimizer.state_dict(),
                                "torch_rng": torch.get_rng_state(), "seed_generator": rng.bit_generator.state})
                if seeds:
                    report = evaluate(inference, seeds, args.env_override)
                    write_json(output / f"validation-{iteration:03}.json", report)
                    entry["success_rate"] = report["success_rate"]
                    if report["success_rate"] > best:
                        best = report["success_rate"]
                        save_actor(output / "best.pt", actor, args.task, model, targets)
            metrics(output / "metrics.jsonl", entry)
    finally:
        for task in tasks:
            task.close()
