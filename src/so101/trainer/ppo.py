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
from .parallel import EnvironmentPool
from .runtime import add_run_options, metrics, start_run, write_json


LOG_PROB = "action_log_prob"


def operators(actor, features, config, device):
    policy = ProbabilisticActor(TensorDictModule(actor, ["rgb", "joints"], ["loc", "scale"]),
                                in_keys=["loc", "scale"], out_keys=["action"], return_log_prob=True,
                                log_prob_key=LOG_PROB, distribution_class=TanhNormal,
                                distribution_kwargs={"event_dims": 1})
    critic_net = nn.Sequential(nn.Linear(features, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                               nn.Linear(128, 1)).to(device)
    nn.init.zeros_(critic_net[-1].weight)
    nn.init.zeros_(critic_net[-1].bias)
    critic = ValueOperator(critic_net, in_keys=["critic_state"])
    objective = ClipPPOLoss(policy, critic, clip_epsilon=config.clip, entropy_bonus=False,
                            normalize_advantage=False, functional=False)
    objective.set_keys(sample_log_prob=LOG_PROB)
    return policy.eval(), critic, objective


@torch.no_grad()
def collect(pool, policy, config, device, next_seed):
    steps = []
    outcomes = Counter()
    observations = pool.observations
    for _ in range(config.rollout_steps):
        current = TensorDict({key: torch.from_numpy(np.stack([observation[key] for observation in observations]))
                              for key in observations[0]}, batch_size=(len(observations),))
        with set_exploration_type(ExplorationType.RANDOM):
            proposal = policy(current.select("rgb", "joints").to(device))
        current["action"] = proposal["action"].cpu()
        current[LOG_PROB] = proposal[LOG_PROB].cpu()
        replies = pool.step(current["action"].numpy())
        following, rewards, terminated, truncated, applied = [], [], [], [], []
        finished = []
        for index, reply in enumerate(replies):
            following.append(reply["critic"])
            rewards.append(reply["reward"])
            terminated.append(reply["terminated"])
            truncated.append(reply["truncated"])
            applied.append(reply["applied_action"])
            if reply["terminated"] or reply["truncated"]:
                outcomes[reply["reason"]] += 1
                finished.append(index)
            else:
                observations[index] = reply["inputs"]
        if finished:
            pool.reset_at(finished, [next_seed() for _ in finished])
        terminal = torch.tensor(terminated).unsqueeze(-1)
        timeout = torch.tensor(truncated).unsqueeze(-1)
        current["applied_action"] = torch.from_numpy(np.stack(applied))
        current["next"] = TensorDict({"critic_state": torch.from_numpy(np.stack(following)),
                                      "reward": torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1),
                                      "terminated": terminal, "truncated": timeout,
                                      "done": terminal | timeout}, batch_size=(len(observations),))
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


def restore_training(actor, critic, optimizer, rng, resume_state, device):
    actor.load_state_dict(resume_state["actor"])
    critic.load_state_dict(resume_state["critic"])
    optimizer.load_state_dict(resume_state["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    torch.set_rng_state(resume_state["torch_rng"])
    rng.bit_generator.state = resume_state["seed_generator"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--bc-checkpoint", required=True)
    parser.add_argument("--manifest", help="Defaults to dataset.json beside the BC checkpoint")
    parser.add_argument("--resume", action="store_true", help="Continue from training.pt in the output directory")
    args = parser.parse_args(argv)
    settings, device, output = start_run(args, resume=args.resume)
    config = settings.ppo
    if min(config.updates, config.environments, config.rollout_steps, config.batch_size,
           config.epochs, config.evaluation_interval) < 1 or config.evaluation_episodes < 0:
        parser.error("PPO counts must be positive, except evaluation_episodes may be zero")
    actor, checkpoint = load_actor(args.bc_checkpoint, device)
    if checkpoint["task"] != args.task:
        parser.error("BC checkpoint task differs from --task")
    if checkpoint["version"] == 2:
        parser.error("PPO requires a single-command checkpoint trained with bc.architecture=single")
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

    resume_state = None
    if args.resume:
        resume_path = output / "training.pt"
        if not resume_path.exists():
            parser.error(f"No training checkpoint in {output}")
        resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
    reward = {"shaping": float(config.shaping), "gamma": float(config.gamma),
              "fall_penalty": float(config.fall_penalty)}

    def open_pool():
        opened = EnvironmentPool(int(config.environments), args.task, dict(model), dict(targets), reward,
                                 args.env_override)
        opened.reset(next_seed() for _ in range(config.environments))
        return opened

    pool = open_pool()
    try:
        features = pool.observations[0]["critic_state"].size
        policy, critic, objective = operators(actor, features, config, device)
        gae = GAE(gamma=config.gamma, lmbda=config.gae_lambda, value_network=None, vectorized=False)
        optimizer = torch.optim.Adam([
            {"params": actor.parameters(), "lr": config.actor_learning_rate},
            {"params": critic.parameters(), "lr": config.critic_learning_rate},
        ])
        inference = InferencePolicy(actor, args.task, model, targets, device)
        if resume_state is not None:
            restore_training(actor, critic, optimizer, rng, resume_state, device)
        best = -1.0
        for path in output.glob("validation-*.json"):
            best = max(best, json.loads(path.read_text())["success_rate"])

        def validate(iteration):
            nonlocal pool, best
            # The training simulators keep their camera buffers. Opening validation
            # scenes beside them fails on a 16 GB GPU with "cannot create buffer".
            pool.close()
            try:
                report = evaluate(inference, seeds, args.env_override, workers=int(config.environments))
            finally:
                pool = open_pool()
            write_json(output / f"validation-{iteration:03}.json", report)
            if report["success_rate"] > best:
                best = report["success_rate"]
                save_actor(output / "best.pt", actor, args.task, model, targets)
            return report

        start_iteration = 1
        if resume_state is not None:
            completed = int(resume_state["update"])
            if seeds and not (output / f"validation-{completed:03}.json").exists():
                validate(completed)
            else:
                pool.close()
                pool = open_pool()
            start_iteration = completed + 1
        for iteration in range(start_iteration, config.updates + 1):
            start = perf_counter()
            rollout, outcomes = collect(pool, policy, config, device, next_seed)
            collection_s = perf_counter() - start
            batch = calculate_advantage(rollout, critic, gae, device)
            train_actor = iteration > config.critic_warmup_updates
            loss, kl = update(batch, objective, optimizer, config, device, train_actor)
            entry = {"update": iteration, "transitions": len(batch), "outcomes": outcomes,
                     "reward": float(batch["next", "reward"].mean()), "loss": loss, "kl": kl,
                     "collection_steps_s": len(batch) / collection_s}
            save_actor(output / "latest.pt", actor, args.task, model, targets)
            if iteration % config.evaluation_interval == 0 or iteration == config.updates:
                save_checkpoint(output / "training.pt", {"update": iteration, "actor": actor.state_dict(),
                                "critic": critic.state_dict(), "optimizer": optimizer.state_dict(),
                                "torch_rng": torch.get_rng_state(), "seed_generator": rng.bit_generator.state})
                if seeds:
                    entry["success_rate"] = validate(iteration)["success_rate"]
            metrics(output / "metrics.jsonl", entry)
    finally:
        pool.close()
