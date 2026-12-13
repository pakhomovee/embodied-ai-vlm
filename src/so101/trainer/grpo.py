"""Success-only group relative policy optimization for frozen chunk policies."""
import json
from pathlib import Path

import numpy as np
from tensordict import TensorDict
import torch

from . import residual


def curriculum_seeds(path, exclude, *, criterion="hold_1s"):
    """Only reuse reset seeds. All actions and rewards come from fresh on-policy episodes."""
    if criterion not in ("hold_1s", "height_crossing"):
        raise ValueError(f"Unknown GRPO curriculum criterion: {criterion}")

    def reached_milestone(row):
        return row["longest_hold_s"] >= 1 if criterion == "hold_1s" else row["height_crossing"]

    with Path(path).open() as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        eligible = {row["seed"] for row in rows if row["completed"] and reached_milestone(row)}
    return sorted(eligible.difference(exclude))


@torch.no_grad()
def collect(pool, actor, config, device, next_seed, execute, curriculum=()):
    """Keep the policy fixed through entire episodes, even across worker waves."""
    seeds = list(curriculum)
    while len(seeds) < config.groups_per_update:
        seed = next_seed()
        if seed not in seeds:
            seeds.append(seed)
    size = config.group_size
    episodes = [None] * (len(seeds) * size)
    steps, trajectory_ids = [], []
    controls = limited = 0
    for start in range(0, len(episodes), pool.count):
        live = list(range(min(pool.count, len(episodes) - start)))
        pool.reset_at(live, [seeds[(start + slot) // size] for slot in live])
        while live:
            observations = [pool.observations[slot] for slot in live]
            current = TensorDict({key: torch.from_numpy(np.stack([obs[key] for obs in observations]))
                                  for key in ("rgb", "joints")}, batch_size=(len(live),))
            cached, commands = residual.sample(actor, current, device, config.residual_std, execute)
            steps.append(cached)
            trajectory_ids.extend(start + slot for slot in live)
            replies = pool.step_at(live, commands)
            following = []
            for slot, reply in zip(live, replies, strict=True):
                controls += reply["controls"]
                limited += reply["limited_axes"]
                if not (reply["terminated"] or reply["truncated"]):
                    pool.observations[slot] = reply["inputs"]
                    following.append(slot)
                    continue
                index = start + slot
                group, member = divmod(index, size)
                row = reply["episode"]
                if row["seed"] != seeds[group] or not row["completed"]:
                    raise RuntimeError("GRPO requires complete episodes from the assigned reset seed")
                episodes[index] = {**row, "worker": slot, "group": group, "member": member,
                                   "curriculum": group < len(curriculum), "reward": int(row["success"])}
            live = following

    batch = torch.cat(steps).to(device)
    batch["trajectory"] = torch.tensor(trajectory_ids, device=device)
    return batch, episodes, controls, limited


def prepare(batch, episodes, size):
    """Standardize binary returns within a seed and weight each trajectory equally."""
    rewards = torch.tensor([row["reward"] for row in episodes], dtype=torch.float32).view(-1, size)
    centered = rewards - rewards.mean(1, keepdim=True)
    advantages = centered / rewards.std(1, unbiased=False, keepdim=True).clamp_min(1e-8)
    counts = rewards.sum(1).int()
    mixed = (counts > 0) & (counts < size)
    for row, advantage in zip(episodes, advantages.flatten().tolist(), strict=True):
        row["advantage"] = advantage
        row["group_successes"] = int(counts[row["group"]])
    stats = {"groups": len(counts), "mixed_groups": int(mixed.sum()),
             "all_failed_groups": int((counts == 0).sum()), "all_success_groups": int((counts == size).sum()),
             "reward": float(rewards.mean())}
    curriculum = torch.tensor([row.get("curriculum", False) for row in episodes[::size]], dtype=torch.bool)
    stats["curriculum_groups"] = int(curriculum.sum())
    stats["mixed_curriculum_groups"] = int((mixed & curriculum).sum())
    stats["curriculum_successes"] = int(counts[curriculum].sum())
    stats["random_successes"] = int(counts[~curriculum].sum())
    if not stats["mixed_groups"]:
        return None, stats

    ids = batch["trajectory"]
    advantage = advantages.flatten().to(ids.device)[ids]
    keep = advantage != 0
    train = batch[keep]
    ids = ids[keep]
    lengths = torch.bincount(ids, minlength=len(episodes))
    # policy_loss averages over decisions. Compensate for shorter successes and falls.
    scale = len(train) / (stats["mixed_groups"] * size)
    train["advantage"] = (advantage[keep] * scale / lengths[ids]).unsqueeze(-1)
    return train, stats


@torch.no_grad()
def correction_stats(mean, std):
    """Separate deterministic policy movement from the sampled exploration noise."""
    energy = mean.square().mean()
    centered = mean.var(dim=0, unbiased=False).mean()
    return {"correction_rms_slew": float(energy.sqrt()),
            "correction_centered_fraction": float(centered / energy.clamp_min(1e-20)),
            "kl_from_zero_mean": float(0.5 * mean.shape[-1] * energy / std**2)}


def update(batch, episodes, actor, optimizer, config):
    train, stats = prepare(batch, episodes, config.group_size)
    stats.update(actor_steps=0, loss=0.0, kl=0.0, clip_fraction=0.0, training_decisions=0,
                 residual_abs_slew=float(batch["action"].abs().mean()))
    if train is None:
        # Even a step with a zero gradient can move Adam's parameters through momentum.
        stats.update(correction_stats(batch["old_mean"], config.residual_std))
        return stats

    losses = []
    for _ in range(config.epochs):
        loss = residual.policy_loss(train, actor, config)
        residual.optimize(loss, actor.head, optimizer)
        losses.append(loss.detach())
        stats["kl"] = residual.policy_kl(batch, actor, config.residual_std)
        if stats["kl"] >= config.target_kl:
            break
    with torch.no_grad():
        stats.update(correction_stats(actor.head(batch["features"]), config.residual_std))
        mean = actor.head(train["features"])
        log_prob = residual.log_prob(train["action"], mean, config.residual_std)
        ratio = (log_prob - train["action_log_prob"]).exp()
        stats["clip_fraction"] = float(((ratio - 1).abs() > config.clip).float().mean())
    stats.update(actor_steps=len(losses), loss=float(torch.stack(losses).mean()), training_decisions=len(train))
    return stats
