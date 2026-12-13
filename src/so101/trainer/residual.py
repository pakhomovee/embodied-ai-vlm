"""Shared PPO and GRPO operations for one six-axis Gaussian correction per frozen action chunk."""
import torch
from torch import nn
from torch.nn import functional as F


def log_prob(action, mean, std):
    return torch.distributions.Normal(mean, std, validate_args=False).log_prob(action).sum(-1)


@torch.no_grad()
def sample(actor, current, device, std, execute):
    base, features = actor.plan(**current.select("rgb", "joints").to(device))
    mean = actor.head(features)
    action = mean + torch.randn_like(mean) * std
    commands = actor.correct(base[:, :execute], action)
    # The policy sample is the unconstrained correction, before the command adapter.
    cached = current.exclude("rgb", "joints")
    cached["features"] = features
    cached["old_mean"] = mean
    cached["action"] = action
    cached["action_log_prob"] = log_prob(action, mean, std)
    return cached, commands.cpu().numpy()


def optimize(loss, network, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def policy_loss(data, actor, config):
    mean = actor.head(data["features"])
    ratio = (log_prob(data["action"], mean, config.residual_std) - data["action_log_prob"]).exp()
    advantage = data["advantage"].squeeze(-1)
    clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


@torch.no_grad()
def policy_kl(batch, actor, std):
    # Exact full-rollout KL for diagonal Gaussians with identical fixed scales.
    shift = (actor.head(batch["features"]) - batch["old_mean"]) / std
    return float(0.5 * shift.square().sum(-1).mean())


def update(batch, actor, critic, optimizer, config, train_actor):
    """Disjoint Adam groups. Only the group with gradients advances on each step."""
    def minibatches(epochs):
        for _ in range(epochs):
            for indices in torch.randperm(len(batch), device=batch.device).split(config.batch_size):
                yield batch[indices]

    critic_losses = []
    for data in minibatches(config.critic_epochs):
        values = critic(data.select("critic_state"))["state_value"]
        loss = F.smooth_l1_loss(values, data["value_target"])
        optimize(loss, critic, optimizer)
        critic_losses.append(loss.detach())

    actor_losses = []
    std = config.residual_std
    kl = 0.0
    if train_actor:
        for data in minibatches(config.epochs):
            loss = policy_loss(data, actor, config)
            optimize(loss, actor.head, optimizer)
            actor_losses.append(loss.detach())
            kl = policy_kl(batch, actor, std)
            if kl >= config.target_kl:
                break

    with torch.no_grad():
        mean = actor.head(batch["features"])
        ratio = (log_prob(batch["action"], mean, std) - batch["action_log_prob"]).exp()
        target = batch["value_target"]
        error = target - batch["state_value"]
        explained = 1 - error.var(unbiased=False) / target.var(unbiased=False).clamp_min(1e-8)
    critic_loss = float(torch.stack(critic_losses).mean())
    actor_loss = float(torch.stack(actor_losses).mean()) if actor_losses else 0.0
    return dict(loss=actor_loss + critic_loss, actor_loss=actor_loss, critic_loss=critic_loss,
                actor_steps=len(actor_losses), critic_steps=len(critic_losses), kl=kl,
                clip_fraction=float(((ratio - 1).abs() > config.clip).float().mean()),
                residual_abs_slew=float(batch["action"].abs().mean()),
                explained_variance=float(explained))
