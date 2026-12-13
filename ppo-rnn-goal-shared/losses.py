"""Branch-centered PPO, teacher imitation and immediate-action penalties."""
import jax
import jax.numpy as jnp
import numpy as np
import optax


def group_rewards(status, lengths, initially_feasible, success, horizon):
    reached = status == success
    feasible = initially_feasible | reached.any(axis=1)
    rewards = np.where(reached, 1 + 0.10 * (horizon - lengths) / (horizon - 1), 0)
    return feasible, (rewards - rewards.mean(axis=1, keepdims=True)).astype(np.float32)


def clipped_loss(ratio, advantage):
    return -jnp.minimum(ratio * advantage, jnp.clip(ratio, 0.8, 1.2) * advantage)


def masked_mean(values, mask):
    return jnp.where(mask, values, 0).sum() / jnp.maximum(mask.sum(), 1)


def make_loss(policy):
    def loss(params, trace, feasible, advantage):
        logp = jax.nn.log_softmax(policy.logits_from_hidden(
            params, trace.hidden, trace.goals[:, None]))
        teacher = jax.nn.log_softmax(policy.logits_from_hidden(params, trace.hidden, 0))
        forward_kl = jnp.sum(jnp.exp(logp) * (logp - teacher), axis=-1)
        reverse_kl = jnp.sum(jnp.exp(teacher) * (teacher - logp), axis=-1)
        sampled = jnp.take_along_axis(logp, trace.actions[..., None], axis=-1)[..., 0]
        mask = jnp.arange(trace.actions.shape[1]) < trace.lengths[:, None]
        ratio = jnp.exp(jnp.where(mask, sampled - trace.log_probs, 0))

        def trajectory_mean(values):
            return jnp.where(mask, values, 0).sum(axis=1) / trace.lengths

        ppo = masked_mean(trajectory_mean(clipped_loss(ratio, advantage[:, None])), feasible)
        kl = masked_mean(trajectory_mean(forward_kl), feasible)
        imitation = masked_mean(trajectory_mean(reverse_kl), ~feasible)
        flagged = mask & trace.penalties
        penalty = masked_mean(clipped_loss(ratio, -1), flagged)
        feasible_weight = jnp.where(jnp.any(~feasible), 0.8, 1)
        imitation_weight = jnp.where(jnp.any(feasible), 0.2, 1)
        total = feasible_weight * (ppo + 0.02 * kl) + imitation_weight * imitation + 0.1 * penalty
        return total, dict(loss=total, ppo=ppo, kl=kl, imitation=imitation, penalty=penalty,
                           penalty_rate=masked_mean(flagged, mask),
                           ratio_above_1_2=masked_mean(ratio > 1.2, mask))

    return loss


def make_update(policy, config):
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    loss = make_loss(policy)

    @jax.jit
    def update(params, state, batch):
        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, *batch)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, metrics

    return optimizer, update
