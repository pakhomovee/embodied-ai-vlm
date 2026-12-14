"""Branch-centered PPO, neutral teacher KL, and revised action penalties."""
import jax
import jax.numpy as jnp
import optax

from losses import clipped_loss, masked_mean


def components(policy, params, trace, advantage, valid=None, weights=None):
    if valid is None:
        valid = jnp.ones_like(advantage, dtype=bool)
    if weights is None:
        weights = jnp.ones(3)
    logp = jax.nn.log_softmax(policy.logits_from_hidden(
        params, trace.hidden, trace.goals[:, None]))
    teacher = jax.nn.log_softmax(policy.logits_from_hidden(params, trace.hidden, 0))
    sampled = jnp.take_along_axis(logp, trace.actions[..., None], axis=-1)[..., 0]
    active = (jnp.arange(trace.actions.shape[1]) < trace.lengths[:, None]) & valid[:, None]
    ratio = jnp.exp(jnp.where(active, sampled - trace.log_probs, 0))
    flagged = active & trace.penalties

    def mean(values):
        return (jnp.where(active, values, 0).sum(axis=1) / jnp.maximum(trace.lengths, 1)).sum() / jnp.maximum(valid.sum(), 1)

    ppo = mean(clipped_loss(ratio, advantage[:, None]))
    kl = mean(jnp.sum(jnp.exp(logp) * (logp - teacher), axis=-1))
    penalty = masked_mean(jnp.where(flagged, clipped_loss(ratio, -1), 0), active)
    weighted = jnp.stack((ppo, 0.02 * kl, 0.1 * penalty)) * weights
    return weighted, dict(ppo=ppo, kl=kl, penalty=penalty,
                          weighted_ppo=weighted[0], weighted_kl=weighted[1],
                          weighted_penalty=weighted[2],
                          penalty_rate=masked_mean(flagged, active),
                          ratio_above_1_2=masked_mean(ratio > 1.2, active),
                          ratio_below_0_8=masked_mean(ratio < 0.8, active))


def make_loss(policy):
    def loss(params, *batch):
        ppo_batch, regularizer_batch = batch
        ppo_weighted, ppo_metrics = components(policy, params, *ppo_batch)
        reg_weighted, reg_metrics = components(policy, params, *regularizer_batch)
        weighted = ppo_weighted + reg_weighted
        metrics = dict(reg_metrics, ppo=ppo_metrics["ppo"], weighted_ppo=ppo_weighted[0])
        total = weighted.sum()
        return total, dict(metrics, loss=total)
    return loss


def make_update(policy, config):
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    loss = make_loss(policy)

    @jax.jit
    def update(params, state, batch):
        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, *batch)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, metrics

    @jax.jit
    def gradients(params, batch):
        tree = jax.jacrev(lambda p: components(policy, p, *batch[0])[0] +
                          components(policy, p, *batch[1])[0])(params)
        flat = jnp.concatenate([leaf.reshape(3, -1) for leaf in jax.tree.leaves(tree)], axis=1)
        norms = jnp.linalg.norm(flat, axis=1)
        denominator = norms * norms[0]
        cosine = jnp.where(denominator > 0, (flat @ flat[0]) / denominator, jnp.nan)
        return norms, cosine

    return optimizer, update, gradients
