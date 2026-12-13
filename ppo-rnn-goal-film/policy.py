"""Frozen recurrent expert with a FiLM-conditioned logit residual."""
from pathlib import Path
import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import serialization
from data import GOAL_IDS, NEUTRAL


class GoalAdapter(nn.Module):
    architecture: str = 'film'
    dropout: float = 0.1

    @nn.compact
    def __call__(self, hidden, actor_hidden, baseline, goal, training=False):
        hidden, actor_hidden, baseline = jax.tree.map(jax.lax.stop_gradient, (hidden, actor_hidden, baseline))
        goal = jnp.broadcast_to(jnp.asarray(goal, dtype=jnp.int32), hidden.shape[:-1])
        embedding = nn.Embed(len(GOAL_IDS), 32)(goal)
        state = jnp.concatenate((hidden, actor_hidden, baseline), axis=-1)
        features = nn.Dense(128)(state)
        scale, shift = jnp.split(nn.Dense(256, name="film")(embedding), 2, axis=-1)
        features = nn.relu((1 + scale) * features + shift)
        features = nn.Dropout(self.dropout)(features, deterministic=not training)
        residual = nn.Dense(baseline.shape[-1], kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(features)
        return jnp.where(goal[..., None] == NEUTRAL, baseline, baseline + residual)


class GoalPolicy:
    def __init__(self, expert, num_actions, architecture='film', dropout=0.1):
        if architecture != 'film':
            raise ValueError(architecture)
        self.expert, self.num_actions = expert, num_actions
        self.adapter = GoalAdapter(architecture, dropout)

    def init_adapter(self, rng):
        h = self.expert.init_hidden(1)
        return self.adapter.init(rng, h, h, jnp.zeros((1, self.num_actions)), NEUTRAL)

    def load_adapter(self, path: Path):
        return serialization.from_bytes(self.init_adapter(jax.random.PRNGKey(0)), path.read_bytes())

    def base_step(self, hidden, obs, done):
        hidden, pi, value = self.expert.network.apply(self.expert.params, hidden, (obs[None], done[None]))
        return hidden, pi.logits[0], value[0]

    def actor_hidden(self, hidden):
        p = self.expert.params['params']['Dense_1']
        return nn.relu(hidden @ p['kernel'] + p['bias'])

    def logits(self, params, obs, done, hidden, goal=NEUTRAL):
        hidden, baseline, value = self.base_step(hidden, obs, done)
        logits = self.adapter.apply(params, hidden, self.actor_hidden(hidden), baseline, goal)
        return logits, hidden, value

    def act(self, params, obs, done, hidden, rng, goal=NEUTRAL):
        logits, hidden, _ = self.logits(params, obs, done, hidden, goal)
        return jax.random.categorical(rng, logits), hidden
