"""Goal-conditioned residual policy backed by the pretrained PPO-RNN."""

from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
from data import GOAL_IDS, NEUTRAL
from flax import serialization


class GoalAdapter(nn.Module):
    @nn.compact
    def __call__(self, hidden, baseline_logits, goal):
        goal = jnp.broadcast_to(jnp.asarray(goal, dtype=jnp.int32), hidden.shape[:-1])
        embedding = nn.Embed(len(GOAL_IDS), 32)(goal)
        features = nn.relu(nn.Dense(128)(jnp.concatenate((hidden, embedding), axis=-1)))
        residual = nn.Dense(
            baseline_logits.shape[-1], kernel_init=nn.initializers.zeros
        )(features)
        return jnp.where(
            goal[..., None] == NEUTRAL, baseline_logits, baseline_logits + residual
        )


class GoalPolicy:
    def __init__(self, expert, num_actions):
        self.expert = expert
        self.num_actions = num_actions
        self.adapter = GoalAdapter()

    def init_adapter(self, rng):
        return self.adapter.init(
            rng,
            self.expert.init_hidden(1),
            jnp.zeros((1, self.num_actions)),
            NEUTRAL,
        )

    def load_adapter(self, path: Path):
        return serialization.from_bytes(
            self.init_adapter(jax.random.PRNGKey(0)), path.read_bytes()
        )

    def base_step(self, hidden, obs, done):
        hidden, pi, value = self.expert.network.apply(
            self.expert.params,
            hidden,
            (obs[None], done[None]),
        )
        return hidden, pi.logits[0], value[0]

    def logits(self, params, obs, done, hidden, goal=NEUTRAL):
        hidden, baseline, value = self.base_step(hidden, obs, done)
        logits = self.adapter.apply(params, hidden, baseline, goal)
        return logits, hidden, value

    def act(self, params, obs, done, hidden, rng, goal=NEUTRAL):
        logits, hidden, _ = self.logits(params, obs, done, hidden, goal)
        return jax.random.categorical(rng, logits), hidden
