"""Frozen PPO-RNN with goal-conditioned FiLM on both actor hidden layers."""
import flax.linen as nn
import jax
import jax.numpy as jnp


class ActorFiLM(nn.Module):
    num_goals: int

    @nn.compact
    def __call__(self, hidden, goal, actor):
        goal = jnp.broadcast_to(jnp.asarray(goal, dtype=jnp.int32), hidden.shape[:-1])
        embedding = nn.Embed(self.num_goals, 32)(goal)
        x = hidden
        for i in range(2):
            dense = actor[f"Dense_{i + 1}"]
            scale, shift = jnp.split(nn.Dense(
                1024, kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros, name=f"film_{i + 1}"
            )(embedding), 2, axis=-1)
            active = (goal != 0)[..., None]
            x = nn.relu((1 + jnp.where(active, scale, 0)) *
                        (x @ dense["kernel"] + dense["bias"]) +
                        jnp.where(active, shift, 0))
        output = actor["Dense_3"]
        return x @ output["kernel"] + output["bias"]


class GoalPolicy:
    def __init__(self, expert, num_goals):
        self.expert = expert
        self.actor = expert.params["params"]
        self.film = ActorFiLM(num_goals)

    def init(self, key):
        return self.film.init(key, self.expert.init_hidden(1), jnp.array([0]), self.actor)

    def logits_from_hidden(self, params, hidden, goal):
        return self.film.apply(params, hidden, goal, self.actor)

    def step(self, params, obs, done, hidden, goal):
        hidden, baseline, value = self.expert.network.apply(
            self.expert.params, hidden, (obs[None], done[None]))
        return hidden, self.logits_from_hidden(params, hidden, goal), baseline.logits[0], value[0]
