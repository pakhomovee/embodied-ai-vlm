"""One independent FiLM row per requested outcome."""
import flax.linen as nn
import jax
import jax.numpy as jnp

from policies.film import GoalPolicy as EmbeddedPolicy


class DirectFiLM(nn.Module):
    num_goals: int

    @nn.compact
    def __call__(self, hidden, goal, actor):
        goal = jnp.broadcast_to(jnp.asarray(goal, dtype=jnp.int32), hidden.shape[:-1])
        request = jax.nn.one_hot(goal - 1, self.num_goals - 1)
        x = hidden
        for layer in (1, 2):
            dense = actor[f"Dense_{layer}"]
            scale, shift = jnp.split(nn.Dense(
                1024, use_bias=False, kernel_init=nn.initializers.zeros,
                name=f"film_{layer}",
            )(request), 2, axis=-1)
            x = nn.relu((1 + scale) * (x @ dense["kernel"] + dense["bias"]) + shift)
        output = actor["Dense_3"]
        return x @ output["kernel"] + output["bias"]


class GoalPolicy(EmbeddedPolicy):
    def __init__(self, expert, num_goals):
        self.expert = expert
        self.actor = expert.params["params"]
        self.film = DirectFiLM(num_goals)
