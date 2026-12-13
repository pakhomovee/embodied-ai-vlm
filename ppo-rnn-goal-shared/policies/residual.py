"""Residual goal adapter over the frozen PPO-RNN."""
import flax.linen as nn
import jax.numpy as jnp


class ResidualAdapter(nn.Module):
    num_goals: int

    @nn.compact
    def __call__(self, hidden, baseline, goal):
        goal = jnp.broadcast_to(jnp.asarray(goal, dtype=jnp.int32), hidden.shape[:-1])
        embedding = nn.Embed(self.num_goals, 32)(goal)
        features = jnp.concatenate((hidden, baseline, embedding), axis=-1)
        features = nn.relu(nn.Dense(256)(nn.LayerNorm()(features)))
        residual = nn.Dense(baseline.shape[-1], kernel_init=nn.initializers.zeros,
                            bias_init=nn.initializers.zeros)(features)
        return baseline + jnp.where(goal[..., None] != 0, residual, 0)


class GoalPolicy:
    def __init__(self, expert, num_goals):
        self.expert = expert
        self.actor = expert.params["params"]
        self.adapter = ResidualAdapter(num_goals)

    def teacher_logits(self, hidden):
        for i in range(1, 4):
            dense = self.actor[f"Dense_{i}"]
            hidden = hidden @ dense["kernel"] + dense["bias"]
            if i < 3:
                hidden = nn.relu(hidden)
        return hidden

    def init(self, key):
        hidden = self.expert.init_hidden(1)
        return self.adapter.init(key, hidden, self.teacher_logits(hidden), 0)

    def logits_from_hidden(self, params, hidden, goal):
        return self.adapter.apply(params, hidden, self.teacher_logits(hidden), goal)

    def step(self, params, obs, done, hidden, goal):
        hidden, baseline, value = self.expert.network.apply(
            self.expert.params, hidden, (obs[None], done[None]))
        return hidden, self.logits_from_hidden(params, hidden, goal), baseline.logits[0], value[0]
