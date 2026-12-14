"""Teacher branch points and batched, target-stopped conditioned trials."""
from pathlib import Path
import sys
from typing import NamedTuple

from craftax.craftax_classic.constants import Action, BlockType, DIRECTIONS
from craftax.craftax_classic.game_logic import in_bounds
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rollout-dataset"))
from generate import build_rollouts, load_expert, Config
from goals import GOALS, detect_goal_events, feasible_goals

SUCCESS, FAILURE, TIMEOUT = range(3)
HORIZON = 20
TRIAL_BATCH = 96


class Branch(NamedTuple):
    state: object
    observation: object
    hidden: object
    goal: int
    feasible: bool


class Trace(NamedTuple):
    hidden: object
    actions: object
    log_probs: object
    penalties: object
    lengths: object
    goals: object


def branch_source(config, env, expert, selector=None, metadata=False):
    base_episode, _ = build_rollouts(config, env, expert)
    eligibility = jax.jit(jax.vmap(lambda state: feasible_goals(state, config.radius)))

    def branches(episode, rng, paused=()):
        _, _, (states, observations, hiddens, events, dones) = base_episode(episode)
        events, dones = np.asarray(events), np.asarray(dones)
        periodic = (np.arange(config.base_steps) + 1) % config.trigger_interval == 0
        points = np.flatnonzero(~dones & (periodic | events.any(axis=1)))
        static = np.asarray(eligibility(states))
        end = np.flatnonzero(dones)
        episode_end = end[0] + 1 if end.size else len(events)
        for step in points:
            future = events[step + 1:min(episode_end, step + HORIZON + 1)].any(axis=0)
            feasible = static[step] | future
            state = jax.tree.map(lambda x: x[step], states)
            def original():
                for label in (True, False):
                    candidates = np.flatnonzero((feasible == label) & ~events[step])
                    if label:
                        candidates = [i for i in candidates if i + 1 not in paused]
                    if len(candidates):
                        yield int(rng.choice(candidates)) + 1, label

            selected = original() if selector is None else selector(
                rng, feasible, events[step], paused)
            for goal, label in selected:
                branch = Branch(state, observations[step], hiddens[step, 0], goal, label)
                if metadata:
                    yield branch, int(episode), int(step), int(static[step, goal - 1]) + 2 * int(future[goal - 1])
                else:
                    yield branch

    return branches


def action_penalty(state, next_state, action):
    """Recognize action effects even when they do not complete an outcome."""
    target = state.player_position + DIRECTIONS[state.player_direction]
    target_block = state.map[target[0], target[1]]
    new_block = next_state.map[target[0], target[1]]
    inventory_changed = jnp.any(jnp.stack(jax.tree.leaves(jax.tree.map(
        lambda old, new: old != new, state.inventory, next_state.inventory))))
    moved = jnp.any(state.player_position != next_state.player_position)
    turned = state.player_direction != next_state.player_direction
    movement = (action >= Action.LEFT.value) & (action <= Action.DOWN.value)
    crafting = action >= Action.MAKE_WOOD_PICKAXE.value
    placing = (action >= Action.PLACE_STONE.value) & (action <= Action.PLACE_PLANT.value)

    # Mob AI can move or despawn a target; health or position-matched damage
    # distinguishes an attack from unrelated changes elsewhere on the map.
    attacked = jnp.array(False)
    for old, new in ((state.zombies, next_state.zombies), (state.cows, next_state.cows),
                     (state.skeletons, next_state.skeletons)):
        targeted = old.mask & jnp.all(old.position == target, axis=-1)
        attacked |= jnp.any(targeted & (new.health < old.health))
    drank = in_bounds(state, target) & (target_block == BlockType.WATER.value)
    mined_or_ate = (new_block != target_block) & (target_block != BlockType.PLANT.value)
    interacted = attacked | drank | mined_or_ate | inventory_changed
    failed = ((movement & ~(moved | turned)) | (crafting & ~inventory_changed)
              | (placing & (new_block == target_block))
              | ((action == Action.DO.value) & ~interacted)
              | ((action == Action.SLEEP.value) & (state.player_energy >= 9)))
    # Craftax forces a wait while asleep. Incidental damage still counts.
    lava = next_state.map[next_state.player_position[0], next_state.player_position[1]] == BlockType.LAVA.value
    return (next_state.player_health < state.player_health) | lava | (failed & ~state.is_sleeping)


def make_trials(env, policy, horizon, diagnostics=None):
    env_params = env.default_params

    @jax.jit
    def trials(params, states, observations, hidden, goals, requests, conditioned, keys, valid):
        def step(carry, _):
            states, observations, hidden, keys, active, success, other, lengths = carry
            splits = jax.vmap(lambda key: jax.random.split(key, 3))(keys)
            hidden, logits, baseline, _ = policy.step(
                params, observations, jnp.zeros_like(active), hidden, requests)
            logits = jnp.where(conditioned, logits, baseline)
            actions = jax.vmap(jax.random.categorical)(splits[:, 1], logits)
            log_probs = jnp.take_along_axis(
                jax.nn.log_softmax(logits), actions[:, None], axis=-1)[:, 0]
            observations, next_states, _, done, _ = jax.vmap(
                env.step, in_axes=(0, 0, 0, None))(splits[:, 2], states, actions, env_params)
            events = jax.vmap(detect_goal_events)(states, next_states)
            match = events[jnp.arange(goals.size), goals - 1]
            penalties = active & jax.vmap(action_penalty)(states, next_states, actions)
            if diagnostics is not None:
                details = jax.vmap(diagnostics)(states, next_states, actions, log_probs,
                                               logits, baseline, events, match, done)
                details = tuple(jnp.where(active, value, 0) for value in details)
            else:
                details = ()
            return (next_states, observations, hidden, splits[:, 0],
                    active & ~done & ~match, success | (active & match),
                    other | (active & events.any(axis=1)), lengths + active), (
                        hidden, actions, log_probs, penalties, *details)

        initial = (states, observations, hidden, keys, valid,
                   jnp.zeros_like(valid), jnp.zeros_like(valid), jnp.zeros_like(goals))
        final, trace = jax.lax.scan(step, initial, None, length=horizon)
        _, success, other, lengths = final[-4:]
        status = jnp.where(success, SUCCESS, jnp.where(other, FAILURE, TIMEOUT))
        base = Trace(*(jnp.swapaxes(x, 0, 1) for x in trace[:4]), lengths, goals)
        return status, (base, tuple(jnp.swapaxes(x, 0, 1) for x in trace[4:])) if diagnostics else base

    def batches(params, branches, keys, conditioned=True, retain=True, requests=None):
        for start in range(0, len(branches), TRIAL_BATCH):
            group = branches[start:start + TRIAL_BATCH]
            size = len(group)
            padding = TRIAL_BATCH - size
            stacked = jax.tree.map(lambda *xs: jnp.stack(xs),
                                   *(group + [group[-1]] * padding))
            batch_keys = np.pad(keys[start:start + size], ((0, padding), (0, 0)))
            goals = stacked[-2]
            requested = goals if requests is None else np.pad(
                requests[start:start + size], (0, padding))
            status, trace = trials(params, *stacked[:-1], requested, conditioned, batch_keys,
                                   jnp.arange(TRIAL_BATCH) < size)
            status = np.asarray(status)[:size]
            yield status, jax.device_get(jax.tree.map(lambda x: x[:size], trace)) if retain else None

    return batches
