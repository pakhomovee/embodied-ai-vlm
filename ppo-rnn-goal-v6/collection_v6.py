"""Feasible goal selection and deterministic Craftax Classic diagnostics."""
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType, DIRECTIONS
from craftax.craftax_classic.game_logic import in_bounds, is_in_wall, is_near_block

LAVA, BLOCKED, CRAFT, PLACE = (1 << bit for bit in range(4))
REASONS = dict(lava=LAVA, blocked=BLOCKED, crafting=CRAFT, placement=PLACE)


def select_feasible(rng, feasible, completed, _paused, *, total, round_counts):
    candidates = np.flatnonzero(feasible & ~completed) + 1
    if not len(candidates):
        return []
    weights = 1 / np.sqrt(1 + total[candidates])
    selected = rng.choice(candidates, (len(candidates) + 1) // 2, replace=False,
                          p=weights / weights.sum())
    total[candidates] += 1
    round_counts[candidates] += 1
    return [(int(goal), True) for goal in selected]


def action_reasons(state, next_state, action):
    inv = state.inventory
    awake = ~state.is_sleeping
    moved = jnp.any(state.player_position != next_state.player_position)
    turned = state.player_direction != next_state.player_direction
    destination = state.player_position + DIRECTIONS[action]
    lava = moved & (state.map[tuple(next_state.player_position)] == BlockType.LAVA.value)
    movement = (action >= Action.LEFT.value) & (action <= Action.DOWN.value)
    blocked = movement & ~moved & ~turned & (
        ~in_bounds(state, destination) | is_in_wall(state, destination))

    crafting = (action >= Action.MAKE_WOOD_PICKAXE.value) & (action <= Action.MAKE_IRON_SWORD.value)
    stone = (action == Action.MAKE_STONE_PICKAXE.value) | (action == Action.MAKE_STONE_SWORD.value)
    iron = (action == Action.MAKE_IRON_PICKAXE.value) | (action == Action.MAKE_IRON_SWORD.value)
    table = is_near_block(state, BlockType.CRAFTING_TABLE.value)
    furnace = is_near_block(state, BlockType.FURNACE.value)
    invalid_craft = crafting & (
        ~table | (inv.wood < 1) | ((stone | iron) & (inv.stone < 1))
        | (iron & (~furnace | (inv.iron < 1) | (inv.coal < 1))))

    target = state.player_position + DIRECTIONS[state.player_direction]
    block = state.map[tuple(target)]
    wall = is_in_wall(state, target)
    invalid_place = (
        ((action == Action.PLACE_TABLE.value) & (wall | (inv.wood < 2)))
        | ((action == Action.PLACE_FURNACE.value) & (wall | (inv.stone < 1)))
        | ((action == Action.PLACE_STONE.value) & (
            (wall & (block != BlockType.WATER.value)) | (inv.stone < 1)))
        | ((action == Action.PLACE_PLANT.value) & (
            (block != BlockType.GRASS.value) | (inv.sapling < 1))))
    return (LAVA * lava + awake * (BLOCKED * blocked + CRAFT * invalid_craft
                                    + PLACE * invalid_place)).astype(jnp.uint8)


def diagnostics(state, next_state, action, log_prob, logits, baseline, events, match, done):
    logp = jax.nn.log_softmax(logits)
    teacher_kl = jnp.sum(jnp.exp(logp) * (logp - jax.nn.log_softmax(baseline)))
    target = state.player_position + DIRECTIONS[state.player_direction]
    grass = (in_bounds(state, target) & ~state.is_sleeping
             & (state.map[tuple(target)] == BlockType.GRASS.value)
             & ~state.mob_map[tuple(target)])
    attempt = grass & (action == Action.DO.value)
    return (action_reasons(state, next_state, action),
            jnp.maximum(state.player_health - next_state.player_health, 0),
            done & (next_state.player_health <= 0), events.any(), match,
            teacher_kl, grass, jnp.where(grass, jnp.exp(logp[Action.DO.value]), 0),
            attempt, attempt & (next_state.inventory.sapling > state.inventory.sapling))


def collect_group_trials(collect, params, groups, trial_keys, stop_after):
    """Run one attempt per unfinished group in each wave."""
    from collection import SUCCESS

    count, limit = trial_keys.shape[:2]
    successes = np.zeros(count, dtype=int)
    indices, statuses, records = [], [], []
    for attempt in range(limit):
        active = np.flatnonzero(successes < stop_after)
        if not len(active):
            break
        offset = 0
        for status, record in collect(params, [groups[i] for i in active],
                                      trial_keys[active, attempt]):
            group_ids = active[offset:offset + len(status)]
            successes[group_ids] += status == SUCCESS
            offset += len(status)
            indices.append(group_ids)
            statuses.append(status)
            records.append(record)
    return np.concatenate(indices), np.concatenate(statuses), jax.tree.map(
        lambda *arrays: np.concatenate(arrays), *records)
