"""Compare a frozen neutral policy and a v7 policy following H-DEP subgoals."""
from pathlib import Path
import json
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_classic import game_logic as game

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'ppo-rnn-goal-shared'), str(HERE)]
from collection import Config, GOALS, load_expert
from agents import v7

# Evaluate paired environment seeds. Each episode ends at death or the cap.
EPISODES = 256
MAX_STEPS = 1000
TARGET = 'diamond'
SUBGOAL_TIMEOUT = 60
SEED = 0
OUTPUT = HERE / 'results'

# Load the actual upstream planner without importing its unrelated Steve-1/torch controller.
deps = ROOT / 'crafterdojo/upstream/src/crafterdojo/agent/deps'
for name, path in [('crafterdojo', deps.parents[1]), ('crafterdojo.agent', deps.parent),
                   ('crafterdojo.agent.deps', deps)]:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
from crafterdojo.agent.deps.knowledge_graph import StagedKnowledgeGraphPlanner

GOAL_IDS = {goal.id: i + 1 for i, goal in enumerate(GOALS)}


def goal_id(plan):
    action = plan['function']
    item = plan.get('block_item') if action == 'place' else plan.get('output_item')
    prefix = {'mine': 'collect', 'craft': 'make', 'place': 'place'}[action]
    return GOAL_IDS[f'{prefix}_{item}']


class Planner:
    def __init__(self):
        self.planner = StagedKnowledgeGraphPlanner()
        self.current = None
        self.start = 0
        self.age = 0

    def select(self, info):
        p = self.planner
        if p.target_item is None:
            p.generate_plan(info, TARGET)
        if self.current is not None:
            action = self.current['function']
            item = self.current.get('block_item') if action == 'place' else self.current.get('output_item')
            done = (info.get('nearby_' + item, False) if action == 'place'
                    else info['inventory'].get(item, 0) >= self.current.get('target_count', self.start + 1))
            if done or self.age >= SUBGOAL_TIMEOUT:
                (p.report_success if done else p.report_failure)(info)
                self.current = None
        plan, _ = p.get_current_goal
        if plan is None:
            return 0
        if self.current is None:
            self.current = plan
            self.start = info['inventory'].get(plan.get('output_item'), 0)
            self.age = 0
        self.age += 1
        return goal_id(plan)


def main():
    OUTPUT.mkdir(exist_ok=True)
    env, expert = load_expert(Config())
    policy = v7.POLICY(expert, len(GOALS) + 1)
    adapter = serialization.from_bytes(policy.init(jax.random.PRNGKey(0)), v7.CHECKPOINTS[0].read_bytes())
    params = env.default_params
    reset = jax.jit(jax.vmap(lambda key: env.reset(key, params)))

    def step(obs, state, hidden, action_keys, env_keys, goals):
        hidden, logits, baseline, _ = policy.step(adapter, obs, jnp.zeros(EPISODES, dtype=bool), hidden, goals)
        logits = jnp.where((goals == 0)[:, None], baseline, logits)
        actions = jax.vmap(jax.random.categorical)(action_keys, logits)
        obs, state, _, done, _ = jax.vmap(lambda k, s, a: env.step(k, s, a, params))(env_keys, state, actions)
        return obs, state, hidden, done, actions
    step = jax.jit(step)

    def death_cause(key, state, action):
        # Replay the terminal transition with the same RNG and inspect health
        # between the game's mob, necessity, and lava updates.
        action = jnp.where(state.is_sleeping, Action.NOOP.value, action)
        state = game.do_crafting(state, action)
        key, subkey = jax.random.split(key)
        state = game.do_action(subkey, state, action, env.static_env_params)
        state = game.place_block(state, action, env.static_env_params)
        state = game.move_player(state, action)
        key, subkey = jax.random.split(key)
        state = game.update_mobs(subkey, state, params, env.static_env_params)
        after_mobs = state.player_health
        key, subkey = jax.random.split(key)
        state = game.spawn_mobs(state, subkey, params, env.static_env_params)
        state = game.update_plants(state, env.static_env_params)
        state = game.update_player_intrinsics(state, action)
        pos = state.player_position
        lava = state.map[pos[0], pos[1]] == BlockType.LAVA.value
        # Match the order of lethal effects: mob damage, necessities, lava.
        return jnp.where(state.player_health <= 0, jnp.where(after_mobs <= 0, 1, 2), jnp.where(lava, 3, 0))
    death_cause = jax.jit(jax.vmap(death_cause))

    def extract(state):
        def one(s):
            x, y = s.player_position
            grid = jax.lax.dynamic_slice(s.map, (x - 1, y - 1), (3, 3))
            return s.inventory, jnp.any(grid == BlockType.CRAFTING_TABLE.value), jnp.any(grid == BlockType.FURNACE.value), s.achievements
        return jax.vmap(one)(state)
    extract = jax.jit(extract)
    results = {}
    for mode in ('neutral', 'conditioned'):
        keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(SEED, SEED + EPISODES))
        keys, reset_keys = jax.vmap(lambda k: jax.random.split(k))(keys).transpose((1, 0, 2))
        obs, state = reset(reset_keys)
        hidden = expert.init_hidden(EPISODES)
        alive = np.ones(EPISODES, bool)
        lengths = np.zeros(EPISODES, int)
        first = np.zeros((EPISODES, len(Achievement)), int)
        planners = [Planner() for _ in range(EPISODES)]
        causes = np.zeros(EPISODES, np.int32)
        death_states, death_keys, death_actions, death_indices = [], [], [], []
        for t in range(1, MAX_STEPS + 1):
            inv, table, furnace, _ = jax.device_get(extract(state))
            goals = np.zeros(EPISODES, np.int32)
            if mode == 'conditioned':
                for i in np.flatnonzero(alive):
                    info = {'inventory': {k: int(getattr(inv, k)[i]) for k in inv.__dataclass_fields__},
                            'nearby_table': bool(table[i]), 'nearby_furnace': bool(furnace[i])}
                    goals[i] = planners[i].select(info)
            split = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            keys = split[:, 0]
            previous_state = state
            obs, state, hidden, done, actions = step(obs, state, hidden, split[:, 1], split[:, 2], jnp.asarray(goals))
            died = np.flatnonzero(alive & np.asarray(done))
            if len(died):
                death_states.append(jax.tree.map(lambda x: x[died], previous_state))
                death_keys.append(split[died, 2])
                death_actions.append(actions[died])
                death_indices.extend(died.tolist())
            ach = np.asarray(state.achievements)
            first[(first == 0) & ach & alive[:, None]] = t
            lengths[alive] = t
            alive &= ~np.asarray(done)
            if t % 100 == 0:
                print(f'{mode}: step {t}, {alive.sum()} alive', flush=True)
            if not alive.any():
                break
        if death_indices:
            batch_states = jax.tree.map(lambda *xs: jnp.concatenate(xs), *death_states)
            causes[death_indices] = np.asarray(death_cause(jnp.concatenate(death_keys), batch_states, jnp.concatenate(death_actions)))
            if np.any(causes[death_indices] == 0):
                raise RuntimeError('Could not classify a terminal transition')
        labels = ('step_cap', 'mob_damage', 'depleted_necessities', 'lava')
        episodes = [{'seed': SEED + i, 'length': int(lengths[i]), 'terminated': bool(not alive[i]),
                     'end_cause': labels[causes[i]] if not alive[i] or lengths[i] == MAX_STEPS else 'unknown',
                     'first_achievement_step': {a.name.lower(): int(first[i, a.value]) for a in Achievement if first[i, a.value]}}
                    for i in range(EPISODES)]
        results[mode] = {'episodes': episodes, 'mean_length': float(np.mean(lengths)),
                         'terminated': int((~alive).sum()),
                         'end_causes': {label: int(np.count_nonzero(causes == i)) for i, label in enumerate(labels)},
                         'achievements': {a.name.lower(): {'percentage': 100.0 * float(np.count_nonzero(first[:, a.value])) / EPISODES,
                            'mean_first_step': float(first[:, a.value][first[:, a.value] > 0].mean()) if np.any(first[:, a.value]) else None}
                            for a in Achievement}}
        (OUTPUT / f'{mode}.json').write_text(json.dumps(results[mode], indent=2))
    report = {'config': {'episodes_per_agent': EPISODES, 'seed_start': SEED, 'max_steps': MAX_STEPS,
                         'planner': 'CrafterDojo StagedKnowledgeGraphPlanner', 'target': TARGET,
                         'subgoal_timeout': SUBGOAL_TIMEOUT, 'checkpoint': str(v7.CHECKPOINTS[0].relative_to(HERE))},
              'agents': results}
    (OUTPUT / 'comparison.json').write_text(json.dumps(report, indent=2))
    print(f'Results: {OUTPUT / "comparison.json"}', flush=True)

if __name__ == '__main__':
    main()
