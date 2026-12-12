"""Inventory-ablation diagnostic for the large hybrid student.

Perturbs only the student's input at every step and measures teacher-forced KL,
gameplay, first-layer weight norms, and finite-difference sensitivity of the
scalar branch. Writes artifacts/inventory_ablation.json and prints markdown tables.
"""

import json
import time
from pathlib import Path

import jax
import numpy as np
import torch
import torch.nn.functional as F

# model must be imported before benchmark: it puts the state-adapter directory on sys.path.
import model
import pipeline
import train
import benchmark
import craftax.craftax_classic.constants as craftax_constants
import craftax.craftax_env as craftax_env

CHECKPOINT = Path('artifacts/best.pt')
VALIDATION = Path('artifacts/validation')
OUTPUT = Path('artifacts/inventory_ablation.json')
SEED = 0
DRAWS = 3
GROUP_SIZE = 12
ARROW_DELTA = 0.1
GAMEPLAY_SEEDS = range(10000, 10012)
STEP_CAP = 2048
MAP_SIZE = model.MAP_SIZE
SCALARS = pipeline.STATE_SIZE - MAP_SIZE
N_ACTIONS = pipeline.ACTION_COUNT
ITEMS = ['wood', 'stone', 'coal', 'iron', 'diamond', 'sapling', 'wood_pickaxe', 'stone_pickaxe',
         'iron_pickaxe', 'wood_sword', 'stone_sword', 'iron_sword']
INVENTORY = np.arange(0, 12)
INTRINSICS = np.arange(12, 16)
NON_INVENTORY = np.arange(12, SCALARS)
RENDERER_SCALARS = 22
NAMES = ([f'inventory_{item}' for item in ITEMS] + ['health', 'food', 'drink', 'energy']
         + [f'facing_{i}' for i in range(4)] + ['light_level', 'is_sleeping']
         + [f'arrow{slot}_{field}' for slot in range(3)
            for field in ('offset_y', 'offset_x', 'direction_y', 'direction_x')])
PICKAXES = ['make_wood_pickaxe', 'make_stone_pickaxe', 'make_iron_pickaxe']
assert len(NAMES) == SCALARS


def print_layout():
    print('Scalar layout (absolute feature index = 1323 + k):')
    for k, name in enumerate(NAMES):
        print(f'  k={k:2d} idx={MAP_SIZE + k:4d} {name}')


def expected_renderer_scalars(state):
    inventory = np.array([getattr(state.inventory, item) for item in ITEMS], dtype=np.float32) / 10
    intrinsics = np.array([state.player_health, state.player_food, state.player_drink,
                           state.player_energy], dtype=np.float32) / 10
    facing = np.eye(4, dtype=np.float32)[int(state.player_direction) - 1]
    return np.concatenate([inventory, intrinsics, facing,
                           [state.light_level, float(state.is_sleeping)]]).astype(np.float32)


def check_layout(env):
    """Confirm the first 22 scalars against the live Craftax state, using the student's encode_state."""
    params = env.default_params
    key, reset_key = jax.random.split(jax.random.PRNGKey(SEED))
    symbolic, state = env.reset(reset_key, params)
    rng = np.random.default_rng(SEED)
    for step in range(300):
        features = np.asarray(model.encode_state(symbolic, state))
        if features.shape != (pipeline.STATE_SIZE,):
            raise RuntimeError(f'Unexpected student input shape {features.shape}')
        expected = expected_renderer_scalars(state)
        if not np.allclose(features[MAP_SIZE:MAP_SIZE + RENDERER_SCALARS], expected, atol=2e-3):
            raise RuntimeError(f'Scalar layout mismatch at step {step}')
        key, step_key = jax.random.split(key)
        symbolic, state, _, done, _ = env.step(step_key, state, int(rng.integers(N_ACTIONS)), params)
        if bool(done):
            break
    print(f'Layout confirmed against Craftax state over {step + 1} steps '
          f'(k 0-21 from renderer; k 22-33 are arrow features)', flush=True)


def draw_groups():
    rng = np.random.default_rng(SEED)
    return [np.sort(rng.choice(NON_INVENTORY, size=GROUP_SIZE, replace=False)) for _ in range(DRAWS)]


def load_validation():
    paths = sorted(VALIDATION.glob('episode_*.bin'))
    features, teacher = [], []
    for path in paths:
        rows = train.read_rows(path).astype(np.float32)
        features.append(rows[:, :pipeline.STATE_SIZE].copy())
        teacher.append(F.log_softmax(torch.from_numpy(rows[:, pipeline.ROW_SIZE:]), dim=-1))
    if len(paths) != 4:
        raise RuntimeError(f'Expected 4 held-out teacher seeds, found {len(paths)}')
    return paths, features, teacher


@torch.no_grad()
def student_log_probs(policy, features):
    """Teacher-forced student log-probs for one episode, memory carried across chunks as in train.run_episodes."""
    outputs = []
    memory = policy.initial_state(1)
    for start in range(0, len(features), train.CHUNK):
        chunk = torch.from_numpy(features[start:start + train.CHUNK])[None]
        first = torch.zeros(chunk.shape[:2], dtype=torch.bool)
        first[:, 0] = start == 0
        (student, _, _), memory = policy({'img': chunk}, first, memory)
        outputs.append(student.reshape(-1, N_ACTIONS))
    return torch.cat(outputs)


def teacher_forced(policy, features, teacher):
    """Per-frame KL(teacher || student) and the teacher's argmax action, as in train.run_episodes."""
    student = torch.cat([student_log_probs(policy, f) for f in features])
    reference = torch.cat(teacher)
    kl = F.kl_div(student, reference, log_target=True, reduction='none').sum(-1)
    return kl.numpy(), reference.argmax(-1).numpy()


def perturb_teacher_forced(features, spec, rng):
    """spec is None, ('zero', indices) or ('shuffle', indices). Shuffle draws values from other frames of the eval set."""
    if spec is None:
        return features
    mode, indices = spec
    flat = np.concatenate(features)
    columns = MAP_SIZE + indices
    if mode == 'zero':
        flat[:, columns] = 0
    else:
        flat[:, columns] = flat[rng.permutation(len(flat))][:, columns]
    return np.split(flat, np.cumsum([len(f) for f in features])[:-1])


def kl_metrics(kl, action):
    counts = np.bincount(action, minlength=N_ACTIONS)
    sums = np.bincount(action, weights=kl, minlength=N_ACTIONS)
    return {'kl': float(kl.mean()), 'per_action': (sums / np.maximum(counts, 1)).tolist(),
            'counts': counts.tolist()}


def make_observation(spec, rng, pool, record):
    def observation(symbolic, state):
        features = np.array(model.encode_state(symbolic, state), dtype=np.float32)
        if record is not None:
            record.append(features[MAP_SIZE:].copy())
        if spec is not None:
            mode, indices = spec
            columns = MAP_SIZE + indices
            if mode == 'zero':
                features[columns] = 0
            else:
                features[columns] = pool[rng.integers(len(pool))][indices]
        return features
    return observation


def play(env, policy, specs, pool=None, record=None):
    """Returns one list of benchmark episode rows per draw of the condition."""
    draws = []
    for index, spec in enumerate(specs):
        rows = []
        for seed in GAMEPLAY_SEEDS:
            observation = make_observation(spec, np.random.default_rng([seed, index]), pool, record)
            rows.append(benchmark.episode(env, policy, observation, seed, STEP_CAP))
        draws.append(rows)
    return draws


def per_seed_gameplay(draws):
    """Per-seed values, averaged over draws for conditions with several draws."""
    def per_seed(value):
        return np.mean([[value(row) for row in rows] for rows in draws], axis=0)
    metrics = {
        'reward': per_seed(lambda r: r['reward']),
        'achievements': per_seed(lambda r: len(r['achievements'])),
        'steps': per_seed(lambda r: r['steps']),
        'capped': per_seed(lambda r: not r['terminated']),
    }
    for item in PICKAXES:
        metrics[item] = per_seed(lambda r, item=item: item in r['achievements'])
    return metrics


def sem(values):
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def paired(base, condition):
    diff = condition - base
    return float(diff.mean()), sem(diff)


@torch.no_grad()
def sensitivity(policy, features, base_log_probs):
    results = []
    for k in range(SCALARS):
        shifted = [f.copy() for f in features]
        for f in shifted:
            f[:, MAP_SIZE + k] += ARROW_DELTA
        log_probs = torch.cat([student_log_probs(policy, f) for f in shifted])
        results.append(float((log_probs - base_log_probs).abs().mean()))
    return results


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    started = time.monotonic()
    print_layout()
    env = craftax_env.make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', False)
    check_layout(env)

    policy = model.load_policy(CHECKPOINT)
    groups = draw_groups()
    conditions = {
        'baseline': [None],
        'inventory_zero': [('zero', INVENTORY)],
        'inventory_shuffle': [('shuffle', INVENTORY)],
        'control_intrinsics_shuffle': [('shuffle', INTRINSICS)],
        'control_random_group': [('shuffle', group) for group in groups],
    }
    print('Random groups (scalar k):', [g.tolist() for g in groups], flush=True)

    # A. Teacher-forced KL on the held-out teacher seeds.
    val_paths, features, teacher = load_validation()
    tf = {}
    for name, specs in conditions.items():
        draws = []
        for index, spec in enumerate(specs):
            rng = np.random.default_rng([SEED, index])
            kl, action = teacher_forced(policy, perturb_teacher_forced(features, spec, rng), teacher)
            draws.append(kl_metrics(kl, action))
        tf[name] = draws
        print(f'KL {name}: {np.mean([d["kl"] for d in draws]):.4f}', flush=True)
    reference_kl = train.run_episodes(policy, val_paths, float('inf'))['kl']
    if abs(reference_kl - tf['baseline'][0]['kl']) > 1e-4:
        raise RuntimeError(f'Baseline KL {tf["baseline"][0]["kl"]} != train.run_episodes {reference_kl}')
    print(f'Baseline KL matches train.run_episodes ({reference_kl:.4f})', flush=True)

    # B. Gameplay on the unseen benchmark seeds. The inventory pool holds baseline scalar vectors.
    gameplay_draws, record = {}, []
    gameplay_draws['baseline'] = play(env, policy, conditions['baseline'], record=record)
    pool = np.stack(record)
    print(f'Pool: {len(pool)} baseline timesteps', flush=True)
    for name, specs in conditions.items():
        if name != 'baseline':
            gameplay_draws[name] = play(env, policy, specs, pool=pool)
        print(f'Gameplay {name} done at {time.monotonic() - started:.0f}s', flush=True)
    gameplay = {name: per_seed_gameplay(draws) for name, draws in gameplay_draws.items()}

    # C. Weights and sensitivity of the scalar branch's first Linear.
    weight = policy.net.img_process.scalar[0].weight.detach()
    if weight.shape != (128, SCALARS):
        raise RuntimeError(f'Unexpected scalar Linear shape {tuple(weight.shape)}')
    norms = torch.linalg.vector_norm(weight, dim=0).numpy()
    base_log_probs = torch.cat([student_log_probs(policy, f) for f in features])
    sens = sensitivity(policy, features, base_log_probs)

    # Summaries.
    base_kl = tf['baseline'][0]['kl']
    print('\n## A. Teacher-forced KL and gameplay\n')
    print('| Condition | KL | Δ KL | Reward (±SE) | Δ reward (±2SE paired) | Achievements | Steps | '
          'Wood pickaxe | Stone pickaxe | Iron pickaxe | Capped |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    summary = {}
    for name in conditions:
        kl = float(np.mean([d['kl'] for d in tf[name]]))
        per = gameplay[name]
        d_reward, se_reward = paired(gameplay['baseline']['reward'], per['reward'])
        summary[name] = {
            'kl': kl, 'kl_draws': [d['kl'] for d in tf[name]],
            'reward': float(per['reward'].mean()), 'reward_sem': sem(per['reward']),
            'reward_delta': d_reward, 'reward_delta_sem': se_reward,
            'achievements': float(per['achievements'].mean()),
            'steps': float(per['steps'].mean()),
            'capped': float(per['capped'].sum()),
            'pickaxes': {item: float(per[item].sum()) for item in PICKAXES},
            'per_seed_reward': per['reward'].tolist(),
        }
        s = summary[name]
        print(f'| {name} | {kl:.4f} | {100 * (kl - base_kl) / base_kl:+.1f}% | '
              f'{s["reward"]:.2f} ± {s["reward_sem"]:.2f} | {d_reward:+.2f} ± {2 * se_reward:.2f} | '
              f'{s["achievements"]:.2f} | {s["steps"]:.0f} | {s["pickaxes"]["make_wood_pickaxe"]:.1f}/12 | '
              f'{s["pickaxes"]["make_stone_pickaxe"]:.1f}/12 | {s["pickaxes"]["make_iron_pickaxe"]:.1f}/12 | '
              f'{s["capped"]:.1f} |')

    per_action_base = np.array(tf['baseline'][0]['per_action'])
    per_action_inv = np.mean([d['per_action'] for d in tf['inventory_shuffle']], axis=0)
    counts = np.array(tf['baseline'][0]['counts'])
    candidates = [a for a in range(N_ACTIONS) if counts[a] > 0]
    top = sorted(candidates, key=lambda a: -(per_action_inv[a] - per_action_base[a]))[:5]
    print('\n### Per-action KL (top 5 by inventory_shuffle increase)\n')
    print('| Action | Frames | baseline | inventory_zero | inventory_shuffle | intrinsics_shuffle | random_group |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for a in top:
        row = [np.mean([d['per_action'][a] for d in tf[name]]) for name in conditions]
        print(f'| {craftax_constants.Action(a).name} | {counts[a]} | ' + ' | '.join(f'{v:.4f}' for v in row) + ' |')

    print('\n## C. First scalar Linear (34→128): column norms and sensitivity\n')
    print('| Rank | Feature | Index | L2 norm of weight column | Mean abs Δ log-prob (+0.1) |')
    print('| ---: | --- | ---: | ---: | ---: |')
    order = np.argsort(-norms)
    for rank, k in enumerate(order, 1):
        print(f'| {rank} | {NAMES[k]} | {MAP_SIZE + k} | {norms[k]:.4f} | {sens[k]:.5f} |')

    # Verdict by the user's rule. "Beyond seed noise" means |paired Δ| > 2 SE over the 12 seeds.
    inv = summary['inventory_shuffle']
    increase = 100 * (inv['kl'] - base_kl) / base_kl
    d_ach, se_ach = paired(gameplay['baseline']['achievements'], gameplay['inventory_shuffle']['achievements'])
    beyond_gameplay = abs(inv['reward_delta']) > 2 * inv['reward_delta_sem'] or abs(d_ach) > 2 * se_ach
    degrades = inv['reward_delta'] < -2 * inv['reward_delta_sem'] or d_ach < -2 * se_ach
    if increase < 10 and not beyond_gameplay:
        label = 'largely ignores the inventory'
    elif increase >= 10 and degrades:
        label = 'uses the inventory; input fix is lower priority'
    else:
        label = 'ambiguous'
    control_text = '; '.join(
        f'{name} reward Δ {summary[name]["reward_delta"]:+.2f} ± {2 * summary[name]["reward_delta_sem"]:.2f}'
        for name in ('control_intrinsics_shuffle', 'control_random_group'))
    print(f'\nVerdict: inventory_shuffle changes KL by {increase:+.1f}% (rule threshold 10%); '
          f'reward Δ {inv["reward_delta"]:+.2f} ± {2 * inv["reward_delta_sem"]:.2f}; '
          f'achievements Δ {d_ach:+.2f} ± {2 * se_ach:.2f}; controls: {control_text} → {label}', flush=True)

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({
        'checkpoint': str(CHECKPOINT), 'torch_threads': 2, 'seed': SEED,
        'gameplay_seeds': list(GAMEPLAY_SEEDS), 'step_cap': STEP_CAP, 'draws': DRAWS,
        'groups': [g.tolist() for g in groups], 'validation_episodes': [p.name for p in val_paths],
        'conditions': summary,
        'per_action_kl': {name: [d['per_action'] for d in tf[name]] for name in conditions},
        'weights': [{'feature': NAMES[k], 'index': MAP_SIZE + int(k), 'column_norm': float(norms[k]),
                     'sensitivity': sens[k]} for k in order],
        'verdict': label, 'inventory_shuffle_kl_increase_pct': increase,
        'seconds': time.monotonic() - started,
    }, indent=2) + '\n')
    print(f'Total {time.monotonic() - started:.0f}s; wrote {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
