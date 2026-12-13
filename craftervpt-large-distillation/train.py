"""Teacher/student distillation with replay and resumable checkpoints."""

import hashlib
import json
import os
import pathlib
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
import crafterdojo.model.vpt.lib.tree_util as tree_util
import craftax.craftax_env as craftax_env

# model puts the state-adapter directory on sys.path, so it must be imported before benchmark.
import model
import benchmark
import pipeline

ARTIFACTS = pathlib.Path(os.environ.get('DISTILL_ARTIFACTS', 'artifacts'))
REPLAY = ARTIFACTS / 'replay'
VALIDATION = ARTIFACTS / 'validation'
SEED_DATA = pathlib.Path('../craftervpt-state-adapter/artifacts/teacher-forced')
LEGACY_STUDENT = pathlib.Path('../craftervpt-state-adapter/artifacts/student-rollouts')
LEGACY_REPLAY = pathlib.Path('../craftervpt-hybrid-dagger/artifacts/replay')
FRESH_GPU = bool(os.environ.get("DISTILL_ARTIFACTS"))
TIME_LIMIT = int(os.environ.get("DISTILL_TIME_LIMIT", 3540 if FRESH_GPU else 180 * 60))
CHUNK = 64
ROLLOUT_STEPS = 2048
VALIDATION_STEPS = 2048
STUDENT_EPISODES = 6
TEACHER_EPISODES = 2
TRAIN_EPISODES_PER_GROUP = 12
VALIDATION_INTERVAL_SECONDS = 300
TEACHER_VALIDATION_SEEDS = range(70000, 70004)
GAMEPLAY_VALIDATION_SEEDS = range(71000, 71006)
ENCODER_LEARNING_RATE = 1e-4
CORE_LEARNING_RATE = 1e-4
EMBEDDING_LOSS_WEIGHT = 1.0
LATE_GAME_WEIGHT = 4.0
INVENTORY_START = model.MAP_SIZE
DIAMOND = INVENTORY_START + 4
IRON_PICKAXE = INVENTORY_START + 8
IRON_SWORD = INVENTORY_START + 11


def read_rows(path):
    return np.memmap(path, mode='r', dtype=pipeline.DTYPE).reshape(-1, pipeline.ROW_SIZE + pipeline.ACTION_COUNT)


def late_game(features):
    return (features[..., DIAMOND] > 0) | (features[..., IRON_PICKAXE] > 0) | (features[..., IRON_SWORD] > 0)


def run_episodes(policy, paths, deadline, optimizer=None):
    total = embedding_total = correct = frames = 0
    device = next(policy.parameters()).device
    captured = {}

    def capture(_module, _inputs, output):
        captured['embedding'] = output

    handle = policy.net.img_process.register_forward_hook(capture)
    try:
        with torch.set_grad_enabled(optimizer is not None):
            for path in paths:
                rows = torch.from_numpy(read_rows(path).astype(np.float32)).to(device)
                memory = tree_util.tree_map(lambda x: x.to(device) if x is not None else None, policy.initial_state(1))
                for start in range(0, len(rows), CHUNK):
                    if time.monotonic() >= deadline:
                        return None
                    chunk = rows[None, start:start + CHUNK]
                    features = chunk[..., :pipeline.STATE_SIZE]
                    teacher_embedding = chunk[..., pipeline.STATE_SIZE:pipeline.ROW_SIZE]
                    teacher = F.log_softmax(chunk[..., pipeline.ROW_SIZE:], dim=-1)
                    first = torch.zeros(features.shape[:2], dtype=torch.bool, device=device)
                    first[:, 0] = start == 0
                    (student, _, _), memory = policy({'img': features}, first, memory)
                    memory = tree_util.tree_map(lambda x: x.detach(), memory)
                    student = student.reshape_as(teacher)
                    student_embedding = captured['embedding']
                    kl = F.kl_div(student, teacher, log_target=True, reduction='none').sum(-1)
                    embedding_error = (student_embedding - teacher_embedding).pow(2).mean(-1)
                    weight = torch.where(late_game(features), LATE_GAME_WEIGHT, 1.0)
                    loss = (weight * (kl + EMBEDDING_LOSS_WEIGHT * embedding_error)).sum() / weight.sum()
                    if optimizer is None and not torch.isfinite(loss):
                        raise RuntimeError('Non-finite training loss')
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],
                                                       1.0, error_if_nonfinite=True)
                        optimizer.step()
                    n = features.shape[1]
                    frames += n
                    total += kl.detach().sum()
                    embedding_total += embedding_error.detach().sum()
                    correct += (student.argmax(-1) == teacher.argmax(-1)).sum()
    finally:
        handle.remove()
    return {'kl': float(total) / frames, 'embedding_mse': float(embedding_total) / frames,
            'agreement': float(correct) / frames, 'frames': frames}


def atomic_save(data, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = pathlib.Path(temp) / path.name
        torch.save(data, pending)
        pending.replace(path)


def main():
    started = time.monotonic()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPLAY.mkdir(exist_ok=True)
    VALIDATION.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    teacher_hash = hashlib.sha256(pipeline.WEIGHTS.read_bytes()).hexdigest()
    for dataset in (() if FRESH_GPU else (SEED_DATA, LEGACY_STUDENT)):
        if ((dataset / 'teacher.sha256').read_text() != teacher_hash
                or (dataset / 'schema.txt').read_text() != pipeline.POLICY_SCHEMA):
            raise ValueError(f'Incompatible cached dataset: {dataset}')
    device = torch.device('cuda' if FRESH_GPU else 'cpu')
    if FRESH_GPU:
        print(f'Training on {torch.cuda.get_device_name(device)}', flush=True)
        torch.set_float32_matmul_precision('high')
    policy = model.new_policy().to(device)
    initial_checkpoint = os.environ.get('DISTILL_INITIAL_CHECKPOINT')
    if initial_checkpoint and not (ARTIFACTS / 'last.pt').exists():
        initial = torch.load(initial_checkpoint, map_location='cpu', weights_only=True)
        if (initial['teacher'] != teacher_hash or initial['architecture'] != model.ARCHITECTURE
                or initial['schema'] != pipeline.SCHEMA):
            raise ValueError('Incompatible starting checkpoint')
        policy.load_state_dict(initial['policy'])
        print(f"Initialized student from {initial_checkpoint}, round {initial['round']}", flush=True)
    optimizer = torch.optim.AdamW([
        {'params': policy.net.img_process.parameters(), 'lr': ENCODER_LEARNING_RATE},
        {'params': [p for n, p in policy.net.named_parameters() if not n.startswith('img_process.')]
                   + list(policy.pi_head.parameters()), 'lr': CORE_LEARNING_RATE},
    ], weight_decay=1e-4, fused=FRESH_GPU)
    teacher = pipeline.load_tiny(pipeline.WEIGHTS).to(device)
    teacher_collector = pipeline.Collector(teacher)
    student_collector = pipeline.Collector(teacher, policy)
    env = craftax_env.make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', False)
    last_path = ARTIFACTS / 'last.pt'
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['teacher'] != teacher_hash or saved['architecture'] != model.ARCHITECTURE:
            raise ValueError('Incompatible resume checkpoint')
        policy.load_state_dict(saved['policy'])
        optimizer.load_state_dict(saved['optimizer'])
        for group, rate in zip(optimizer.param_groups, (ENCODER_LEARNING_RATE, CORE_LEARNING_RATE)):
            group['lr'] = rate
        rng.bit_generator.state = saved['rng']
        torch.set_rng_state(saved['torch_rng'])
        completed_seconds = saved['elapsed_seconds']
        round_number = saved['round']
        best_reward = saved['best_reward']
        best_kl = saved['best_kl']
        history = saved['history']
        last_validation = saved['last_validation']
    else:
        completed_seconds = 0.0
        round_number = 0
        best_reward = float('-inf')
        best_kl = float('inf')
        history = []
        last_validation = -VALIDATION_INTERVAL_SECONDS
    deadline = started + (TIME_LIMIT if FRESH_GPU else max(0, TIME_LIMIT - completed_seconds))

    def elapsed():
        return completed_seconds + time.monotonic() - started

    def collect(collector, path, seed, steps):
        if path.exists():
            return True
        torch.manual_seed(seed)
        rows = []
        for row in collector.episode(seed, steps, 1, policy_targets=True):
            if time.monotonic() >= deadline:
                return False
            rows.append(row)
        if not rows:
            raise RuntimeError('Empty episode')
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            pending = pathlib.Path(temp) / path.name
            np.stack(rows).astype(pipeline.DTYPE).tofile(pending)
            pending.replace(path)
        print(f'Collected {path.name}: {len(rows)} frames', flush=True)
        return True

    def checkpoint():
        return {'architecture': model.ARCHITECTURE, 'schema': pipeline.SCHEMA, 'teacher': teacher_hash,
                'policy': policy.state_dict(), 'optimizer': optimizer.state_dict(),
                'round': round_number, 'elapsed_seconds': elapsed(),
                'rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                'best_reward': best_reward, 'best_kl': best_kl, 'history': history,
                'last_validation': last_validation}

    def collect_group(collector, paths, seeds, steps):
        if not FRESH_GPU:
            return all(collect(collector, p, s, steps) for p, s in zip(paths, seeds))
        pending = [(p, s) for p, s in zip(paths, seeds) if not p.exists()]
        if not pending:
            return True
        started_rollout = time.monotonic()
        torch.manual_seed(pending[0][1])
        episodes = collector.gpu_episodes(
            [seed for _, seed in pending], steps, lambda: time.monotonic() >= deadline
        )
        if episodes is None:
            return False
        for (path, _), episode in zip(pending, episodes):
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                staged = pathlib.Path(temp) / path.name
                episode.tofile(staged)
                staged.replace(path)
        frames = sum(map(len, episodes))
        seconds = time.monotonic() - started_rollout
        print(f'Collected {len(episodes)} episodes, {frames} frames in {seconds:.1f}s '
              f'({frames / seconds:.1f} frames/s)', flush=True)
        return True

    if not collect_group(teacher_collector, [VALIDATION / f'episode_{s}.bin' for s in TEACHER_VALIDATION_SEEDS],
                         TEACHER_VALIDATION_SEEDS, VALIDATION_STEPS):
        return
    validation_paths = sorted(VALIDATION.glob('episode_*.bin'))
    teacher_seed_paths = sorted(SEED_DATA.glob('episode_*.bin'))
    student_seed_paths = sorted(LEGACY_STUDENT.glob('episode_*.bin')) + sorted(LEGACY_REPLAY.glob('*.bin'))
    if FRESH_GPU:
        teacher_seed_paths, student_seed_paths = [], []
    if not FRESH_GPU and (not teacher_seed_paths or not student_seed_paths):
        raise RuntimeError('Seed datasets are missing')
    print(f'Starting at round {round_number}; {elapsed():.1f}s of {TIME_LIMIT}s elapsed', flush=True)

    checks = []
    while time.monotonic() < deadline:
        round_number += 1
        completed_round = True
        for kind, count, collector in [('teacher', TEACHER_EPISODES, teacher_collector),
                                       ('student', STUDENT_EPISODES, student_collector)]:
            base = 100000 + round_number * 100 + (0 if kind == 'teacher' else 20)
            seeds = range(base, base + count)
            paths = [REPLAY / f'{kind}_{seed}.bin' for seed in seeds]
            if not collect_group(collector, paths, seeds, ROLLOUT_STEPS):
                completed_round = False
                break
        if not completed_round:
            round_number -= 1
            break
        teacher_paths = teacher_seed_paths + sorted(REPLAY.glob('teacher_*.bin'))
        student_paths = student_seed_paths + sorted(REPLAY.glob('student_*.bin'))
        selected = []
        for group in (teacher_paths, student_paths):
            indices = rng.choice(len(group), size=min(TRAIN_EPISODES_PER_GROUP, len(group)), replace=False)
            selected.extend(group[int(i)] for i in indices)
        rng.shuffle(selected)
        train_metrics = run_episodes(policy, selected, deadline, optimizer)
        if train_metrics is None:
            round_number -= 1
            print('Time limit during training pass', flush=True)
            break
        record = {'round': round_number, 'elapsed_seconds': elapsed(), 'training': train_metrics,
                  'teacher_replay_episodes': len(teacher_paths), 'student_replay_episodes': len(student_paths)}
        if elapsed() - last_validation >= VALIDATION_INTERVAL_SECONDS:
            validation_metrics = run_episodes(policy, validation_paths, deadline)
            if validation_metrics is None:
                round_number -= 1
                break
            rewards = []
            teacher_rewards = []
            for seed in GAMEPLAY_VALIDATION_SEEDS:
                if time.monotonic() >= deadline:
                    break
                teacher_row = benchmark.episode(env, teacher, lambda _symbolic, state: pipeline.render_state(state),
                                                seed, 2048)
                row = benchmark.episode(env, policy, lambda symbolic, state: np.array(pipeline.encode_state(symbolic, state)),
                                        seed, 2048)
                rewards.append(row['reward'])
                teacher_rewards.append(teacher_row['reward'])
            if len(rewards) == len(GAMEPLAY_VALIDATION_SEEDS):
                mean_reward = float(np.mean(rewards))
                mean_teacher_reward = float(np.mean(teacher_rewards))
                record['validation'] = validation_metrics
                record['gameplay_reward'] = mean_reward
                record['gameplay_rewards'] = rewards
                record['teacher_gameplay_reward'] = mean_teacher_reward
                record['teacher_gameplay_rewards'] = teacher_rewards
                last_validation = elapsed()
                if mean_reward > best_reward or (mean_reward == best_reward and validation_metrics['kl'] < best_kl):
                    best_reward, best_kl = mean_reward, validation_metrics['kl']
                    record['best'] = True
        history.append(record)
        atomic_save(checkpoint(), last_path)
        if record.get('best'):
            atomic_save(checkpoint(), ARTIFACTS / 'best.pt')
        pending = ARTIFACTS / '.history.json.tmp'
        pending.write_text(json.dumps(history, indent=2) + '\n')
        pending.replace(ARTIFACTS / 'history.json')
        print(json.dumps(record), flush=True)
        if FRESH_GPU and 'validation' in record:
            checks.append((record['validation']['kl'], record['gameplay_reward']))
            recent = checks[-5:]
            if len(recent) == 5:
                kl, rewards = zip(*recent)
                if max(kl) - min(kl) <= 0.02 and max(rewards) - min(rewards) <= 0.5:
                    print('Early stop: held-out KL and reward stable across five validations', flush=True)
                    break
    print(f'Stopped at {elapsed():.1f}s, round {round_number}; best gameplay reward {best_reward:.3f}', flush=True)


if __name__ == '__main__':
    main()
