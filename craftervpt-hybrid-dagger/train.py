"""Train the hybrid policy with replay and student-driven distillation."""

import json
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from crafterdojo.model.vpt.lib.tree_util import tree_map
from torch.nn import functional as F

from hybrid import SCHEMA, STATE_SIZE, WEIGHTS, load_tiny, new_policy
from pipeline import ACTION_COUNT, Collector, DTYPE, ROW_SIZE, split_episodes

ARTIFACTS = Path('artifacts')
TEACHER_DATA = Path('../craftervpt-state-adapter/artifacts/teacher-forced')
OLD_STUDENT_DATA = Path('../craftervpt-state-adapter/artifacts/student-rollouts')
ROUNDS = 8
EPISODES_PER_ROUND = 6
STEP_LIMIT = 1024
CHUNK_SIZE = 64
TIME_LIMIT = 1100
SEED = 30000


def evaluate_or_train(policy, episodes, deadline, optimizer=None):
    total = matches = frames = 0
    with torch.set_grad_enabled(optimizer is not None):
        for rows in episodes:
            memory = policy.initial_state(1)
            for start in range(0, len(rows), CHUNK_SIZE):
                if optimizer is not None and time.monotonic() >= deadline:
                    return None
                chunk = torch.from_numpy(np.asarray(rows[start:start + CHUNK_SIZE], dtype=np.float32))[None]
                features = chunk[..., :STATE_SIZE]
                teacher = F.log_softmax(chunk[..., ROW_SIZE:], dim=-1)
                first = torch.zeros(features.shape[:2], dtype=torch.bool)
                first[:, 0] = start == 0
                (student, _, _), memory = policy({'img': features}, first, memory)
                student = student.reshape_as(teacher)
                memory = tree_map(lambda x: x.detach(), memory)
                loss = F.kl_div(student, teacher, log_target=True, reduction='none').sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                n = features.shape[1]
                total += loss.item() * n
                matches += (student.argmax(-1) == teacher.argmax(-1)).sum().item()
                frames += n
    return {'kl': total / frames, 'agreement': matches / frames, 'frames': frames}


def main():
    started = time.monotonic()
    deadline = started + TIME_LIMIT
    if ARTIFACTS.exists():
        raise FileExistsError(ARTIFACTS)
    ARTIFACTS.mkdir()
    replay_dir = ARTIFACTS / 'replay'
    replay_dir.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_paths, val_paths = split_episodes(TEACHER_DATA, 0)
    def read(path):
        return np.memmap(path, mode='r', dtype=DTYPE).reshape(-1, ROW_SIZE + ACTION_COUNT)
    replay = [read(path) for path in train_paths]
    replay += [read(path) for path in sorted(OLD_STUDENT_DATA.glob('episode_*.bin'))]
    validation = [read(path) for path in val_paths]
    policy = new_policy()
    optimizer = torch.optim.AdamW([
        {'params': policy.net.img_process.parameters(), 'lr': 3e-4},
        {'params': list(policy.net.recurrent_layer.parameters()) + list(policy.pi_head.parameters()), 'lr': 2e-5},
    ])
    teacher_hash = sha256(WEIGHTS.read_bytes()).hexdigest()
    collector = Collector(load_tiny(WEIGHTS), policy)
    history = []
    best_kl = float('inf')

    def save(round_number, metrics):
        with TemporaryDirectory(dir=ARTIFACTS) as temporary:
            p = Path(temporary) / 'checkpoint.pt'
            torch.save({'architecture': 'hybrid-cnn-v1', 'schema': SCHEMA,
                        'teacher': teacher_hash, 'policy': policy.state_dict(),
                        'optimizer': optimizer.state_dict(), 'round': round_number,
                        'validation': metrics}, p)
            p.replace(ARTIFACTS / 'best.pt')

    # Bootstrap from existing contiguous teacher and student trajectories.
    for phase in range(ROUNDS + 1):
        if phase:
            for episode in range(EPISODES_PER_ROUND):
                if time.monotonic() >= deadline:
                    break
                seed = SEED + (phase - 1) * EPISODES_PER_ROUND + episode
                torch.manual_seed(seed)
                rows = []
                for row in collector.episode(seed, STEP_LIMIT, 1, policy_targets=True):
                    if time.monotonic() >= deadline:
                        break
                    rows.append(row)
                if rows:
                    path = replay_dir / f'round_{phase:02}_episode_{episode:02}.bin'
                    np.stack(rows).astype(DTYPE).tofile(path)
                    replay.append(read(path))
                print(f'Round {phase}, episode {episode + 1}: {len(rows)} steps', flush=True)
        if time.monotonic() >= deadline:
            break
        order = list(replay)
        rng.shuffle(order)
        train = evaluate_or_train(policy, order, deadline, optimizer)
        if train is None:
            print('Time limit reached during training pass', flush=True)
            break
        validation_metrics = evaluate_or_train(policy, validation, deadline)
        entry = {'round': phase, 'elapsed_seconds': time.monotonic() - started,
                 'replay_episodes': len(replay), 'replay_frames': sum(map(len, replay)),
                 'train': train, 'validation': validation_metrics}
        history.append(entry)
        (ARTIFACTS / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(entry), flush=True)
        if validation_metrics['kl'] < best_kl:
            best_kl = validation_metrics['kl']
            save(phase, validation_metrics)
    print(f'Finished after {time.monotonic() - started:.1f}s, best validation KL {best_kl:.5f}', flush=True)


if __name__ == '__main__':
    main()
