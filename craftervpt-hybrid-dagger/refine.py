"""Continue replay training from the best DAgger checkpoint."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from hybrid import new_policy
from pipeline import ACTION_COUNT, DTYPE, ROW_SIZE, split_episodes
from train import ARTIFACTS, OLD_STUDENT_DATA, TEACHER_DATA, evaluate_or_train

MAX_PASSES = 40
PATIENCE = 8
TIME_LIMIT = 540


def main():
    start = time.monotonic()
    deadline = start + TIME_LIMIT
    torch.set_num_threads(2)
    saved = torch.load(ARTIFACTS / 'best.pt', map_location='cpu', weights_only=True)
    policy = new_policy()
    policy.load_state_dict(saved['policy'])
    optimizer = torch.optim.AdamW([
        {'params': policy.net.img_process.parameters(), 'lr': 3e-4},
        {'params': list(policy.net.recurrent_layer.parameters()) + list(policy.pi_head.parameters()), 'lr': 2e-5},
    ])
    optimizer.load_state_dict(saved['optimizer'])
    training_paths, validation_paths = split_episodes(TEACHER_DATA, 0)
    paths = training_paths + sorted(OLD_STUDENT_DATA.glob('episode_*.bin'))
    paths += sorted((ARTIFACTS / 'replay').glob('*.bin'))
    def read(path):
        return np.memmap(path, mode='r', dtype=DTYPE).reshape(-1, ROW_SIZE + ACTION_COUNT)
    training = [read(path) for path in paths]
    validation = [read(path) for path in validation_paths]
    rng = np.random.default_rng(31)
    best = saved['validation']['kl']
    best_pass = 0
    history = []
    for epoch in range(1, MAX_PASSES + 1):
        rng.shuffle(training)
        train = evaluate_or_train(policy, training, deadline, optimizer)
        if train is None:
            break
        val = evaluate_or_train(policy, validation, deadline)
        history.append({'pass': epoch, 'elapsed_seconds': time.monotonic() - start,
                        'train': train, 'validation': val})
        (ARTIFACTS / 'refine-history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(history[-1]), flush=True)
        if val['kl'] < best:
            best, best_pass = val['kl'], epoch
            saved.update(policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                         validation=val, refinement_pass=epoch)
            with TemporaryDirectory(dir=ARTIFACTS) as temporary:
                checkpoint = Path(temporary) / 'best.pt'
                torch.save(saved, checkpoint)
                checkpoint.replace(ARTIFACTS / 'best.pt')
        if epoch - best_pass >= PATIENCE:
            break
    print(f'Finished replay refinement at pass {epoch}; best KL {best:.5f}', flush=True)


if __name__ == '__main__':
    main()
