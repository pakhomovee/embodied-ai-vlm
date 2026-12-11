"""Train the adapter after each complete teacher game."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from distill_policy import describe, run_epoch
from pipeline import Collector, SCHEMA, WEIGHTS, load_state_policy, load_tiny

INITIAL_ADAPTER = Path('artifacts/adapter-distilled.pt')
OUTPUT = Path('artifacts/adapter-game-by-game.pt')
HISTORY = Path('artifacts/game-by-game-history.json')
RESUME = Path('artifacts/game-by-game-resume.pt')
DURATION_SECONDS = None
TRAIN_SEED = 1000
VALIDATION_SEED = 900000
VALIDATION_GAMES = 2
EPOCHS_PER_GAME = 2
CHUNK_SIZE = 64
LEARNING_RATE = 1e-4


def main():
    started = monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    collector = Collector(load_tiny(WEIGHTS))
    policy = load_state_policy(INITIAL_ADAPTER, WEIGHTS)
    adapter = policy.net.img_process.requires_grad_(True)
    policy.net.img_process = torch.nn.Identity()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE)
    teacher_hash = sha256(WEIGHTS.read_bytes()).hexdigest()

    def collect(seed):
        # Set the policy RNG independently so validation does not change training rollouts.
        torch.manual_seed(seed)
        return np.stack(list(collector.episode(seed, sys.maxsize, 1, policy_targets=True)))

    print('Collecting held-out teacher games', flush=True)
    validation = [collect(VALIDATION_SEED + i) for i in range(VALIDATION_GAMES)]
    baseline = run_epoch(policy, adapter, validation, CHUNK_SIZE, 0)
    print(f'Initial validation | {describe(baseline)}', flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    history = [{'game': 0, 'validation': baseline}]
    resumed = torch.load(RESUME, map_location='cpu', weights_only=True) if RESUME.exists() else None
    if resumed:
        if resumed['teacher'] != teacher_hash:
            raise ValueError('Resume checkpoint uses different teacher weights')
        adapter.load_state_dict(resumed['adapter'])
        optimizer.load_state_dict(resumed['optimizer'])
        history = resumed['history']

    def save(game, metrics):
        with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
            checkpoint = Path(temporary) / 'adapter.pt'
            torch.save({
                'adapter': adapter.state_dict(), 'width': adapter[0].out_features,
                'schema': SCHEMA, 'teacher': teacher_hash, 'game': game,
                'validation_kl': metrics['kl'], 'validation_mse': metrics['mse'],
                'validation_agreement': metrics['agreement'],
            }, checkpoint)
            checkpoint.replace(OUTPUT)

    if resumed:
        best_kl = resumed['best_kl']
        game = resumed['game']
    else:
        if OUTPUT.exists() or HISTORY.exists():
            raise FileExistsError('Output exists without a resumable checkpoint')
        save(0, baseline)
        best_kl = baseline['kl']
        game = 0
    while DURATION_SECONDS is None or monotonic() - started < DURATION_SECONDS:
        game += 1
        rows = collect(TRAIN_SEED + game - 1)
        print(f'Game {game} | {len(rows)} frames', flush=True)
        epochs = []
        for epoch in range(1, EPOCHS_PER_GAME + 1):
            metrics = run_epoch(policy, adapter, [rows], CHUNK_SIZE, 0, optimizer)
            epochs.append(metrics)
            print(f'  Epoch {epoch} | {describe(metrics)}', flush=True)
        metrics = run_epoch(policy, adapter, validation, CHUNK_SIZE, 0)
        print(f'  Validation | {describe(metrics)}', flush=True)
        history.append({'game': game, 'frames': len(rows), 'training': epochs, 'validation': metrics})
        HISTORY.write_text(json.dumps(history, indent=2) + '\n')
        if metrics['kl'] < best_kl:
            best_kl = metrics['kl']
            save(game, metrics)
        with TemporaryDirectory(dir=RESUME.parent) as temporary:
            state = Path(temporary) / 'resume.pt'
            torch.save({'adapter': adapter.state_dict(), 'optimizer': optimizer.state_dict(),
                        'teacher': teacher_hash, 'game': game, 'best_kl': best_kl,
                        'history': history}, state)
            state.replace(RESUME)
    print(f'Time limit reached after {game} games; best validation KL {best_kl:.5f}', flush=True)


if __name__ == '__main__':
    main()
