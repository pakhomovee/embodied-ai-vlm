"""Plot the full training history: action KL, agreement, gameplay reward, and embedding MSE."""

import json
import pathlib

import matplotlib.pyplot as plt

HISTORY = pathlib.Path('artifacts/history.json')
OUTPUT = pathlib.Path('artifacts/training-curve.png')
BEST_ROUND = 139
# The embedding loss and the raised core LR first apply in the round after the first run's last round.
NEW_LOSS_ROUND = 154


def main():
    history = json.loads(HISTORY.read_text())
    validated = [record for record in history if 'validation' in record]
    embedded = [record for record in history if 'embedding_mse' in record['training']]
    best_reward = max(record['gameplay_reward'] for record in validated)

    fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
    kl_ax, agreement_ax, reward_ax, embedding_ax = axes

    kl_ax.plot([r['round'] for r in history], [r['training']['kl'] for r in history], label='training KL (replay)')
    kl_ax.plot([r['round'] for r in validated], [r['validation']['kl'] for r in validated], 'o-', ms=3,
               label='held-out teacher-forced KL')
    kl_ax.set_ylabel('action KL')

    agreement_ax.plot([r['round'] for r in history], [r['training']['agreement'] for r in history],
                      label='training agreement (replay)')
    agreement_ax.plot([r['round'] for r in validated], [r['validation']['agreement'] for r in validated], 'o-', ms=3,
                      label='held-out agreement')
    agreement_ax.set_ylabel('argmax agreement with teacher')

    reward_ax.plot([r['round'] for r in validated], [r['gameplay_reward'] for r in validated], 'o-', ms=3,
                   label='mean of 6 held-out seeds')
    for record in validated:
        reward_ax.scatter([record['round']] * len(record['gameplay_rewards']), record['gameplay_rewards'],
                          s=6, alpha=0.3, color='gray')
    reward_ax.axhline(best_reward, ls=':', color='green', label=f'best mean reward {best_reward:.2f}')
    reward_ax.set_ylabel('gameplay reward')

    embedding_ax.plot([r['round'] for r in embedded], [r['training']['embedding_mse'] for r in embedded],
                      label='training embedding MSE (replay)')
    embedding_ax.set_ylabel('embedding MSE (128-d)')
    embedding_ax.set_xlabel('round')

    for index, ax in enumerate(axes):
        ax.axvline(BEST_ROUND, ls='--', color='black', lw=0.8,
                   label=f'best checkpoint (round {BEST_ROUND})' if index == 0 else None)
        ax.axvline(NEW_LOSS_ROUND, ls='-.', color='tab:red', lw=0.8,
                   label=f'embedding loss and core LR 1e-4 (round {NEW_LOSS_ROUND}+)' if index == 0 else None)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle('Large hybrid student: full training history (179 rounds)')
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150)
    print(f'wrote {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
