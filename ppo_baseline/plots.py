"""Plot recorded development curves and final success; never infer missing results."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .suite import TASKS
    from .report import collect
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, constrained_layout=True)
    for task, ax in zip(TASKS, axes.flat):
        path = args.run / task
        points = {}
        for file in sorted(path.glob('dev-*.json')):
            if file.name.startswith('dev-') and file.stem[4:].isdigit():
                row = json.loads(file.read_text())
                points[row['steps']] = row['success_rate']
        if points:
            steps = sorted(points)
            ax.plot(steps, [100*points[s] for s in steps], color='#2463a5', linewidth=2)
        else:
            ax.text(.5, .5, 'No development results', ha='center', transform=ax.transAxes)
        ax.set(title=task.replace('_', ' '), xlabel='PPO environment transitions', ylabel='Dev success (%)', ylim=(-2, 102))
        ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        ax.grid(alpha=.2)
    fig.suptitle('Development success during training (20 ordinary maps per task)')
    fig.savefig(args.out / 'development-curves.png', dpi=180)
    plt.close(fig)
    rows = collect(args.run, 'final')
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for i, row in enumerate(rows):
        if row['success_rate'] is None:
            ax.text(i, 5, 'Pending', ha='center')
            continue
        rate = 100*row['success_rate']
        ax.bar(i, rate, width=.55, color='#2463a5')
        ax.errorbar(i, rate, yerr=[[rate-100*row['lower_95']], [100*row['upper_95']-rate]],
                    color='#172b42', capsize=5, fmt='none')
        ax.annotate(f"{row['successes']}/{row['episodes']}", (i, max(5, rate+3)), ha='center')
    ax.set(xticks=range(4), xticklabels=[t.replace('_', '\n') for t in TASKS],
           ylim=(0, 110), ylabel='Final success (%)',
           title='Held-out native achievements · 40 ordinary maps per task')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(args.out / 'final-success.png', dpi=180)
    plt.close(fig)
    print(args.out)


if __name__ == '__main__':
    main()
