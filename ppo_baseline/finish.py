"""Finish a fixed-budget plain/assisted experiment and package both measured results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import hashlib
from .suite import TASKS


def run(*arguments):
    cmd = [sys.executable, '-u', '-m', *map(str, arguments)]
    print('RUN', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))


def finish_one(folder, destination):
    from .report import collect
    for split in ('dev', 'final'):
        rows = collect(folder, split)  # validates saved cohorts before reusing them
        pending = [row['task'] for row in rows if row['status'] != 'evaluated']
        if pending:
            run('ppo_baseline.suite', '--out', folder, '--require-gpu',
                '--evaluate', split, '--tasks', *pending)
    for task in TASKS:
        result = json.loads((folder / task / 'eval-dev-best.json').read_text())
        # Pick a successful DEVELOPMENT replay if available; never select on final maps.
        episode = next((e for e in result['episodes'] if e['success']), result['episodes'][0])
        replay = folder / task / f"replay-dev-{episode['seed']}.gif"
        if not replay.exists():
            run('ppo_baseline.replay', '--out', folder / task, '--seed', episode['seed'])
    run('ppo_baseline.plots', '--run', folder, '--out', destination)
    run('ppo_baseline.report', '--run', folder, '--out', destination, '--include-models')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--steps', type=int, default=2_000_000)
    p.add_argument('--envs', type=int, default=8)
    p.add_argument('--seed', type=int, default=20)
    p.add_argument('--results-name', default='results-2026-12-07')
    p.add_argument('--skip-training', action='store_true', help='Require complete checkpoints and finish evaluation/packaging only')
    args = p.parse_args()
    plain = args.root / f'ppo-suite-seed{args.seed}'
    assisted = args.root / f'assisted-suite-seed{args.seed}'
    results = args.root / args.results_name
    # Prioritize the variant with informative rewards, then finish the plain control.
    # Both budgets are fixed before either final evaluation is inspected.
    if args.skip_training:
        from flax import serialization
        for folder in (plain, assisted):
            for task in TASKS:
                config = json.loads((folder / task / 'config.json').read_text())
                saved = serialization.msgpack_restore((folder / task / 'latest.msgpack').read_bytes())
                if config['seed'] != args.seed or config['envs'] != args.envs:
                    raise ValueError(f'Configuration mismatch: {folder / task}')
                if int(saved['update']) * config['envs'] * config['rollout'] < args.steps:
                    raise ValueError(f'Incomplete training: {folder / task}')
    else:
        run('ppo_baseline.suite', '--require-gpu', '--out', assisted, '--steps', args.steps,
            '--envs', args.envs, '--seed', args.seed, '--assisted', '--resume')
        run('ppo_baseline.suite', '--require-gpu', '--out', plain, '--steps', args.steps,
            '--envs', args.envs, '--seed', args.seed, '--resume')
    finish_one(plain, results / 'plain')
    finish_one(assisted, results / 'assisted')
    comparisons = {name: json.loads((results / name / 'summary.json').read_text())
                   for name in ('plain', 'assisted')}
    (results / 'comparison.json').write_text(json.dumps(comparisons, indent=2))
    (results / 'README.md').write_text(
        '# Craftax PPO experiment results\n\n'
        'Plain PPO and an assisted variant, one training seed each, four tasks each.\n'
        'Each task received the same online transition target; the assisted pickaxe policies\n'
        'also used 20 epochs of demonstrations. Assisted sword policies used stage rewards\n'
        'without demonstrations. Native achievements on 40 reserved maps determine success.\n\n'
        'See plain/RESULTS.md and assisted/RESULTS.md for measured outcomes, not training return.\n'
        'Charts, per-map results, configurations, hashes, selected checkpoints and development\n'
        'replays are included. Zero-success results remain reported. A single seed does not\n'
        'establish robustness across independent training runs.\n')
    archive = results.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(results.rglob('*')):
            if path.is_file() and path.suffix != '.zip':
                bundle.write(path, path.relative_to(results.parent))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(json.dumps(dict(status='complete', archive=str(archive), sha256=digest,
                          comparison=comparisons)), flush=True)


if __name__ == '__main__':
    main()
