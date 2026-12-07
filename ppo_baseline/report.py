"""Package per-task measured results without substituting training reward for success."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from .suite import TASKS


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def collect(root, split):
    rows = []
    for task in TASKS:
        path = root / task
        config = read_json(path / 'config.json') or {}
        result = read_json(path / f'eval-{split}-best.json')
        metrics = {}
        if (path / 'metrics.jsonl').exists():
            for line in (path / 'metrics.jsonl').read_text().splitlines():
                try:
                    item = json.loads(line)
                    metrics[item['update']] = item
                except (json.JSONDecodeError, KeyError):
                    continue  # an interrupted last log row is not a completed update
        trained = max((r['steps'] for r in metrics.values()), default=0)
        row = dict(task=task, status='evaluated' if result else 'pending',
                   horizon=config.get('horizon'), seed=config.get('seed'),
                   bc_epochs=config.get('bc_epochs'), reward=config.get('reward'),
                   trained_steps=trained, selected_steps=None, successes=None,
                   episodes=None, success_rate=None, lower_95=None, upper_95=None)
        if result:
            episodes = result['episodes']
            if result['task'] != task or result['split'] != split:
                raise ValueError(f'Mismatched evaluation: {path}')
            expected = set(range(3000, 3020)) if split == 'dev' else set(range(4000, 4040))
            if len(episodes) != len(expected) or {e['seed'] for e in episodes} != expected:
                raise ValueError(f'Incomplete or duplicated evaluation maps: {path}')
            if result['horizon'] != config['horizon']:
                raise ValueError(f'Evaluation horizon changed: {path}')
            observed = sum(e['success'] for e in episodes) / len(episodes)
            if abs(observed - result['success_rate']) > 1e-9:
                raise ValueError(f'Success count/rate mismatch: {path}')
            row.update(successes=sum(e['success'] for e in episodes), episodes=len(episodes),
                       success_rate=result['success_rate'], lower_95=result['wilson_95'][0],
                       upper_95=result['wilson_95'][1],
                       selected_steps=result['update'] * config['envs'] * config['rollout'])
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['dev', 'final'], default='final')
    p.add_argument('--include-models', action='store_true')
    args = p.parse_args()
    rows = collect(args.run, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(rows, indent=2))
    with (args.out / 'summary.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f'# Craftax PPO {args.split} results', '',
             'Each task uses its own policy. Success is the native goal achievement from an ordinary reset.', '',
             '| Task | Status | Successes | Rate | 95% Wilson interval | PPO transitions | Selected transitions | BC epochs | Reward |',
             '|---|---|---:|---:|---|---:|---:|---:|---|']
    for r in rows:
        score = f"{r['successes']}/{r['episodes']}" if r['episodes'] else '—'
        rate = f"{r['success_rate']:.1%}" if r['success_rate'] is not None else '—'
        ci = f"{r['lower_95']:.1%}–{r['upper_95']:.1%}" if r['lower_95'] is not None else '—'
        lines.append(f"| {r['task']} | {r['status']} | {score} | {rate} | {ci} | {r['trained_steps']} | {r['selected_steps']} | {r['bc_epochs']} | {r['reward']} |")
    lines += ['', 'One training seed per run; the intervals describe variation over fixed evaluation maps, not training-seed uncertainty.',
              'Development maps select checkpoints. Final maps must not be used to tune training.',
              'A failed or pending task remains visible in this report. BC-initialized and shaped-reward runs are separate variants from plain PPO.', '']
    (args.out / 'RESULTS.md').write_text('\n'.join(lines))
    files = []
    for task in TASKS:
        source = args.run / task
        if not source.exists():
            continue
        for path in sorted(source.iterdir()):
            if path.suffix in ('.json', '.jsonl', '.gif') or (args.include_models and path.name == 'best.msgpack'):
                dest = args.out / task / path.name
                dest.parent.mkdir(exist_ok=True)
                shutil.copy2(path, dest)
                files.append(dest)
    manifest = {str(path.relative_to(args.out)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    (args.out / 'sha256.json').write_text(json.dumps(manifest, indent=2))
    archive = args.out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.out.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(args.out.parent))
    print((args.out / 'RESULTS.md').read_text())
    print(f'Archive: {archive}')


if __name__ == '__main__':
    main()
