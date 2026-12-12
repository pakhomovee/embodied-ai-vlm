"""Summarize benchmark logs; incomplete episodes remain visible."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs' / 'benchmark-30'
REPORT = ROOT / 'DEEPSEEK_PLAY.md'
BASELINE = ROOT.parent / 'craftax-ReMDM-planner' / 'results' / 'inference' / 'expert_local.json'


def main():
    baseline = json.loads(BASELINE.read_text())
    completed, errors, in_progress, total_cost, calls = [], [], [], 0.0, 0
    uninterrupted_seconds = []
    for path in sorted(OUT.glob('seed-*.jsonl')):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        steps = [r for r in records if 'action' in r]
        for record in records:
            total_cost += record.get('cost_usd', 0)
            calls += sum('usage' in req for req in record.get('requests', []))
        summary = next((r for r in records if r.get('summary')), None)
        error = records[-1] if records and 'error' in records[-1] else None
        if summary:
            completed.append((summary, sum(r['reward'] for r in steps)))
            if not any("error" in r for r in records) and summary["seed"] not in range(10000, 10005):
                uninterrupted_seconds.append(summary["seconds"])
        elif error:
            errors.append((path.stem, error['error']))
        else:
            in_progress.append(path.stem)
    lines = ['# DeepSeek Craftax benchmark', '',
             '30 first-life games, seeds 10000–10029, with DeepSeek Flash and the same prompts as llm-play; limit 2048 steps. PPO-RNN uses its existing 32-environment first-life baseline (seed 0, 1024 environment steps, temperature 1). Different seeds and observation representations mean this is not a paired comparison.', '',
             f'Completed: {len(completed)}/30. Stopped: {len(errors)}. In progress: {len(in_progress)}.', '',
             '| Metric | DeepSeek | PPO-RNN |', '| --- | ---: | ---: |',
             f'| Mean first-life return | {mean(r for _, r in completed):.3f} | {baseline["mean_return_first_life"]:.3f} |' if completed else f'| Mean first-life return | Pending | {baseline["mean_return_first_life"]:.3f} |',
             f'| Mean episode length | {mean(s["steps"] for s, _ in completed):.1f} | {baseline["mean_episode_length"]:.1f} |' if completed else f'| Mean episode length | Pending | {baseline["mean_episode_length"]:.1f} |', '',
             (f'For the {len(uninterrupted_seconds)} completed games that ran without interruption, mean wall-clock time was **{mean(uninterrupted_seconds):.0f} seconds ({mean(uninterrupted_seconds) / 60:.1f} minutes)** per game. Other games were resumed, so their summary times omit earlier segments. Multiple games ran concurrently, and timing includes API latency and local computation.' if uninterrupted_seconds else 'Timing is not yet available.'), '',
             f'Estimated API cost so far: **${total_cost:.6f} USD** across {calls} reported requests, including stopped episodes. The estimate uses peak token prices, so actual off-peak charges may be lower. Calls without usage cannot be counted. A separate connectivity check cost an estimated $0.000003.', '',
             '## Achievement rates', '', '| Achievement | DeepSeek | PPO-RNN |', '| --- | ---: | ---: |']
    counts = Counter(a for summary, _ in completed for a in summary['achievements'])
    for achievement, rate in baseline['achievement_rates'].items():
        deepseek = f'{100 * counts[achievement] / len(completed):.1f}%' if completed else 'Pending'
        lines.append(f'| {achievement} | {deepseek} | {100 * rate:.1f}% |')
    if errors:
        lines.extend(['', '## Stopped episodes', ''])
        lines.extend(f'- {seed}: {error}' for seed, error in errors)
    lines.extend(['', 'DeepSeek JSONL logs and per-seed output are in `runs/benchmark-30/`. PPO-RNN results: [expert_local.json](../craftax-ReMDM-planner/results/inference/expert_local.json). From the repository root, run `cd deepseek-play && uv run report_benchmark.py` to refresh this report.', ''])
    REPORT.write_text('\n'.join(lines))
    print(f'Wrote {REPORT}: {len(completed)} completed, {len(errors)} failed, estimated ${total_cost:.6f}')


if __name__ == '__main__':
    main()
