"""Run and report 10 parallel DeepSeek games. Edit constants to configure."""
import concurrent.futures
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs' / 'evaluation-no-near-10'
REPORT = ROOT / 'EVALUATION.md'
SEEDS = range(11000, 11010)
WORKERS = 5


def run(seed):
    log = OUT / f'seed-{seed}.jsonl'
    if log.exists() and any(json.loads(line).get('summary') for line in log.read_text().splitlines()):
        return seed, 0
    code = (f'import play; from pathlib import Path; play.SEED={seed}; '
            f'play.LOG=Path({str(log)!r}); play.MAX_STEPS=300; '
            'play.STOP_ON_DIAMOND=True; play.main(resume=True)')
    with (OUT / f'seed-{seed}.out').open('a') as output:
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    return seed, result.returncode


def report():
    completed, requests, failures = [], [], []
    for seed in SEEDS:
        path = OUT / f'seed-{seed}.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        requests.extend(req for record in records for req in record.get('requests', []))
        steps = [r for r in records if 'action' in r]
        summary = next((r for r in records if r.get('summary')), None)
        if summary:
            completed.append((summary, steps))
        else:
            failures.append(seed)
    count = len(completed)
    lines = ['# DeepSeek evaluation', '', 'Ten independent games, seeds 11000–11009, stop on death, diamond, or 300 steps. Achievement rates and mean first achievement steps use completed games only. This is not a paired comparison with evaluate-conditioned.', '', f'Completed: {count}/10. Incomplete: {len(failures)}.', '', '| Metric | Result |', '| --- | ---: |']
    lines.append(f'| Mean episode length | {mean(s["steps"] for s, _ in completed):.1f} |' if count else '| Mean episode length | — |')
    for label, pred in [('Diamond', lambda s: 'collect_diamond' in s['achievements']), ('Death without diamond', lambda s: s['done'] and 'collect_diamond' not in s['achievements']), ('300-step cap without diamond', lambda s: not s['done'] and 'collect_diamond' not in s['achievements'])]:
        lines.append(f'| {label} | {100 * sum(pred(s) for s, _ in completed) / count:.1f}% |' if count else f'| {label} | — |')
    first = {}
    for _, steps in completed:
        seen = set()
        for step in steps:
            for achievement in set(step.get('achievements', [])) - seen:
                first.setdefault(achievement, []).append(step['step'] + 1)
            seen.update(step.get('achievements', []))
    from craftax.craftax_classic.constants import Achievement
    lines += ['', '## Achievements', '', '| Achievement | Games | Mean step |', '| --- | ---: | ---: |']
    for achievement in Achievement:
        values = first.get(achievement.name.lower(), [])
        lines.append(f'| {achievement.name.lower().replace("_", " ")} | {100 * len(values) / count:.1f}% | {mean(values):.1f} |' if count and values else f'| {achievement.name.lower().replace("_", " ")} | {"0.0%" if count else "—"} | — |')
    usage = Counter()
    for req in requests:
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens',
                    'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'):
            usage[key] += req.get('usage', {}).get(key, 0) or 0
    cost = sum(req.get('cost_usd', 0) for req in requests)
    lines += ['', '## API usage', '', 'Includes reported usage from incomplete games and prior failed attempts. Costs use peak rates; requests without reported usage cannot be counted.', '', '| Metric | Total |', '| --- | ---: |', f'| Requests with usage | {sum("usage" in r for r in requests)} |']
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'):
        lines.append(f'| {key.replace("_", " ")} | {usage[key]:,} |')
    lines += [f'| Estimated cost | ${cost:.6f} |', '', f'Incomplete seeds: {", ".join(map(str, failures)) or "none"}.', '', 'Logs and per-game output are in `deepseek-play/runs/evaluation-no-near-10/`. Run from the repository root: `uv run --project deepseek-play python deepseek-play/evaluate.py`.', '']
    baseline = ROOT / 'EVALUATION_WITH_NEAR.md'
    if baseline.exists():
        old = baseline.read_text().splitlines()
        def rows(source, heading):
            section = '\n'.join(source).split(heading, 1)[1].split('\n## ', 1)[0]
            return {parts[1].strip(): parts[2].strip() for line in section.splitlines() if line.startswith('|') and len(parts := line.split('|')) > 3 and parts[1].strip() not in ('Metric', 'Achievement', '---')}
        lines += ['## Comparison with nearby-object summary', '', 'Same seeds and stopping rules; the earlier run completed 9 games. API totals include incomplete games and failed attempts.', '', '| Metric | With NEAR | Without NEAR |', '| --- | ---: | ---: |']
        for heading in ('| Metric | Result |', '## Achievements', '## API usage'):
            before, after = rows(old, heading), rows(lines, heading)
            lines.extend(f'| {key} | {value} | {after[key]} |' for key, value in before.items() if key in after)
        lines.append('')
    REPORT.write_text('\n'.join(lines))
    print(f'Report: {REPORT}', flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'Logs: {OUT}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for seed, status in pool.map(run, SEEDS):
            print(f'Seed {seed}: exit {status}', flush=True)
    report()


if __name__ == '__main__':
    main()
