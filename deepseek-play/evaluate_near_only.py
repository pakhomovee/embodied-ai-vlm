"""Evaluate observations containing nearby objects instead of a map."""
import concurrent.futures
import subprocess
import sys
from pathlib import Path

import evaluate
import play
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType, DIRECTIONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs' / 'evaluation-near-only-10'
REPORT = ROOT / 'EVALUATION_NEAR_ONLY.md'


def observation(state):
    terrain = np.asarray(state.map)
    row, col = map(int, state.player_position)
    objects = {}
    for dr in range(-3, 4):
        for dc in range(-4, 5):
            y, x = row + dr, col + dc
            symbol = play.SYMBOLS.get(BlockType(int(terrain[y, x])).name, '??') if 0 <= y < terrain.shape[0] and 0 <= x < terrain.shape[1] else '??'
            if (dr or dc) and symbol not in ('gr', 'pa', 'sa', '??'):
                objects.setdefault(symbol, []).append((dr, dc))
    for attr, symbol in (('cows', 'ox'), ('zombies', 'zb'), ('skeletons', 'sk'), ('arrows', 'ar')):
        mobs = getattr(state, attr)
        for pos, active in zip(np.asarray(mobs.position), np.asarray(mobs.mask)):
            dr, dc = int(pos[0]) - row, int(pos[1]) - col
            if active and -3 <= dr <= 3 and -4 <= dc <= 4:
                objects.setdefault(symbol, []).append((dr, dc))
    nearest = []
    for symbol, positions in objects.items():
        dr, dc = min(positions, key=lambda p: abs(p[0]) + abs(p[1]))
        location = ' '.join(([f'{abs(dr)} {"down" if dr > 0 else "up"}'] if dr else []) + ([f'{abs(dc)} {"right" if dc > 0 else "left"}'] if dc else []))
        nearest.append((abs(dr) + abs(dc), f'{play.NAMES.get(symbol, symbol)} {location}'))
    direction = int(state.player_direction)
    dy, dx = map(int, np.asarray(DIRECTIONS[direction]))
    y, x = row + dy, col + dx
    target = play.SYMBOLS.get(BlockType(int(terrain[y, x])).name, '??') if 0 <= y < terrain.shape[0] and 0 <= x < terrain.shape[1] else '??'
    for attr, symbol in (('cows', 'ox'), ('zombies', 'zb'), ('skeletons', 'sk'), ('arrows', 'ar')):
        mobs = getattr(state, attr)
        if any(active and tuple(pos) == (y, x) for pos, active in zip(np.asarray(mobs.position), np.asarray(mobs.mask))):
            target = symbol
    import dataclasses
    inv = ', '.join(f'{f.name} {int(getattr(state.inventory, f.name))}' for f in dataclasses.fields(state.inventory) if int(getattr(state.inventory, f.name))) or 'empty'
    stats = ', '.join(f'{name} {int(getattr(state, "player_" + name))}' for name in ('health', 'food', 'drink', 'energy'))
    return f'FACING DIRECTION: {Action(direction).name.lower()}\nNEAR: ' + (' | '.join(x[1] for x in sorted(nearest)) or 'none') + f'\nFACING: {play.NAMES.get(target, "unknown")}\nSTATS: {stats} | INV: {inv}'


def system_prompt():
    prompt = (play.PROMPTS / 'system.txt').read_text()
    start = prompt.index('## View')
    end = prompt.index('## Actions', start)
    prompt = prompt[:start] + ('## View\nYou receive a NEAR list of the closest visible object of each type within a 9 by 7 area, with offsets from your position. It is not a map: other objects and terrain can be omitted. FACING describes the adjacent target.\n\n') + prompt[end:]
    return prompt.replace('check the destination in the grid', 'check the nearby-object list and facing target; when the destination is uncertain, avoid moving toward lava')


def run(seed):
    log = OUT / f'seed-{seed}.jsonl'
    if log.exists() and any(__import__('json').loads(line).get('summary') for line in log.read_text().splitlines()):
        return seed, 0
    code = (f'import play, evaluate_near_only as variant; from pathlib import Path; play.SEED={seed}; '
            f'play.LOG=Path({str(log)!r}); play.MAX_STEPS=300; play.STOP_ON_DIAMOND=True; '
            'play.observation=variant.observation; '
            'play.SYSTEM_PROMPT_OVERRIDE=variant.system_prompt(); '
            'play.main(resume=True)')
    with (OUT / f'seed-{seed}.out').open('a') as output:
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    return seed, result.returncode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'Logs: {OUT}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=evaluate.WORKERS) as pool:
        for seed, status in pool.map(run, evaluate.SEEDS):
            print(f'Seed {seed}: exit {status}', flush=True)
    evaluate.OUT, evaluate.REPORT = OUT, REPORT
    evaluate.report()
    main_report = ROOT / 'EVALUATION.md'
    original = main_report.read_text()
    variant = REPORT.read_text()
    def rows(text, heading):
        section = text.split(heading, 1)[1].split('\n## ', 1)[0]
        return {parts[1].strip(): parts[2].strip() for line in section.splitlines() if line.startswith('|') and len(parts := line.split('|')) > 3 and parts[1].strip() not in ('Metric', 'Achievement', '---')}
    marker = '\n## Comparison of all observation variants\n'
    original = original.split(marker)[0]
    baseline = (ROOT / 'EVALUATION_WITH_NEAR.md').read_text()
    lines = [marker, 'Same seeds and stopping rules. The near-only run uses the newer one-goal planning and lava instructions, so results also reflect prompt changes. API totals include incomplete games and failed attempts.', '', '| Metric | Map + NEAR (9 games) | Map only | NEAR only |', '| --- | ---: | ---: | ---: |']
    for heading in ('| Metric | Result |', '## Achievements', '## API usage'):
        a, b, c = rows(baseline, heading), rows(original, heading), rows(variant, heading)
        lines.extend(f'| {key} | {value} | {b.get(key, "—")} | {c.get(key, "—")} |' for key, value in a.items())
    main_report.write_text(original.rstrip() + '\n' + '\n'.join(lines) + '\n')
    print(f'Comparison: {main_report}', flush=True)


if __name__ == '__main__':
    main()
