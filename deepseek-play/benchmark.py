"""Run 30 independent DeepSeek episodes. Edit constants to configure."""
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(10000, 10030)
WORKERS = 5
OUT = ROOT / 'runs' / 'benchmark-30'


def run(seed):
    log = OUT / f'seed-{seed}.jsonl'
    if log.exists():
        records = [json.loads(line) for line in log.read_text().splitlines()]
        if records and records[-1].get('summary'):
            return seed, 'already completed'
    code = ('import play; from pathlib import Path; '
            f'play.SEED={seed}; play.LOG=Path({str(log)!r}); play.main(resume=True)')
    with (OUT / f'seed-{seed}.out').open('a') as output:
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    return seed, f'exit {result.returncode}'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for seed, status in pool.map(run, SEEDS):
            print(seed, status, flush=True)


if __name__ == '__main__':
    main()
