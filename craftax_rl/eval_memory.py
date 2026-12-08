"""Matched-seed, frozen-engine comparison of bounded memory versus no memory.

Run in the harness environment against a dedicated engine with fixed weights.
Only each lane's FIRST episode (at most --steps actions) is scored; later resets
inside the collector are excluded. This avoids comparing different seed sets.
"""
import argparse
import asyncio
import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace


def score_episode(directory):
    rows = [json.loads(s) for s in (directory / 'steps.jsonl').read_text().splitlines() if s.strip()]
    meta = json.loads((directory / 'meta.json').read_text())
    worst = streak = 0
    previous = None
    for r in rows:
        key = (r['action'], r['result'])
        ineffective = r['reward'] <= 0 and not r['new_achievements']
        streak = streak + 1 if ineffective and key == previous else int(ineffective)
        previous = key if ineffective else None
        worst = max(worst, streak)
    unlocked = set(meta['achievements'])
    return dict(seed=meta['seed'], steps=len(rows), achievements=len(unlocked),
                achievement_names=sorted(unlocked),
                wood_pickaxe=int('MAKE_WOOD_PICKAXE' in unlocked),
                stone_pickaxe=int('MAKE_STONE_PICKAXE' in unlocked),
                wood_sword=int('MAKE_WOOD_SWORD' in unlocked),
                stone_sword=int('MAKE_STONE_SWORD' in unlocked),
                survived_budget=int(meta['end_reason'] == 'training_complete'),
                env_return=meta['episode_return'], invalid_fraction=sum(not r['valid'] for r in rows)/max(1,len(rows)),
                longest_repeated_no_reward=worst, end_reason=meta['end_reason'])


def compare(off, on, draws=5000):
    a = {r['seed']: r for r in off}; b = {r['seed']: r for r in on}
    if not a or a.keys() != b.keys():
        raise ValueError('comparison requires identical nonempty seed sets')
    rng = random.Random(0)
    result = {}
    keys = ['achievements', 'env_return', 'invalid_fraction', 'longest_repeated_no_reward']
    keys += [k for k in ('wood_pickaxe', 'stone_pickaxe', 'wood_sword', 'stone_sword', 'steps', 'survived_budget')
             if all(k in r for r in off+on)]
    for key in keys:
        differences = [b[s][key]-a[s][key] for s in sorted(a)]
        samples = sorted(sum(rng.choices(differences, k=len(differences)))/len(differences) for _ in range(draws))
        result[key] = dict(off_mean=sum(r[key] for r in off)/len(off), on_mean=sum(r[key] for r in on)/len(on),
                           paired_difference=sum(differences)/len(differences),
                           bootstrap_95=[samples[int(.025*draws)], samples[min(draws-1,int(.975*draws))]])
    return result


async def run(args):
    import httpx
    from .block_rollout import run as collect
    root = Path(args.directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    async with httpx.AsyncClient(timeout=30) as http:
        async def status():
            r = await http.get(args.endpoint.rstrip('/')+'/stats');r.raise_for_status();return r.json()
        start = await status()
        if start['sessions'] or start.get('waiting',0):
            raise ValueError('use a dedicated idle engine, not the training engine')
        scores = {}
        for mode, history in [('off',0),('on',args.history_turns)]:
            directory = root/mode; directory.mkdir()
            (directory/'command-000000.json').write_text(json.dumps(dict(version=start['version'])))
            await collect(SimpleNamespace(directory=str(directory), endpoint=args.endpoint, seed=args.seed,
                envs=args.seeds, horizon=args.steps, updates=1, reply_tokens=96,
                history_turns=history, history_chars=args.history_chars))
            end = await status()
            if end['version'] != start['version']:
                raise ValueError('engine weights changed during evaluation; results invalid')
            scores[mode] = [score_episode(directory/f'episode-000000-lane-{i:03d}') for i in range(args.seeds)]
            (directory/'scores.json').write_text(json.dumps(scores[mode],indent=2))
            if not args.keep_records:
                shutil.rmtree(directory/'block-000000')
        result = dict(config=vars(args), version=start['version'], scores=scores,
                      comparison=compare(scores['off'],scores['on']),
                      caveat='Stochastic samples; paired world seeds, not identical decoding RNG. Repetition is a no-reward proxy, not proof an action is useless.')
        (root/'comparison.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result['comparison'],indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',required=True)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--seed',type=int,default=5000)
    p.add_argument('--seeds',type=int,default=16)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--history-turns',type=int,default=8)
    p.add_argument('--history-chars',type=int,default=16000)
    p.add_argument('--keep-records',action='store_true')
    args=p.parse_args()
    if min(args.seeds,args.steps,args.history_turns)<1: p.error('counts must be positive')
    asyncio.run(run(args))


if __name__=='__main__': main()
