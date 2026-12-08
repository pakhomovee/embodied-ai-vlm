"""Evaluate one fixed policy on held-out maps, with the training memory settings."""
import argparse
import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from .eval_memory import score_episode


async def run(args):
    import httpx
    from .block_rollout import run as collect
    root=Path(args.directory).resolve()
    async with httpx.AsyncClient(timeout=30) as http:
        async def verify():
            response=await http.get(args.endpoint.rstrip('/')+'/stats'); response.raise_for_status()
            state=response.json()
            if state['version'] != args.version or state['sessions'] or state.get('waiting',0):
                raise ValueError('requires idle dedicated engine at the requested fixed version')
        await verify()
        root.mkdir(parents=True,exist_ok=False)
        (root/'command-000000.json').write_text(json.dumps(dict(version=args.version)))
        await collect(SimpleNamespace(directory=str(root),endpoint=args.endpoint,seed=args.seed,
            envs=args.seeds,horizon=args.steps,updates=1,reply_tokens=96,
            history_turns=args.history_turns,history_chars=args.history_chars))
        await verify()
        scores=[score_episode(root/f'episode-000000-lane-{i:03d}') for i in range(args.seeds)]
        result=dict(config=vars(args),scores=scores,
                    note='First episode per lane only; fixed world seeds and step budget, stochastic decoding.')
        (root/'evaluation.json').write_text(json.dumps(result,indent=2))
        if not args.keep_records: shutil.rmtree(root/'block-000000')
        print(json.dumps(scores,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',required=True)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--version',type=int,required=True)
    p.add_argument('--seed',type=int,default=5000)
    p.add_argument('--seeds',type=int,default=16)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--history-turns',type=int,default=8)
    p.add_argument('--history-chars',type=int,default=16000)
    p.add_argument('--keep-records',action='store_true')
    args=p.parse_args()
    if min(args.seeds,args.steps)<1 or args.history_turns<0: p.error('invalid counts')
    asyncio.run(run(args))


if __name__=='__main__': main()
