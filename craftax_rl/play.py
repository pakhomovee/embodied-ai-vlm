"""Play Craftax episodes concurrently against an OpenAI-compatible model endpoint.

python -m craftax_rl.play --model internvl3_5-8b --profile internvl3_5 --seeds 0-3 --rollouts 1 --run internvl8b-test
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from .agent import ModelClient, play_episode
from .env import Craftax
from .models import PROFILES


def seed_list(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


async def main(args):
    profile = PROFILES[args.profile]
    if args.max_tokens:
        profile = type(profile)(**{**vars(profile), "max_tokens": args.max_tokens})
    craftax = Craftax(profile.tile_pixels)
    craftax.warmup()
    client = ModelClient(args.endpoint, args.model, profile)
    run_dir = Path(args.out) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(dict(vars(args), started=time.time()), indent=2))
    limit = asyncio.Semaphore(args.concurrency)

    async def one(seed, rollout):
        async with limit:
            return await play_episode(client, craftax, seed, run_dir / f"s{seed}-r{rollout}",
                                      rollout=rollout, max_steps=args.max_steps)

    jobs = [one(seed, r) for seed in seed_list(args.seeds) for r in range(args.rollouts)]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    await client.close()
    for result in results:
        if isinstance(result, BaseException):
            print("episode failed:", repr(result)[:300])
        else:
            print(f"seed {result['seed']} rollout {result['rollout']}: {result['steps']} steps, "
                  f"return {result['episode_return']:.2f}, {len(result['achievements'])} achievements, {result['end_reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    parser.add_argument("--seeds", default="0", help="e.g. 0-7 or 1,5,9")
    parser.add_argument("--rollouts", type=int, default=1, help="episodes per seed (a GRPO group)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-tokens", type=int, help="override the profile's per-turn budget")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", default="runs")
    asyncio.run(main(parser.parse_args()))
