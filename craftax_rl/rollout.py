"""Rollout manager for RL: keeps every engine busy with GRPO groups and hands finished groups to the trainer.

A group is `group_size` games from the same world seed. Episodes are written to runs/<run>/g<group>-r<i>/ (the
viewer shows them live); the engine writes each one's token record to rollout.pt when its session closes. When all
games of a group are done, runs/<run>/groups/ready/g<group>.json appears. New groups are started only while fewer
than `max_ready` groups are waiting for the trainer, which bounds how stale the training data gets.

python -m craftax_rl.rollout --run rl-001 --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx

from .agent import ModelClient, play_episode
from .env import Craftax
from .models import PROFILES
from .records import wait_for_records
from .scheduling import can_start_group


async def engine_version(http, endpoint):
    try:
        r = await http.get(endpoint.rstrip("/") + "/models", timeout=10)
        return int(r.json()["data"][0].get("version", 0))
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        return None


async def main(args):
    profile = PROFILES[args.profile]
    craftax = Craftax(profile.tile_pixels)
    craftax.warmup()
    endpoints = args.endpoints.split(",")
    clients = [ModelClient(e, args.model, profile, timeout=3600) for e in endpoints]
    load = [0] * len(endpoints)
    run_dir = Path(args.out) / args.run
    ready_dir = run_dir / "groups" / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    state_file = run_dir / "groups" / "rollout_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"next_group": 0}
    rng = random.Random(args.seed + state["next_group"])
    capacity = args.games_per_engine * len(endpoints)
    http = httpx.AsyncClient()
    version = {"v": await engine_version(http, endpoints[0]) or 0}
    active = set()
    reserved_games = 0

    async def track_version():
        while True:
            v = await engine_version(http, endpoints[0])
            if v is not None:
                version["v"] = v
            await asyncio.sleep(5)

    async def episode(gid, seed, i, v0):
        nonlocal reserved_games
        e = min(range(len(endpoints)), key=lambda k: load[k])
        load[e] += 1
        directory = run_dir / f"g{gid:06d}-r{i}"
        try:
            return await play_episode(clients[e], craftax, seed, directory, rollout=i, max_steps=args.max_steps,
                                      invalid_loop_limit=args.invalid_loop_limit,
                                      meta=dict(group=gid, version_start=v0, endpoint=endpoints[e]))
        finally:
            load[e] -= 1
            reserved_games -= 1

    async def group(gid):
        seed = rng.randrange(2 ** 31)
        v0 = version["v"]
        results = await asyncio.gather(*(episode(gid, seed, i, v0) for i in range(args.group_size)),
                                       return_exceptions=True)
        failed = [r for r in results if isinstance(r, BaseException)]
        dirs = [str(run_dir / f"g{gid:06d}-r{i}") for i in range(args.group_size)]
        if failed:
            print(f"group {gid}: {len(failed)} episodes failed ({failed[0]!r:.200}); discarded", flush=True)
            (run_dir / "groups" / "failed").mkdir(exist_ok=True)
            (run_dir / "groups" / "failed" / f"g{gid:06d}.json").write_text(json.dumps({"group": gid, "dirs": dirs}))
            return
        missing = await wait_for_records(dirs)
        if missing:
            failed_dir = run_dir / "groups" / "failed"
            failed_dir.mkdir(exist_ok=True)
            (failed_dir / f"g{gid:06d}.json").write_text(json.dumps(
                dict(group=gid, dirs=dirs, reason="missing_rollout_records", missing=missing)))
            print(f"group {gid}: missing {len(missing)} engine records; not scheduled", flush=True)
            return
        info = dict(group=gid, seed=seed, version_start=v0, finished=time.time(), dirs=dirs,
                    returns=[r["rl_return"] for r in results], env_returns=[r["episode_return"] for r in results],
                    steps=[r["steps"] for r in results])
        tmp = ready_dir / f"g{gid:06d}.tmp"
        tmp.write_text(json.dumps(info))
        tmp.replace(ready_dir / f"g{gid:06d}.json")
        print(f"group {gid} (seed {seed}, v{v0}) done: returns {[round(x, 2) for x in info['returns']]}, "
              f"steps {info['steps']}", flush=True)

    asyncio.create_task(track_version())
    print(f"rollout: {len(endpoints)} engines, up to {capacity} games, groups of {args.group_size}", flush=True)
    while True:
        active = {t for t in active if not t.done()}
        waiting = len(list(ready_dir.glob("g*.json")))
        if can_start_group(reserved_games, capacity, args.group_size, waiting, args.max_ready):
            gid = state["next_group"]
            state["next_group"] += 1
            state_file.write_text(json.dumps(state))
            # Reserve synchronously before scheduling children; release each game
            # as it finishes, even if its group is waiting for a straggler/record.
            reserved_games += args.group_size
            active.add(asyncio.create_task(group(gid)))
            await asyncio.sleep(0.05)
            continue
        await asyncio.sleep(1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--invalid-loop-limit", type=int, default=0, help="terminal cutoff for identical invalid replies; 0 disables")
    parser.add_argument("--endpoints", required=True, help="comma-separated engine URLs (…/v1)")
    parser.add_argument("--model", default="qwen3.5-0.8b-engine")
    parser.add_argument("--profile", default="qwen3_5_engine")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--games-per-engine", type=int, default=48)
    parser.add_argument("--max-ready", type=int, default=16, help="pause new groups while this many await training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="cut episodes short (smoke tests only)")
    parser.add_argument("--out", default="runs")
    asyncio.run(main(parser.parse_args()))
