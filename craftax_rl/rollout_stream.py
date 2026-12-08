"""Streaming rollout manager (shareddoc.md section 6): `slots` live games, each handed to the trainer in blocks.

Every `block_rounds` rounds of a game (and at its end) the engine saves that block's record (engine._record from the
block's first round) to runs/<run>/blocks/data/<game>-b<k>.pt, and runs/<run>/blocks/ready/<game>-b<k>.json appears with
the block's per-round rewards (by part). The trainer moves consumed JSONs to blocks/done/. A game pauses while more
than `lead` of its blocks wait for the trainer, so the games advance in near lockstep. When a game ends, a new game
(new seed) starts in its slot. Episodes are written to runs/<run>/<game>/ as usual (the viewer shows them live).

python -m craftax_rl.rollout_stream --run vl-001 --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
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
from .reward_rules import PARTS
from . import curriculum


class Orphaned(Exception):
    """The trainer moved one of this game's blocks to blocks/orphan/ (it lost the game's carry), so the rest of the
    game cannot be trained."""


def annotate_every(run_dir, gid):
    """Whether game `gid` gets the DeepSeek thinking reward: runs/<run>/annotate.json {"every": N} marks every N-th
    new game (re-read for each game, so it can be switched on or off while the run continues)."""
    try:
        every = int(json.loads((run_dir / "annotate.json").read_text()).get("every", 0))
    except (OSError, ValueError, AttributeError):
        return False
    return every > 0 and gid % every == 0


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
    run_dir = Path(args.out).resolve() / args.run
    blocks = run_dir / "blocks"
    for sub in ("ready", "done", "data"):
        (blocks / sub).mkdir(parents=True, exist_ok=True)
    state_file = blocks / "rollout_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"next_game": 0}
    # A previous producer may have exited after publishing a prefix of a scene.
    # Close its observed trajectory so the scorer can release those complete blocks.
    partial = {}
    for path in (blocks / "ready").glob("g*-b*.json"):
        try:
            info = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if info.get("scene"):
            partial.setdefault(info["gid"], []).append(info)
    for old_gid, infos in partial.items():
        end_file = blocks/"ready"/f"{old_gid}-end.json"
        if not any(i.get("last") for i in infos) and not end_file.exists():
            curriculum.write_json(end_file, dict(gid=old_gid, end=True, blocks=max(i["block"] for i in infos)+1))
    rng = random.Random(args.seed + state["next_game"])
    http = httpx.AsyncClient(timeout=600)

    pilot = (run_dir / "pickaxe-prefill.enabled").is_file()
    if pilot:
        for endpoint in endpoints:
            response = await http.get(endpoint.rstrip("/") + "/models")
            response.raise_for_status()
            if not response.json()["data"][0].get("pickaxe_prefill"):
                raise RuntimeError(f"pickaxe prefill unavailable at {endpoint}")

    scene_checked = False
    scene_lock = asyncio.Lock()

    async def verify_services():
        nonlocal scene_checked
        async with scene_lock:
            if scene_checked:
                return
            for name in ("reward_stage", "train_vl"):
                for _ in range(120):
                    if curriculum.service_ready(run_dir, name):
                        break
                    await asyncio.sleep(1)
                else:
                    raise RuntimeError(f"curriculum requires the updated {name} service")
            await verify_engines()
            scene_checked = True

    async def verify_engines():
        for endpoint in endpoints:
            r = await http.get(endpoint.rstrip("/") + "/models")
            r.raise_for_status()
            if not r.json()["data"][0].get("scene_history"):
                raise RuntimeError(f"curriculum requires the scene-history engine at {endpoint}")

    def waiting(game):
        return len(list((blocks / "ready").glob(f"{game}-b*.json")))

    def check_orphaned(game):
        if any((blocks / "orphan").glob(f"{game}-b*.json")):
            raise Orphaned(f"{game}: the trainer no longer has this game's carry")

    async def play(slot):
        endpoint = slot % len(endpoints)
        while True:
            cfg = curriculum.config_for(run_dir)
            if cfg and not scene_checked:
                await verify_services()
            gid = state["next_game"]
            state["next_game"] += 1
            curriculum.write_json(state_file, state)
            game = f"g{gid:06d}"
            annotate = annotate_every(run_dir, gid)
            directory = run_dir / game
            session = str(directory.resolve())
            scene = curriculum.choose(run_dir, rng, cfg) if cfg else None
            seed = scene["seed"] if scene else rng.randrange(2 ** 31)
            rows, sent = [], {"rounds": 0, "blocks": 0, "final": False}
            v0 = await engine_version(http, endpoints[endpoint])

            async def on_round(row, last, game=game, session=session, rows=rows, sent=sent, seed=seed, annotate=annotate):
                rows.append(row)
                check_orphaned(game)
                if len(rows) - sent["rounds"] < args.block_rounds and not last:
                    return
                k = sent["blocks"]
                data = blocks / "data" / f"{game}-b{k:05d}.pt"
                r = await http.post(endpoints[endpoint].rstrip("/") + "/sessions/record",
                                    json={"user": session, "from_round": sent["rounds"] + row.get("history_rounds", 0), "path": str(data),
                                          "meta": {"gid": game, "block": k}})
                r.raise_for_status()
                part = rows[sent["rounds"]:]
                info = dict(gid=game, block=k, slot=slot, seed=seed, from_round=sent["rounds"], rounds=len(part),
                            last=bool(last), path=str(data), endpoint=endpoints[endpoint], time=time.time(),
                            rewards=[x["rl_reward"] for x in part],
                            parts={k: [x.get("parts", x).get(k, 0.0) for x in part]
                                   for k in dict.fromkeys([*PARTS, *(k for x in part for k in x.get("parts", {}))])},
                            reward_rules=[x.get("reward_rules") for x in part],
                            actions=[x["action"] for x in part], valid=[x["valid"] for x in part],
                            no_effect=[x.get("no_effect", False) for x in part],
                            forced=[x["budget_forced"] for x in part],
                            achievements=[x["new_achievements"] for x in part],
                            annotate=annotate)
                if scene:
                    info.update(scene=scene, model_from_round=sent["rounds"]+row["history_rounds"])
                tmp = blocks / "ready" / f"{game}-b{k:05d}.tmp"
                tmp.write_text(json.dumps(info))
                tmp.replace(blocks / "ready" / f"{game}-b{k:05d}.json")
                sent["rounds"], sent["blocks"], sent["final"] = len(rows), k + 1, bool(last)
                if cfg and not scene and any(x["new_achievements"] or x.get("near_achievements") for x in part):
                    curriculum.index_game(directory, rows, dict(seed=seed))
                while not scene and not last and waiting(game) > args.lead:
                    check_orphaned(game)
                    await asyncio.sleep(0.5)

            try:
                meta = await play_episode(clients[endpoint], craftax, seed, directory, max_steps=args.max_steps,
                                          meta=dict(game=game, scene=scene, curriculum_enabled=cfg is not None, slot=slot, version_start=v0, endpoint=endpoints[endpoint],
                                                    annotate=annotate, pickaxe_pilot=pilot,
                                                    pickaxe_assisted_game=not scene and pilot and gid % 2 == 0),
                                          on_round=on_round, assist_pickaxe=not scene and pilot and gid % 2 == 0,
                                          curriculum_config=cfg)
                if cfg and not scene:
                    curriculum.index_game(directory, rows, meta)
                if scene and sent["final"]:
                    curriculum.write_json(run_dir / "scene_outcomes" / (game+".json"),
                                          dict(target=scene["target"], success=scene["target"] in meta["achievements"],
                                               steps=meta["steps"], source=scene["source"], version=v0))
                    # Bound outstanding training data per slot, after the branch has closed.
                    while waiting(game):
                        check_orphaned(game)
                        await asyncio.sleep(0.5)
                print(f"slot {slot}: {game} ended ({meta['end_reason']}) after {meta['steps']} rounds, "
                      f"return {meta['rl_return']:.2f} (env {meta['episode_return']:.2f}), "
                      f"{len(meta['achievements'])} achievements", flush=True)
            except Orphaned:
                print(f"slot {slot}: {game} stopped after {len(rows)} rounds: the trainer lost its earlier blocks "
                      f"(trainer restart); starting a new game", flush=True)
            except Exception as exc:  # noqa: BLE001 - the game is lost; its trained blocks stay trained
                print(f"slot {slot}: {game} failed: {exc!r:.300}", flush=True)
            if not sent["final"]:
                # Stopped without a final block (error, max_steps): the trainer drops the game's carry at this marker.
                curriculum.write_json(blocks / "ready" / f"{game}-end.json",
                                      dict(gid=game, end=True, blocks=sent["blocks"]))

    print(f"rollout: {len(endpoints)} engines, {args.slots} game slots, blocks of {args.block_rounds} rounds, "
          f"lead {args.lead}", flush=True)
    await asyncio.gather(*(play(slot) for slot in range(args.slots)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--endpoints", required=True, help="comma-separated engine URLs (…/v1)")
    parser.add_argument("--model", default="qwen3-vl-8b-engine")
    parser.add_argument("--profile", default="qwen3_vl_engine")
    parser.add_argument("--slots", type=int, default=24, help="live games (each holds a carry in the trainer's RAM)")
    parser.add_argument("--block-rounds", type=int, default=4)
    parser.add_argument("--lead", type=int, default=1, help="pause a game while more of its blocks wait for training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="cut episodes short (smoke tests only)")
    parser.add_argument("--out", default="runs")
    asyncio.run(main(parser.parse_args()))
