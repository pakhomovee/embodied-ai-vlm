"""Index witnessed successes, backtest progress cutoffs, or summarize the curriculum."""
import argparse
import asyncio
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl import curriculum


async def evaluate(args):
    """Fixed fresh seeds outside the rollout seed range. Never publish training blocks."""
    import shutil
    import tempfile
    from craftax_rl.agent import ModelClient, play_episode
    from craftax_rl.env import Craftax
    from craftax_rl.models import PROFILES
    from craftax_rl.rollout_stream import engine_version

    out = Path(tempfile.mkdtemp(prefix="scene-eval-", dir=args.run.parent))
    rules = args.run / "reward_rules.py"
    if rules.exists():
        shutil.copyfile(rules, out / rules.name)
    profile = PROFILES["qwen3_vl_engine"]
    game = Craftax(profile.tile_pixels)
    client = ModelClient(args.endpoint, "qwen3-vl-8b-engine", profile, timeout=3600)
    cfg = curriculum.config_for(args.run) or curriculum.DEFAULTS
    try:
        for i in range(args.seeds):
            seed = 2**31 + i
            version = await engine_version(client.http,args.endpoint)
            folder = out/f"eval-{i:04d}"
            meta = await play_episode(client,game,seed,folder,meta={"eval_version_start":version},curriculum_config=cfg)
            end_version = await engine_version(client.http,args.endpoint)
            print(json.dumps(dict(path=str(folder), seed=seed, start_version=version, end_version=end_version,
                                  stable=version is not None and version==end_version,
                                  crafted="MAKE_WOOD_PICKAXE" in meta["achievements"], steps=meta["steps"])),flush=True)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("command", choices=["index", "discover", "audit", "report", "eval"])
    parser.add_argument("--endpoint", default="http://127.0.0.1:8100/v1", help="engine serving the evaluation checkpoint")
    parser.add_argument("--seeds",type=int,default=10)
    args = parser.parse_args()
    if args.command == "eval":
        asyncio.run(evaluate(args))
        return
    if args.command in ("audit","discover"):
        from craftax_rl.env import Craftax
        game = Craftax()
    totals = collections.Counter()
    targets = collections.Counter()
    examples = {}
    groups = collections.defaultdict(collections.Counter)
    for folder in sorted(args.run.glob("g[0-9]*")):
        if not (folder / "steps.jsonl").is_file() or not (folder / "meta.json").is_file():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        rows = curriculum.read_rows(folder)
        if args.command == "report":
            scene = meta.get("scene")
            ordinary_group = "curriculum_fresh" if meta.get("curriculum_enabled") else "prior_fresh"
            group = groups[scene["target"] if scene else ordinary_group]
            group["starts"] += 1
            group["turns"] += len(rows)
            group["finished"] += meta["status"] == "finished"
            if scene:
                group["success"] += any(scene["target"] in r["new_achievements"] for r in rows)
            else:
                crafted = any("MAKE_WOOD_PICKAXE" in r["new_achievements"] for r in rows)
                group["pickaxes"] += crafted
                if meta.get("end_reason") in {"died", "time_limit", "no_progress_40"}:
                    group["completed_fresh"] += 1
                    group["completed_pickaxes"] += crafted
                    group["completed_craftable"] += crafted or any(r.get("pickaxe_eligible", False) for r in rows)
            continue
        if meta.get("scene"):
            continue
        if args.command in ("index","discover"):
            # Never include an uncommitted tail of a live source as a witness.
            if meta["status"] == "running" and not (folder / "rollout.pt").exists():
                info = []
                for sub in ("done", "ready"):
                    for path in (args.run / "blocks" / sub).glob(folder.name+"-b*.json"):
                        try:
                            info.append(json.loads(path.read_text()))
                        except FileNotFoundError:
                            pass
                end = max((b["from_round"]+b["rounds"] for b in info), default=0)
                rows = rows[:end]
            if args.command == "discover":
                key, state = game.reset(meta["seed"])
                known = set()
                for r in rows:
                    r["near_achievements"] = curriculum.discover(game,key,state,known,r["action"],r["new_achievements"])
                    key,state,_,_ = game.step(key,state,r["action"])
            curriculum.index_game(folder, rows, meta)
        else:
            key, state = game.reset(meta["seed"])
            monitors = {size:curriculum.Progress(state, size) for size in (1, 2, 4, 8)}
            for i, row in enumerate(rows):
                key, state, _, _ = game.step(key, state, row["action"])
                for size, monitor in list(monitors.items()):
                    if monitor.advance(state, row["new_achievements"]):
                        c = groups[size]
                        c["cut"] += 1
                        c["later_turns"] += len(rows)-i-1
                        c["later_unlock"] += any(r["new_achievements"] for r in rows[i+1:])
                        c["later_pickaxe"] += any("MAKE_WOOD_PICKAXE" in r["new_achievements"] for r in rows[i+1:])
                        if folder.name == "g000162":
                            examples[size] = i
                        del monitors[size]
                if not monitors:
                    break
        totals["source_games"] += 1
    for p in (args.run / "scene_archive").glob("g*.json"):
        entry = json.loads(p.read_text())
        if not entry["held_out"]:
            targets.update({a for _,a in entry["unlocks"]} | {a for _,a,_ in entry.get("near",[])})
    for group in groups.values():
        if group.get("completed_fresh"):
            group["pickaxes_per_100_completed"] = 100 * group["completed_pickaxes"] / group["completed_fresh"]
        if group.get("completed_craftable"):
            group["fraction_crafting_when_eligible"] = group["completed_pickaxes"] / group["completed_craftable"]
    print(json.dumps(dict(totals=totals, targets=targets, groups=groups, game162_cut_at=examples), indent=2))


if __name__ == "__main__":
    main()
