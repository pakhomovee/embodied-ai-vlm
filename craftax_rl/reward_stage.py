"""Reward stage: scores every block of a streaming run, between the rollout and the trainer.

For each block in blocks/ready/ (once DeepSeek annotation is done, for annotated blocks) it replays the game from its
seed and recorded actions to get the exact states, computes the built-in parts (the game's profile in meta.json), adds
the DeepSeek "thinking" part, applies the reward rules (craftax_rl.reward_rules) and writes blocks/scored/<block>.json
    {"rewards": [...], "parts": {...}, "reward_rules": [...], "input": {"annotate", "thinking_done"}, "error": ...}
The trainer (--require-scored) trains a block only once it has a scored file made from the block's current input,
and uses those rewards. The rollout, the reward stage and the trainer only share these files.

Which rules: a block's own `rules_file` (blocks queued by scripts/queue_replay.py, to train old trajectories with a
chosen reward); else, per round, the version recorded when that round was played (the rules in effect then); else
the built-in parts. So a rules change applies to rounds played after it, as the play-time reward line already shows.
Rules see the "thinking" part here (it does not exist yet at play time).

If the replay does not reproduce a recorded round (inventory, stats or Craftax reward), or the scoring fails, the
block keeps the rewards recorded at play time and the scored file says why.

python -m craftax_rl.reward_stage --run vl-001
"""
import argparse
import json
import math
import time
import traceback
from pathlib import Path

from . import env as game
from . import reward_rules, curriculum
from .env import Craftax


class NotReady(Exception):
    pass


class Replayer:
    """Exact Craftax states of recorded games (seed + actions), continued from the last replayed round."""

    def __init__(self):
        self.craftax = Craftax()
        self.games = {}   # game dir -> (rounds replayed, key, state)

    def rounds(self, game_dir, seed, rows, r0, r1):
        n, key, state = self.games.get(game_dir, (None, None, None))
        if n is None or n > r0:
            meta = json.loads((game_dir / "meta.json").read_text())
            (key, state), n = curriculum.restore(self.craftax, seed, meta.get("prefix_actions", [])), 0
        out = []
        for r in range(n, r1):
            before = state
            key, state, reward, _ = self.craftax.step(key, state, rows[r]["action"])
            if r >= r0:
                out.append((before, state, float(reward)))
        self.games[game_dir] = (r1, key, state)
        return out

    def forget(self, game_dir):
        self.games.pop(game_dir, None)


class Rows:
    """steps.jsonl of games, re-read when they grow."""

    def __init__(self):
        self.cache = {}

    def get(self, game_dir):
        path = game_dir / "steps.jsonl"
        size = path.stat().st_size if path.exists() else 0
        hit = self.cache.get(game_dir)
        if hit is None or hit[0] != size:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if size else []
            hit = self.cache[game_dir] = (size, rows)
        return hit[1]


def rules_for(info, row, source_run):
    if info.get("rules_file"):
        return reward_rules.load_file(info["rules_file"])
    version = row.get("reward_rules")
    if version is None:
        return None
    module = reward_rules.load_version(source_run, version)
    if module is None:
        raise FileNotFoundError(f"no copy of reward rules {version} in {source_run}/reward_rules/")
    return module


def score(info, run_dir, replayer, rows_cache):
    source_run = Path(info.get("source_run", run_dir))
    game_dir = source_run / info.get("source_gid", info["gid"])
    meta = json.loads((game_dir / "meta.json").read_text())
    rows = rows_cache.get(game_dir)
    r0 = info["from_round"]
    r1 = r0 + info["rounds"]
    if len(rows) < r1:
        raise NotReady
    terminal_penalty = 0.0
    if meta.get("scene_instruction") and info.get("last"):
        value = curriculum.scene_failure_reward(source_run, game_dir.name)
        if value and meta["status"] == "running":
            raise NotReady  # The last block can be published just before the episode metadata.
        if r1 == meta.get("steps") and meta.get("end_reason") in {"scene_limit_20", "died", "time_limit"}:
            # Row zero contains the HUD before the first fresh action, even when scoring a later block.
            if value and rows[0]["stats"]["health"] >= 5:
                terminal_penalty = value
    states = replayer.rounds(game_dir, meta["seed"], rows, r0, r1)
    thinking = info.get("parts", {}).get("thinking") if info.get("thinking_done") else None
    out_parts, rewards, versions, problems = [], [], [], []
    for i, r in enumerate(range(r0, r1)):
        row = rows[r]
        before, after, reward = states[i]
        if (game.inventory(before) != row["inventory"] or game.stats(before) != row["stats"]
                or not math.isclose(reward, row["reward"], abs_tol=1e-6)):
            replayer.forget(game_dir)
            raise ValueError(f"replay of {game_dir.name} differs from the record at round {r}")
        if meta.get("scene_instruction"):
            target = meta["scene"]["target"]
            new = set(game.unlocked(after)) - set(game.unlocked(before))
            if (target in new) != (target in row["new_achievements"]):
                raise ValueError(f"{game_dir.name} round {r}: target unlock differs from replay")
            parts = reward_rules.scene_parts(target, new)
            if terminal_penalty and r == r1 - 1 and target not in game.unlocked(after):
                parts["scene_failure"] = terminal_penalty
            out_parts.append(parts)
            rewards.append(sum(parts.values()))
            versions.append(None)
            continue
        idle = row["valid"] and game.no_effect(row["action"], before, after)
        parts = reward_rules.builtin_parts(meta["profile"], reward, before, after, row["budget_forced"],
                                           row["valid"], idle)
        if thinking is not None:
            parts["thinking"] = float(thinking[i])
        module = rules_for(info, row, source_run)
        version = None
        if module is not None:
            ctx = dict(step=r, action=row["action"], valid=row["valid"], result=row["result"], reward=reward,
                       new_achievements=row["new_achievements"], forced=row["budget_forced"],
                       thinking=row["thinking"], answer=row["answer"], completion_tokens=row["completion_tokens"],
                       stats_before=game.stats(before), stats_after=game.stats(after),
                       inventory_before=game.inventory(before), inventory_after=game.inventory(after),
                       achievements=game.unlocked(after), before=before, after=after, game=game, scene_target=(meta.get("scene") or {}).get("target"))
            try:
                parts, _ = reward_rules.run(module, parts, ctx)
                version = module.version
            except Exception as exc:
                problems.append(f"round {r}: rules {module.version} raised {type(exc).__name__}: {exc}")
        out_parts.append(parts)
        rewards.append(sum(parts.values()))
        versions.append(version)
    if info.get("last"):
        replayer.forget(game_dir)
    names = list(dict.fromkeys(k for p in out_parts for k in p))
    return dict(rewards=rewards, parts={k: [p.get(k, 0.0) for p in out_parts] for k in names},
                reward_rules=versions, error="; ".join(problems) or None)


def publish_scene(blocks, gid):
    paths = sorted((blocks / "scene_immediate").glob(f"{gid}-b*.json"))
    rows = [json.loads(p.read_text()) for p in paths]
    if not rows or [r["block"] for r in rows] != list(range(len(rows))):
        return
    if not rows[-1]["last"]:
        end = blocks / "ready" / f"{gid}-end.json"
        if not end.exists() or json.loads(end.read_text())["blocks"] != len(rows):
            return
    if any(r.get("error") for r in rows):
        orphan = blocks / "orphan"
        orphan.mkdir(exist_ok=True)
        for p in paths:
            src = blocks / "ready" / p.name
            if src.exists():
                src.replace(orphan / p.name)
        print(f"{gid}: discarded scene with a scoring error", flush=True)
        return
    values = curriculum.returns([v for r in rows for v in r["rewards"]], rows[0]["gamma"])
    offset = 0
    for r in rows:
        stop = offset + len(r["rewards"])
        r["advantages"] = values[offset:stop]
        offset = stop
    # The scanner sees the earliest waiting block first. Release that file last.
    for p, r in reversed(list(zip(paths, rows))):
        curriculum.write_json(blocks / "scored" / p.name, r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--poll", type=float, default=0.5)
    args = ap.parse_args()
    run_dir = Path(args.out).resolve() / args.run
    ready, scored = run_dir / "blocks" / "ready", run_dir / "blocks" / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    replayer, rows_cache, done = Replayer(), Rows(), {}
    curriculum.register_service(run_dir, "reward_stage")
    print(f"reward stage for {run_dir}", flush=True)
    while True:
        pending = set()
        for f in sorted(ready.glob("*-b*.json")):
            try:
                info = json.loads(f.read_text())
            except (OSError, ValueError):
                continue  # being written or already taken by the trainer
            if info.get("annotate") and not info.get("thinking_done"):
                continue
            key = dict(annotate=bool(info.get("annotate")), thinking_done=bool(info.get("thinking_done")))
            if info.get("scene") and not (scored / f.name).exists():
                pending.add(info["gid"])
            if done.get(f.name) == key:
                continue
            t0 = time.time()
            try:
                result = score(info, run_dir, replayer, rows_cache)
            except NotReady:
                continue
            except Exception as exc:
                result = dict(rewards=info["rewards"], parts=info.get("parts", {}),
                              reward_rules=info.get("reward_rules"),
                              error=f"kept the play-time rewards: {type(exc).__name__}: {exc}")
                print(f"{f.name}: {result['error']}\n{traceback.format_exc(limit=3)}", flush=True)
            result.update(gid=info["gid"], block=info["block"], input=key, time=time.time(),
                          seconds=round(time.time() - t0, 3))
            dest = run_dir / "blocks" / "scene_immediate" if info.get("scene") else scored
            result.update(last=info.get("last", False))
            if info.get("scene"):
                result["gamma"] = info["scene"]["gamma"]
            curriculum.write_json(dest / f.name, result)
            done[f.name] = key
        for gid in pending:
            publish_scene(run_dir / "blocks", gid)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
