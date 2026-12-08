"""Sample fresh rollouts and branches preceding witnessed first achievements."""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path


DEFAULTS = dict(fresh=0.5, distance_weights=[0.5, 0.3, 0.2], gamma=0.97, region_size=1, target_weights={})


GOAL_PHRASES = {
    "COLLECT_WOOD": "collect wood",
    "COLLECT_SAPLING": "collect a sapling",
    "COLLECT_DRINK": "get a drink of water",
    "EAT_COW": "eat a cow",
    "DEFEAT_ZOMBIE": "defeat a zombie",
    "DEFEAT_SKELETON": "defeat a skeleton",
    "WAKE_UP": "wake up",
    "PLACE_TABLE": "place a crafting table",
    "PLACE_PLANT": "plant a sapling",
    "MAKE_WOOD_PICKAXE": "craft a wooden pickaxe",
    "MAKE_WOOD_SWORD": "craft a wooden sword",
    "EAT_PLANT": "eat a ripe plant",
    "COLLECT_STONE": "collect stone",
    "COLLECT_COAL": "collect coal",
    "PLACE_STONE": "place a stone block",
    "PLACE_FURNACE": "place a furnace",
    "MAKE_STONE_PICKAXE": "craft a stone pickaxe",
    "MAKE_STONE_SWORD": "craft a stone sword",
    "COLLECT_IRON": "collect iron",
    "MAKE_IRON_PICKAXE": "craft an iron pickaxe",
    "MAKE_IRON_SWORD": "craft an iron sword",
    "COLLECT_DIAMOND": "collect a diamond",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def service_ready(run, name):
    marker = run / "blocks" / (name+"-scene-service.json")
    try:
        pid = json.loads(marker.read_text())["pid"]
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return ("craftax_rl."+name).encode() in argv
    except (OSError, ValueError, KeyError):
        return False


def register_service(run, name):
    write_json(run/"blocks"/(name+"-scene-service.json"), {"pid":os.getpid()})


def held_out(seed):
    return int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:4], "big") % 5 == 0


def read_rows(directory):
    with (directory / "steps.jsonl").open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def discover(game, key, state, previous, observed_action, new):
    """Probe every legal action against every still-locked achievement without advancing the real game."""
    import numpy as np
    from .env import ACTIONS, ACHIEVEMENTS
    flags = game.action_achievements(key, state) & ~np.asarray(state.achievements, dtype=bool)
    observed = ACTIONS.index(observed_action)
    actual = {ACHIEVEMENTS[i] for i in np.flatnonzero(flags[observed])}
    if actual != set(new):
        raise ValueError(f"probe disagrees with observed unlocks: {actual} vs {new}")
    flags[observed, :] = False
    possible = {}
    for i, j in zip(*np.nonzero(flags)):
        target = ACHIEVEMENTS[j]
        if target not in actual:
            possible.setdefault(target, ACTIONS[i])
    # Store separate visits, without flooding the archive while the same opportunity persists.
    found = {name: action for name, action in possible.items() if name not in previous}
    previous.clear()
    previous.update(possible)
    return found


def index_game(directory, rows, meta):
    if meta.get("scene"):
        return
    unlocks = [(r["step"], a) for r in rows for a in r["new_achievements"]]
    near = [(r["step"], name, action) for r in rows for name, action in r.get("near_achievements", {}).items()]
    path = directory.parent / "scene_archive" / (directory.name + ".json")
    if path.exists():
        # A separate historical pass may have discovered opportunities absent from old step logs.
        previous = json.loads(path.read_text())
        near = sorted(set(map(tuple, previous.get("near", []))) | set(near))
        unlocks = sorted(set(map(tuple, previous["unlocks"])) | set(unlocks))
    entry = dict(near=near, seed=meta["seed"], held_out=held_out(meta["seed"]), unlocks=unlocks, completed=meta.get("end_reason") in {"died", "time_limit", "no_progress_40", "max_steps"})
    write_json(path, entry)


def config_for(run):
    path = run / "curriculum.json"
    if not path.exists():
        return None
    cfg = DEFAULTS | json.loads(path.read_text())
    if not (0 < cfg["fresh"] <= 1 and 0 <= cfg["gamma"] <= 1 and
            len(cfg["distance_weights"]) == 3 and all(math.isfinite(x) and x > 0 for x in cfg["distance_weights"])
            and isinstance(cfg["target_weights"], dict)
            and all(math.isfinite(x) and x >= 0 for x in cfg["target_weights"].values())
            and isinstance(cfg["region_size"], int) and cfg["region_size"] > 0):
        raise ValueError(f"invalid curriculum settings in {path}")
    return cfg


def scene_failure_reward(run, gid):
    """Game-ID boundary keeps replays scored under their original training objective."""
    config = config_for(run)
    first = (config or {}).get("failure_penalty_from_game")
    return -0.25 if first is not None and int(gid.removeprefix("g")) >= first else 0.0


def choose(run, rng, cfg):
    if rng.random() < cfg["fresh"]:
        return None
    candidates = defaultdict(list)
    success = defaultdict(int)
    starts = defaultdict(int)
    fresh_history = []
    for path in sorted((run / "scene_archive").glob("g*.json")):
        data = json.loads(path.read_text())
        if not data["held_out"]:
            if data.get("completed"):
                fresh_history.append({a for _, a in data["unlocks"]})
            by_target = defaultdict(set)
            for step, target in data["unlocks"]:
                by_target[target].add(step)
            for step, target, _ in data.get("near", []):
                by_target[target].add(step)
            for target, steps in by_target.items():
                candidates[target].append((path.stem, data["seed"], sorted(steps)))
    for path in sorted((run / "scene_outcomes").glob("g*.json"), reverse=True):
        trial = json.loads(path.read_text())
        target = trial["target"]
        if starts[target] >= 32:
            continue
        starts[target] += 1
        success[target] += trial["success"]
    if not candidates:
        return None
    targets = sorted(candidates)
    recent = fresh_history[-32:]
    weights = []
    for t in targets:
        fresh_failure = (1 + sum(t not in unlocked for unlocked in recent)) / (len(recent) + 2)
        branch_failure = (starts[t] - success[t] + 1) / (starts[t] + 2)
        difficulty = (fresh_failure + branch_failure)/2 if starts[t] else fresh_failure
        weights.append(cfg["target_weights"].get(t, 1.0) * (0.1 + difficulty))
    if not any(weights):
        return None
    target = rng.choices(targets, weights)[0]
    gid, seed, goals = rng.choice(candidates[target])
    unlock = rng.choice(goals)
    bands = [(1, 1), (2, 5), (6, 20)]
    available = [(lo, min(hi, unlock+1), w) for (lo, hi), w in zip(bands, cfg["distance_weights"]) if lo <= unlock+1]
    lo, hi, _ = rng.choices(available, [b[2] for b in available])[0]
    distance = rng.randint(lo, hi)
    return dict(source=gid, seed=seed, step=unlock+1-distance, target=target,
                witness_steps=distance, target_probability=weights[targets.index(target)]/sum(weights),
                fresh_probability=cfg["fresh"], gamma=cfg["gamma"])


class Progress:
    def __init__(self, state, region_size):
        self.size = region_size
        self.regions = {self.region(state)}
        self.best = self.resources(state)
        self.eligible = False
        self.stale = 0

    @staticmethod
    def resources(state):
        return {name: min(cap, int(getattr(state.inventory, name))) for name, cap in
                (("wood", 3), ("stone", 2), ("sapling", 2), ("coal", 1), ("iron", 1), ("diamond", 1))}

    def region(self, state):
        return tuple(int(i)//self.size for i in state.player_position)

    def advance(self, state, new):
        from .env import can_make_first_wood_pickaxe
        region = self.region(state)
        resources = self.resources(state)
        new_best = any(n > self.best[item] for item, n in resources.items())
        ready = can_make_first_wood_pickaxe(state)
        progressed = bool(new or region not in self.regions or new_best or (ready and not self.eligible))
        self.stale = 0 if progressed else self.stale+1
        self.regions.add(region)
        self.best = {item: max(self.best[item], n) for item, n in resources.items()}
        self.eligible |= ready
        return self.stale >= 40


def restore(game, seed, actions):
    key, state = game.reset(seed)
    for action in actions:
        key, state, _, done = game.step(key, state, action)
        if done:
            raise ValueError("scene prefix reached a terminal state")
    return key, state


def returns(rewards, gamma):
    acc = 0.0
    out = []
    for value in reversed(rewards):
        acc = value + gamma * acc
        out.append(acc)
    return out[::-1]
