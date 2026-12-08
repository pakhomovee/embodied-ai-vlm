"""Policy performance at equal game age, for streaming runs (rollout_stream + train_vl).

Reward per round falls as a game ages (one-time achievements run out), and the mix of game ages in a training step
changes whenever games restart, so per-step reward curves mostly show game age. This fits
    reward = f(game age) + g(policy)
by backfitting over every recorded block, and reports g (the reward per round at the run's overall age mix) with 95%
intervals, plus reward by game age for each learning rate.

The policy that played a block is estimated from times: the newest weight version that reached the engines between
the game's start and the block's write time, else the version the game started with. Versions reach the engines at
the end of each training update (metrics*.jsonl) and when a resumed trainer pushes its checkpoint. A version's
learning rate is the one in effect when it was made. Both come from runs/<run>/history.json, sorted by time:
{"time": epoch_s, "lr": 3e-7} from then on, {"time": epoch_s, "version": 40} a resume push.
Checked against the engine's recorded token versions on vl-001: 86% of blocks exact, 99% within one version.
"""
import bisect
import json
import statistics
from collections import defaultdict
from pathlib import Path

AGE_BIN = 4          # rounds per age bin in the fit (one block)
AGE_CAP = 200        # older rounds share the last age bin
VERSION_BIN = 4      # versions per policy point
AGE_PLOT_BIN = 8     # rounds per point in the reward-by-age chart
AGE_PLOT_CAP = 96


def _jsonl(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def _lr_label(lr):
    return "base model" if lr is None else f"lr {lr:g}"


def load(run_dir):
    run_dir = Path(run_dir)
    history = json.loads((run_dir / "history.json").read_text()) if (run_dir / "history.json").exists() else []
    lrs = [h for h in history if "lr" in h]
    lr_times = [h["time"] for h in lrs]

    def lr_at(t):
        i = bisect.bisect_right(lr_times, t) - 1
        return lrs[i]["lr"] if i >= 0 else None

    updates = sorted((r["time"], r["version"], lr_at(r["time"]))
                     for f in run_dir.glob("metrics*.jsonl") for r in _jsonl(f) if "time" in r and "version" in r)
    for h in history:
        if "version" in h:
            made = [u for u in updates if u[1] == h["version"] and u[0] <= h["time"]]
            updates.append((h["time"], h["version"], made[-1][2] if made else lr_at(h["time"])))
    updates.sort()
    u_times = [u[0] for u in updates]
    games = {}
    for meta in run_dir.glob("g*/meta.json"):
        try:
            m = json.loads(meta.read_text())
        except ValueError:
            continue
        games[meta.parent.name] = (m.get("started", 0.0), m.get("version_start", 0))

    def policy(gid, t):
        start, v0 = games[gid]
        i = bisect.bisect_right(u_times, t) - 1
        if i >= 0 and u_times[i] >= start:
            return updates[i][1], updates[i][2]
        if not v0:
            return 0, None
        made = [u for u in updates if u[1] == v0 and u[0] <= start]
        return v0, made[-1][2] if made else None

    blocks = []
    for sub in ("done", "ready", "orphan"):
        for f in (run_dir / "blocks" / sub).glob("*-b*.json"):
            try:
                b = json.loads(f.read_text())
            except ValueError:
                continue
            if b.get("gid") not in games or not b.get("rewards"):
                continue
            version, lr = policy(b["gid"], b["time"])
            blocks.append(dict(gid=b["gid"], age=b["from_round"], version=version, lr=lr, rl=b["rewards"],
                               env=b.get("parts", {}).get("reward", [0.0] * len(b["rewards"]))))
    return blocks


def _interval(values):
    n = len(values)
    mean = sum(values) / n
    half = 1.96 * statistics.stdev(values) / n ** 0.5 if n > 1 else 0.0
    return mean, mean - half, mean + half


def fit(blocks, key, iterations=30):
    """Backfit f(age bin) + g(policy bin); return g per (lr, version bin) with intervals over blocks."""
    rounds = [(min(b["age"] + i, AGE_CAP) // AGE_BIN, (b["lr"], b["version"] // VERSION_BIN), r, n_block)
              for n_block, b in enumerate(blocks) for i, r in enumerate(b[key])]
    if not rounds:
        return []
    f, g = defaultdict(float), defaultdict(float)
    for _ in range(iterations):
        acc = defaultdict(list)
        for a, p, r, _ in rounds:
            acc[a].append(r - g[p])
        f = {a: sum(v) / len(v) for a, v in acc.items()}
        shift = sum(f[a] for a, _, _, _ in rounds) / len(rounds)
        f = {a: v - shift for a, v in f.items()}
        acc = defaultdict(list)
        for a, p, r, _ in rounds:
            acc[p].append(r - f[a])
        g = defaultdict(float, {p: sum(v) / len(v) for p, v in acc.items()})
    per_block = defaultdict(lambda: defaultdict(list))
    for a, p, r, n_block in rounds:
        per_block[p][n_block].append(r - f[a])
    out = []
    for (lr, vbin), by_block in sorted(per_block.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
        means = [sum(v) / len(v) for v in by_block.values()]
        _, lo, hi = _interval(means)
        n_rounds = sum(len(v) for v in by_block.values())
        out.append(dict(phase=_lr_label(lr), x=vbin * VERSION_BIN + (VERSION_BIN - 1) / 2, y=g[(lr, vbin)],
                        lo=lo, hi=hi, n=n_rounds, label=f"v{vbin * VERSION_BIN}-{vbin * VERSION_BIN + VERSION_BIN - 1}"))
    return out


def by_age(blocks, key):
    acc = defaultdict(lambda: defaultdict(list))
    for n_block, b in enumerate(blocks):
        for i, r in enumerate(b[key]):
            acc[(_lr_label(b["lr"]), min(b["age"] + i, AGE_PLOT_CAP) // AGE_PLOT_BIN)][n_block].append(r)
    out = []
    for (phase, abin), by_block in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        y, lo, hi = _interval([sum(v) / len(v) for v in by_block.values()])
        start = abin * AGE_PLOT_BIN
        out.append(dict(phase=phase, x=start, y=y, lo=lo, hi=hi, n=sum(len(v) for v in by_block.values()),
                        label=f"rounds {start}+" if start >= AGE_PLOT_CAP else f"rounds {start}-{start + AGE_PLOT_BIN - 1}"))
    return out


def performance(run_dir):
    blocks = load(run_dir)
    return dict(blocks=len(blocks), rounds=sum(len(b["rl"]) for b in blocks),
                policy_rl=fit(blocks, "rl"), policy_env=fit(blocks, "env"), age_rl=by_age(blocks, "rl"))


if __name__ == "__main__":
    import sys
    result = performance(sys.argv[1])
    print(f"{result['blocks']} blocks, {result['rounds']} rounds")
    for name in ("policy_rl", "policy_env", "age_rl"):
        print(name)
        for p in result[name]:
            print(f"  {p['phase']:>12} {p['label']:>14}  {p['y']:+.4f}  [{p['lo']:+.4f}, {p['hi']:+.4f}]  n={p['n']}")
