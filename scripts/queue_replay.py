"""Queue recorded trajectories for training: any game of any run, any rounds, optionally re-scored with a chosen
reward rules file.

Each queued game becomes a replay game "<tag><n>-<gid>" with its own blocks in <run>/blocks/ready/ (records cut from
the game's rollout.pt or kept block records into <run>/blocks/data/). craftax_rl.reward_stage scores them (with
--rules, else the rules recorded at play time) and the trainer trains them like live blocks, at most
--replay-per-step per step; for rounds after the first it first rebuilds the game's earlier rounds forward only. The
PPO clip in the loss corrects for the older weights that sampled them.

python scripts/queue_replay.py --run vl-001 --games g000050 g000051 [--rounds 0-40] [--rules my_rules.py]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.records import game_rounds, join_records, n_rounds, slice_record  # noqa: E402
from craftax_rl.reward_rules import PARTS, version_of  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True, help="run whose trainer trains them")
ap.add_argument("--source-run", help="run the games come from (default: --run)")
ap.add_argument("--games", nargs="+", required=True)
ap.add_argument("--rounds", help="a-b (default: every recorded round)")
ap.add_argument("--block-rounds", type=int, default=4)
ap.add_argument("--rules", help="reward rules file to score them with (default: the rules recorded at play time)")
ap.add_argument("--tag", default="rp")
ap.add_argument("--out", default="runs")
args = ap.parse_args()

run = Path(args.out).resolve() / args.run
source = Path(args.out).resolve() / (args.source_run or args.run)
blocks = run / "blocks"
rules = None
if args.rules:
    text = Path(args.rules).read_bytes()
    rules = run / "reward_rules" / f"{version_of(text)}.py"   # a copy, so the queued blocks keep their rules
    rules.parent.mkdir(exist_ok=True)
    rules.write_bytes(text)
state_file = blocks / "replay_state.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {"next": 0}
for gid in args.games:
    rows = [json.loads(line) for line in (source / gid / "steps.jsonl").read_text().splitlines() if line.strip()]
    meta = json.loads((source / gid / "meta.json").read_text())
    whole = source / gid / "rollout.pt"
    available = n_rounds(torch.load(whole, map_location="cpu", weights_only=False)) if whole.exists() else len(rows)
    a, b = (int(x) for x in args.rounds.split("-")) if args.rounds else (0, available)
    b = min(b, available, len(rows))
    history = meta.get("history_rounds", 0)
    recs = game_rounds(source, gid, a+history, b+history)
    if recs is None:
        print(f"{gid}: rounds {a}-{b} are not recorded; skipped")
        continue
    rgid = f"{args.tag}{state['next']}-{gid}"
    state["next"] += 1
    starts = list(range(a, b, args.block_rounds))
    for k, r0 in enumerate(starts):
        r1 = min(b, r0 + args.block_rounds)
        lo, hi = r0+history, r1+history
        rec = join_records([slice_record(x, max(lo,x["from_round"]), min(hi,x["from_round"]+n_rounds(x)))
                            for x in recs if x["from_round"] < hi and lo < x["from_round"]+n_rounds(x)])
        data = blocks / "data" / f"{rgid}-b{k:05d}.pt"
        torch.save(dict(rec, gid=rgid, block=k), data)
        part = rows[r0:r1]
        info = dict(gid=rgid, block=k, slot=None, seed=meta["seed"], from_round=r0, rounds=r1 - r0,
                    last=k == len(starts) - 1, path=str(data), endpoint=None, time=time.time(),
                    rewards=[x["rl_reward"] for x in part],
                    parts={p: [x.get("parts", x).get(p, 0.0) for x in part] for p in PARTS},
                    reward_rules=[x.get("reward_rules") for x in part],
                    actions=[x["action"] for x in part], valid=[x["valid"] for x in part],
                    no_effect=[x.get("no_effect", False) for x in part], forced=[x["budget_forced"] for x in part],
                    achievements=[x["new_achievements"] for x in part], annotate=False,
                    replay=True, source_run=str(source), source_gid=gid, rules_file=str(rules) if rules else None)
        if meta.get("scene"):
            info.update(scene=meta["scene"], model_from_round=lo)
        tmp = blocks / "ready" / f"{rgid}-b{k:05d}.tmp"
        tmp.write_text(json.dumps(info))
        tmp.replace(blocks / "ready" / f"{rgid}-b{k:05d}.json")
    print(f"{gid} rounds {a}-{b}: queued as {rgid}, {len(starts)} blocks"
          + (f", rules {rules.stem}" if rules else ", rules recorded at play time"))
state_file.write_text(json.dumps(state))
