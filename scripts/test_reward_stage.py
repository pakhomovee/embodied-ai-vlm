"""Reward stage and reward rules checks (CPU).

1. With no rules, reward_stage.score reproduces the rewards every trained block was trained with (blocks/done/,
   built-in parts recomputed from a replay of the game, plus the DeepSeek part), and the replay matches every
   recorded round.
2. A rules_file override changes exactly what it says.
3. reward_rules hot reload: a new file version is picked up, a broken one keeps the last working version, removing
   the file returns to the built-in parts; prompts.reward_text names new parts.

python scripts/test_reward_stage.py runs/vl-001 [max_blocks]
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl import reward_rules  # noqa: E402
from craftax_rl.prompts import reward_text  # noqa: E402
from craftax_rl.reward_stage import Replayer, Rows, score  # noqa: E402

run = Path(sys.argv[1]).resolve()
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
infos = []
for f in (run / "blocks" / "done").glob("*-b*.json"):
    info = json.loads(f.read_text())
    if (run / info["gid"] / "meta.json").exists():
        infos.append(info)
infos.sort(key=lambda i: (i["gid"], i["from_round"]))
infos = infos[:limit]
replayer, rows = Replayer(), Rows()
t0, bad, annotated, checked = time.time(), [], 0, 0
for info in infos:
    try:
        out = score(info, run, replayer, rows)
    except Exception as exc:
        bad.append(f"{info['gid']} b{info['block']}: {type(exc).__name__}: {exc}")
        continue
    checked += 1
    annotated += bool(info.get("thinking_done"))
    if out["error"] or not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(out["rewards"], info["rewards"])):
        bad.append(f"{info['gid']} b{info['block']}: {out['rewards']} vs trained {info['rewards']} {out['error']}")
print(f"1. {checked} blocks rescored ({annotated} with the DeepSeek part) in {time.time() - t0:.0f} s; "
      f"{len(bad)} differ")
for b in bad[:10]:
    print("   ", b)
ok1 = checked > 0 and not bad

with tempfile.TemporaryDirectory() as tmp:
    rules = Path(tmp) / "plus.py"
    rules.write_text("def rules(ctx):\n    p = dict(ctx.parts)\n    p['test'] = 1.0 if ctx.valid else 0.0\n"
                     "    return p\n")
    info = dict(next(i for i in infos if not i.get("annotate")), rules_file=str(rules))
    out = score(info, run, Replayer(), Rows())
    want = [r + (1.0 if v else 0.0) for r, v in zip(info["rewards"], info["valid"])]
    ok2 = all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(out["rewards"], want)) and "test" in out["parts"]
    print(f"2. rules_file override: {'ok' if ok2 else 'FAIL'} ({out['rewards']} vs {want})")

    d = Path(tmp) / "run"
    d.mkdir()
    base = dict(reward=0.0, penalty=-1.0)
    r1, v1, _ = reward_rules.apply(d, base)
    (d / "reward_rules.py").write_text("LABELS = {'bonus': 'test bonus'}\ndef rules(ctx):\n"
                                       "    return dict(ctx.parts, bonus=0.5)\n")
    r2, v2, labels = reward_rules.apply(d, base)
    time.sleep(0.01)
    (d / "reward_rules.py").write_text("def rules(ctx):\n    return dict(ctx.parts, bonus=0.25, x=\n")  # broken
    r3, v3, _ = reward_rules.apply(d, base)
    (d / "reward_rules.py").unlink()
    r4, v4, _ = reward_rules.apply(d, base)
    history = [json.loads(line)["event"] for line in (d / "reward_rules" / "history.jsonl").read_text().splitlines()]
    text = reward_text(0.0, r2, 8192, labels)
    ok3 = (v1 is None and r1 == base and r2["bonus"] == 0.5 and v2 is not None and v3 == v2 and r3 == r2
           and v4 is None and r4 == base and len(history) == 3 and "test bonus +0.50" in text
           and (d / "reward_rules" / f"{v2}.py").exists())
    print(f"3. hot reload: {'ok' if ok3 else 'FAIL'}; versions {v1} {v2} {v3} {v4}; log {history}; {text}")
print("PASS" if ok1 and ok2 and ok3 else "FAIL")
