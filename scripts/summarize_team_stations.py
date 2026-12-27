"""Tabulate runs/team-stations/*.jsonl from scripts/evaluate_team_stations.py."""
import json
from collections import Counter, defaultdict
from pathlib import Path

DEADLINE = {"lift": 300, "stack": 390, "sort": 1350}
rows = [json.loads(line) for f in sorted(Path("runs/team-stations").glob("*.jsonl")) for line in f.open()]
keys = [(r["policy"], r["task"], r["setup"], r["seed"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate trials"
cells = defaultdict(list)
for r in rows:
    cells[r["policy"], r["task"]].append(r)
for (policy, task), group in sorted(cells.items()):
    ok = [r for r in group if r["success"]]
    station = {s: f"{sum(r['success'] for r in group if r['setup'] == s)}/{sum(r['setup'] == s for r in group)}"
               for s in sorted({r["setup"] for r in group})}
    both = defaultdict(list)
    for r in group:
        both[r["seed"]].append(r["success"])
    timely = sum((r["raised_step"] if task == "lift" else r["steps"]) <= DEADLINE[task] for r in ok)
    mean = sum(r["steps"] for r in ok) / len(ok) / 30 if ok else float("nan")
    print(f"{policy:13}{task:6} {len(ok)}/{len(group)} {station} by deadline {timely} mean {mean:.1f}s "
          f"stations disagree on {sum(len(set(v)) > 1 for v in both.values())}/{len(both)} scenes "
          f"render retries {sum(r['render_retries'] for r in group)}")
    fails = Counter((r["error"] or r["reason"]).split(";")[0][:75] + f" | grasped {r['grasped_by']}" for r in group if not r["success"])
    for reason, n in fails.most_common():
        print("     ", n, reason, sorted({r["seed"] % 100 for r in group if not r["success"] and (r["error"] or r["reason"]).startswith(reason[:20])}))
