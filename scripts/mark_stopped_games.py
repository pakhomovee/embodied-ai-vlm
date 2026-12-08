"""Mark games that a killed rollout left as "running" as finished, so the viewer stops showing them as live.
Also fills the final frame, stats and inventory (which play_episode writes only when a game ends normally) for games
marked earlier.

    python scripts/mark_stopped_games.py runs/vl-001   # only while no rollout is running for that run
    python scripts/mark_stopped_games.py runs/vl-001 --fill-only   # safe any time: leaves running games alone
"""
import json
import sys
import time
from pathlib import Path

STOPPED = "stopped (rollout restart)"


def final_state(d):
    frames = sorted((d / "frames").glob("*.png"))
    lines = (d / "steps.jsonl").read_text().splitlines() if (d / "steps.jsonl").exists() else []
    last = json.loads(lines[-1]) if lines else {}
    return dict(final_frame=frames[-1].name if frames else None, final_stats=last.get("stats"),
                final_inventory=last.get("inventory"), steps=len(lines))


run = Path(sys.argv[1])
fill_only = "--fill-only" in sys.argv[2:]
marked = []
for d in sorted(p for p in run.iterdir() if p.is_dir() and (p / "meta.json").exists()):
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("status") == "running":
        if fill_only:
            continue
        meta.update(status="finished", end_reason=STOPPED, finished=time.time())
    elif not (meta.get("end_reason") == STOPPED and not meta.get("final_frame")):
        continue
    meta.update(final_state(d))
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(d / "meta.json")
    (d / "live.json").unlink(missing_ok=True)
    marked.append(d.name)
print(f"marked or filled {len(marked)} stopped games: {' '.join(marked)}")
