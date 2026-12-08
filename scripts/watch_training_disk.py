"""Log free disk space, checkpoint progress and trainer metrics during an unattended run."""
import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path


def last_metrics(path):
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 65536))
        for line in reversed(f.readlines()):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--hours", type=float, default=7)
    args = parser.parse_args()
    run = Path("runs") / args.run
    ckpt = Path("checkpoints") / args.run
    end = time.monotonic() + args.hours * 3600
    while True:
        metrics = last_metrics(run / "metrics.jsonl")
        row = dict(time=datetime.now(timezone.utc).isoformat(),
                   free_gib=round(shutil.disk_usage(ckpt).free / 2**30, 2),
                   step=metrics.get("step"), scene_rounds=metrics.get("scene_rounds"),
                   failed_blocks=metrics.get("failed_blocks"))
        try:
            row["checkpoint"] = json.loads((ckpt / "latest/index.json").read_text())["version"]
        except (FileNotFoundError, ValueError, KeyError) as exc:
            row["checkpoint_error"] = type(exc).__name__
        with (run / "overnight-status.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(300, remaining))


if __name__ == "__main__":
    main()
