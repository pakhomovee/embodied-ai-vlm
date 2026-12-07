"""Run four independent crafting policies sequentially on one device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TASKS = ("wood_pickaxe", "stone_pickaxe", "wood_sword", "stone_sword")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2_000_000, help="Per-task cumulative budget")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--assisted", action="store_true", help="Stage rewards; 20 BC epochs for pickaxe tasks only")
    p.add_argument("--evaluate", choices=("dev", "final"))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = p.parse_args()
    summary = {}
    for task in args.tasks:
        out = args.out / task
        cmd = [sys.executable, "-m", "ppo_baseline.train", "--out", str(out)]
        if args.evaluate:
            cmd += ["--evaluate", args.evaluate]
        else:
            cmd += ["--task", task, "--steps", str(args.steps), "--envs", str(args.envs), "--seed", str(args.seed)]
            if args.assisted:
                cmd += ["--reward", "stages"]
                if task.endswith("pickaxe"):
                    cmd += ["--bc-epochs", "20"]
            if args.resume and (out / "latest.msgpack").exists():
                cmd += ["--resume"]
        if args.require_gpu:
            cmd += ["--require-gpu"]
        print("Running", task, flush=True)
        subprocess.run(cmd, check=True)
        if args.evaluate:
            result = json.loads((out / f"eval-{args.evaluate}-best.json").read_text())
            summary[task] = {k: result[k] for k in ("success_rate", "wilson_95", "horizon", "update")}
            summary[task]["successes"] = sum(e["success"] for e in result["episodes"])
            summary[task]["episodes"] = len(result["episodes"])
    if args.evaluate:
        (args.out / f"summary-{args.evaluate}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
