"""Evaluate a frozen multitask checkpoint on reproducible, full-length simulations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from so101.data.domain import PROFILES
from so101.data.multitask_windows import TASKS
from so101.trainer.parallel import ParallelCollector


def main():
    import torch
    from so101.policy.multitask import MultitaskPolicy
    from so101.trainer.multitask import BatchPolicy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Training .pt or inference .safetensors")
    parser.add_argument("--profile", choices=PROFILES, default="sim2real")
    parser.add_argument("--per-task", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=13_000_000)
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--member", type=int, choices=range(3),
                        help="Use this ensemble member throughout every episode (default: switch every five steps)")
    parser.add_argument("--diagnostics", action="store_true", help="Record physics milestones for failure analysis")
    args = parser.parse_args()
    if not 1 <= args.per_task <= 10000 or args.streams < 1 or args.seed_start < 0:
        parser.error("Use 1–10,000 trials per task, positive streams and nonnegative seeds")
    if args.output.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(1)
    if args.checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        checkpoint = {"actor": load_file(str(args.checkpoint), device="cpu")}
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    def load_model(state):
        model = MultitaskPolicy(pretrained=False)
        model.load_state_dict(state, strict=True)
        return model.to(device=args.device, memory_format=torch.channels_last).eval().requires_grad_(False)

    if "actors" in checkpoint:
        from so101.trainer.ensemble import EnsemblePolicy
        predict = EnsemblePolicy([load_model(s) for s in checkpoint["actors"]], checkpoint["switch_seed"],
                                 member=args.member)
    else:
        if args.member is not None:
            parser.error("--member requires an ensemble checkpoint")
        policy = BatchPolicy(load_model(checkpoint["actor"]))

        def predict(requests):
            # Keep the inference batch shape independent of simulator scheduling.
            return np.concatenate([policy([request]) for request in requests])

    jobs = [
        (task, args.seed_start + 10000 * j + i, None, False, None, 28, args.profile)
        for i in range(args.per_task)
        for j, task in enumerate(TASKS)
    ]
    with ParallelCollector(args.streams, 1, wait_ms=0, diagnostics=args.diagnostics) as collector:
        rows = collector.collect(jobs, predict)
    rows.sort(key=lambda r: r["seed"])
    assert len(rows) == len({r["seed"] for r in rows}) == len(jobs)
    scores = {
        t: sum(r["reason"] == "success" and r["task"] == t for r in rows) / args.per_task
        for t in TASKS
    }
    scores["overall"] = sum(scores.values()) / len(TASKS)
    report = dict(
        sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        profile=args.profile, device=args.device, per_task=args.per_task,
        seed_start=args.seed_start, member=args.member, scores=scores, episodes=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
