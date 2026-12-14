"""Reproduce the D-series demonstration audit, optionally scoring the original A0 actors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.attempts import analyze, audit, PRE_ROLL
from so101.data.demonstrations import DemonstrationDataset, split_demos
from so101.data.lerobot_demos import load_sim_demos
from so101.data.lerobot_download import verify_bc_release
from so101.policy.actor import load_actor


@torch.inference_mode()
def score(root, task, demos, targets):
    """One masked chunk L1 per possible start in the unaugmented validation trajectories."""
    path = root / f"{task}-chunk-bc-v1-s42"
    actor, checkpoint = load_actor(path / "best.pt", "cpu")
    model = checkpoint["model"]
    if (checkpoint["task"] != task or model.get("action_representation", "absolute") != "absolute"
            or model["horizon"] != 30 or model.get("previous_command") or model.get("command_conditioning", "none") != "none"):
        raise ValueError(f"{path}: expected the absolute A0 checkpoint")
    dataset = DemonstrationDataset(demos, targets, (model["width"], model["height"]), horizon=30,
                                   history_stride=model["history_stride"])
    values = []
    for inputs, actions, mask in DataLoader(dataset, batch_size=32):
        error = (actor(**inputs) - actions).abs().mean(-1)
        values.extend(((error * mask).sum(1) / mask.sum(1)).tolist())
    expected = json.loads((path / "best.json").read_text())["validation_l1"]
    if abs(np.mean(values) - expected) > .001:
        raise ValueError(f"{path}: validation L1 differs from the original run")
    return np.split(values, dataset.episode_offsets[1:-1])


def audit_task(data, task, baseline_root=None):
    config = compose_run("training")
    targets = JointTargets(**config.targets)
    demos = load_sim_demos(data / "sim" / task, task, targets)
    split = split_demos(demos, config.bc.validation_fraction, 42)
    for part, subset in zip(("train", "validation"), split, strict=True):
        kept = [d for d in subset if not d.metadata.get("excluded_reason")]
        scores = score(baseline_root, task, kept, targets) if part == "validation" and baseline_root else None
        for i, demo in enumerate(kept):
            labels = analyze(demo)
            row = dict(task=task, split=part, episode=demo.directory.name,
                       source=demo.metadata.get("recovery", {}).get("kind", demo.metadata["criterion"]),
                       frames=len(demo.actions), **labels.summary, **audit(demo, labels))
            if scores is not None:
                end = row["successful_grasp_start"] + 1
                row["A0_successful_closure_l1"] = np.mean(scores[i][max(0, end-1-PRE_ROLL):end])
            yield {k: round(float(v), 6) if isinstance(v, float) else v for k, v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/grasp-attempts.csv"))
    parser.add_argument("--baseline-root", type=Path, help="Optional parent of the two historical A0 runs")
    args = parser.parse_args()
    tasks = ("lift", "stack")
    verify_bc_release(args.data, tasks)
    rows = [r for t in tasks for r in audit_task(args.data, t, args.baseline_root)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} demonstrations to {args.output}")


if __name__ == "__main__":
    main()
