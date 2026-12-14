"""Fast one-demonstration memorization check, independent of validation and rollout seeds."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.demonstrations import DemonstrationDataset, split_demos
from so101.data.lerobot_demos import load_sim_demos
from so101.policy.actor import ChunkActor
from so101.policy.chunks import ActionCodec
from so101.trainer.bc import chunk_loss
from so101.trainer.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("lift", "stack"), required=True)
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--representation", default="relative")
    parser.add_argument("--conditioning", default="full", choices=("none", "full", "gripper"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    targets = JointTargets(**compose_run("training").targets)
    demos = load_sim_demos(args.data / "sim" / args.task, args.task, targets)
    train, _ = split_demos(demos, .2, 42)
    demo = next(d for d in train if d.metadata["criterion"] in ("hold", "stack"))
    model = dict(architecture="chunk", width=96, height=72, horizon=30, history_stride=5, execute=5,
                 hidden=96, heads=6, layers=2, dropout=0., action_representation=args.representation,
                 command_conditioning=args.conditioning, imagenet_normalize=True)
    ds = DemonstrationDataset([demo], targets, (96, 72), horizon=30, history_stride=5)
    x, y, mask = default_collate([ds[i] for i in np.linspace(0, len(ds)-1, 16, dtype=int)])
    x = {k: v.to(args.device) for k, v in x.items()}
    y, mask = y.to(args.device), mask.to(args.device)
    codec = ActionCodec(targets, model).to(args.device)
    labels = codec.encode(y, x["joints"])
    actor = ChunkActor(**model, encoder_weights=ResNet18_Weights.IMAGENET1K_V1).to(args.device)
    actor.encoder.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1.e-3)
    for i in range(151):
        error = chunk_loss(actor(**x), labels, mask)
        if i == 0:
            initial = float(error.detach())
        if i == 150:
            break
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        optimizer.step()
    final = float(error.detach())
    report = dict(task=args.task, episode=demo.directory.name, windows=16, updates=150,
                  representation=args.representation, conditioning=args.conditioning,
                  initial=initial, final=final, passed=bool(final < initial * .3))
    print(report)
    if args.output:
        write_json(args.output, report)
    if not report["passed"]:
        raise SystemExit("Failed to reduce one-demo loss by 70%")


if __name__ == "__main__":
    main()
