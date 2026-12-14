"""Pretrain D7 only on training-split approach and acquisition prefixes."""
import argparse
from pathlib import Path

from so101.config import compose_run
from so101.trainer.acquisition import pretrain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    pretrain(args.data, args.output, compose_run("training", args.overrides),
             args.device, args.seed, args.epochs, args.steps)
