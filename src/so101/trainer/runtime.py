"""Shared configuration and run output for the training entry points."""
import json
from pathlib import Path
import subprocess

import numpy as np
from omegaconf import OmegaConf
import torch

from so101.config import compose_run
from so101.utils.device import pick_device


def start_run(args, *, resume=False, preset="training"):
    settings = compose_run(preset, args.overrides)
    device = pick_device([args.device]) if args.device else pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        if not resume:
            raise FileExistsError(f"Run already exists in {output}. Choose a new output directory.")
        return settings, device, output
    if resume:
        raise FileNotFoundError(f"No run to resume in {output}.")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    environment = "lift_hold_env" if args.task == "lift" else "stack_env"
    stage = preset if preset in ("grpo", "dagger") else ("ppo" if hasattr(args, "bc_checkpoint") else "bc")
    metadata = {
        "commit": revision.stdout.strip() or None, "task": args.task, "seed": args.seed, "device": device,
        "stage": stage,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training": OmegaConf.to_container(settings, resolve=True),
        "environment": OmegaConf.to_container(compose_run(environment, args.env_override), resolve=True),
    }
    with (output / "run.json").open("x") as stream:
        stream.write(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return settings, device, output


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def metrics(path, entry):
    with path.open("a") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")
    print(json.dumps(entry, allow_nan=False), flush=True)


def add_run_options(parser):
    parser.add_argument("--task", choices=("lift", "stack"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-override", action="append", default=[], help="Hydra task override")
    parser.add_argument("overrides", nargs="*", help="Hydra training overrides")
