"""Shared configuration and run output for the training entry points."""
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess

import numpy as np
from omegaconf import OmegaConf
import torch

from so101.config import compose_run
from so101.utils.device import pick_device


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def runtime_info(device):
    gpu = device == "cuda"
    driver = None
    if gpu:
        try:
            driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                              "--format=csv,noheader"], text=True).splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(platform=platform.platform(), device=device, torch=str(torch.__version__),
                torchvision=importlib.metadata.version("torchvision"), sapien=importlib.metadata.version("sapien"),
                cuda=torch.version.cuda, driver=driver, gpu=torch.cuda.get_device_name() if gpu else None,
                renderer="SAPIEN Vulkan", icd=os.environ.get("VK_ICD_FILENAMES"),
                matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_tf32=torch.backends.cudnn.allow_tf32 if gpu else None)


def start_run(args, *, resume=False):
    settings = compose_run("training", args.overrides)
    device = pick_device([args.device]) if args.device else pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run.json"
    # Existing PPO runs can resume from manifests created before configuration hashing.
    bc_resume = getattr(args, "resume", False) and not hasattr(args, "bc_checkpoint")
    if manifest.exists() and resume and not bc_resume:
        return settings, device, output
    if manifest.exists() and not bc_resume:
        raise FileExistsError(f"Run already exists in {output}. Choose a new output directory.")
    if resume and not manifest.exists():
        raise FileNotFoundError(f"No run to resume in {output}.")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    preset = "lift_hold_env" if args.task == "lift" else "stack_env"
    metadata = {
        "commit": revision.stdout.strip() or None, "task": args.task, "seed": args.seed, "device": device,
        "stage": "ppo" if hasattr(args, "bc_checkpoint") else "bc",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training": OmegaConf.to_container(settings, resolve=True),
        "environment": OmegaConf.to_container(compose_run(preset, args.env_override), resolve=True),
    }
    metadata["runtime"] = runtime_info(device)
    metadata["config_sha256"] = digest({**metadata, "arguments": {
        k: v for k, v in metadata["arguments"].items() if k not in ("output", "resume")}})
    if manifest.exists():
        if json.loads(manifest.read_text()).get("config_sha256") != metadata["config_sha256"]:
            raise ValueError("Cannot resume after settings, runtime or revision changed")
        return settings, device, output
    with manifest.open("x") as stream:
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
