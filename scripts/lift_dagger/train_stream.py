"""One phase-balanced A1 epoch streamed in blocks as expert rollouts finish."""

import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.alignment import executable
from so101.data.demonstrations import Demonstration, DemonstrationDataset, VideoBatches
from so101.evaluation.rollouts import evaluate
from so101.expert.lift import LiftExpert
from so101.policy.actor import (
    ChunkActor,
    InferencePolicy,
    load_actor,
    save_actor,
    save_checkpoint,
)
from so101.policy.chunks import ActionCodec
from so101.trainer.bc import epoch
from so101.trainer.runtime import metrics, runtime_info, write_json

root = Path("data")
out = Path("bc")
cfg = compose_run(
    "training",
    [
        "chunk.command_conditioning=full",
        "bc.batch_size=32",
        "bc.epochs=1",
        "bc.evaluation_episodes=100",
        "bc.evaluation_seed_start=1300000",
        "bc.workers=0",
        "bc.validation_fraction=0.09090909090909091",
        "bc.diagnostics=false",
    ],
)
target_cfg = OmegaConf.to_container(cfg.targets, resolve=True)
targets = JointTargets(**target_cfg)
model = dict(
    architecture="chunk", width=192, height=144, imagenet_normalize=True, **OmegaConf.to_container(cfg.chunk)
)


def demo(i):
    p = root / f"{i:04}.npz"
    with np.load(p) as f:
        r = json.loads(str(f["row"]))
        assert r["index"] == i and r["version"] == LiftExpert.version and r["reason"] == "success"
        assert r["split"] == ("train" if i < 1000 else "validation")
        d = Demonstration(
            p,
            {
                "reset": {"seed": r["seed"]},
                "phases": f["phases"].tolist(),
                "source": f"lift_v{LiftExpert.version}",
                "outcome": "success",
            },
            f["states"],
            f["actions"],
            r["hash"],
        )
        assert len(d.actions) == len(d.states) == len(d.metadata["phases"]) == r["steps"] and executable(
            d, targets
        )
    return d


class ExpertDataset(DemonstrationDataset):
    def decode_video(self, d):
        with np.load(d.directory) as f:
            b = f["delta"].tobytes()
        if hashlib.sha256(b).hexdigest() != d.digest:
            raise ValueError(d.directory)
        arr = np.frombuffer(zlib.decompress(b), np.uint8).reshape(len(d.actions), 2, 3, 144, 192)
        return np.cumsum(arr, axis=0, dtype=np.uint8)


def dataset(ids, train):
    return ExpertDataset(
        [demo(i) for i in ids],
        targets,
        (192, 144),
        augment=train,
        horizon=30,
        history_stride=5,
        phase_balance=train,
    )


def wait_for(files):
    start = time.time()
    for f in files:
        while not f.exists():
            if time.time() - start > 1800:
                raise TimeoutError(f)
            time.sleep(3)


def evaluate_actor(path, report_path, n=100, start=1300000, workers=3):
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        if existing.get("environment") != OmegaConf.to_container(compose_run("lift_hold_env"), resolve=True):
            raise ValueError(f"Incompatible evaluation environment in {report_path}")
        if not existing["autonomous"] or [r["seed"] for r in existing["episodes"]] != list(
            range(start, start + n)
        ):
            raise ValueError(f"Incompatible evaluation seeds in {report_path}")
        return existing
    actor, ckpt = load_actor(path, "cuda")
    policy = InferencePolicy(actor.eval(), "lift", ckpt["model"], ckpt["targets"], "cuda")
    report = evaluate(policy, range(start, start + n), workers=workers)
    assert report["total"] == n and report["autonomous"]
    write_json(report_path, report)
    print(
        report_path,
        {
            k: report[k]
            for k in (
                "total",
                "grasp_rate",
                "pickup_rate_by_300",
                "height_success_rate_by_300",
                "mean_hold_s",
                "success_rate",
            )
        },
        flush=True,
    )
    return report


def train():
    torch.manual_seed(42)
    out.mkdir(exist_ok=True)
    prior = out / "run.json"
    if prior.exists() and json.loads(prior.read_text()).get("expert") != LiftExpert.version:
        raise ValueError("The existing BC run used a different teacher. Use a new run directory.")
    write_json(
        out / "run.json",
        {
            "task": "lift",
            "stage": "bc",
            "seed": 42,
            "expert": LiftExpert.version,
            "training": OmegaConf.to_container(cfg),
            "model": model,
            "runtime": runtime_info("cuda"),
            "train": 1000,
            "validation": 100,
            "block_size": 20,
        },
    )
    actor = ChunkActor(**model, encoder_weights=ResNet18_Weights.IMAGENET1K_V1).cuda()
    optimizer = torch.optim.AdamW(
        [
            {"params": actor.encoder.parameters(), "lr": 3e-5},
            {"params": [p for name, p in actor.named_parameters() if not name.startswith("encoder.")]},
        ],
        lr=3e-4,
        weight_decay=1e-4,
    )
    args = ("cuda", torch.nn.ModuleDict(), ActionCodec(targets, model).cuda(), cfg, targets)
    state = out / "training.pt"
    begin = 0
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=True)
        actor.load_state_dict(ck["actor"])
        optimizer.load_state_dict(ck["optimizer"])
        begin = ck["episodes"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        del ck
    for i in range(begin, 1000, 20):
        ids = range(i, i + 20)
        wait_for(root / f"{j:04}.npz" for j in ids)
        np.random.seed(42 + i)
        ds = dataset(ids, True)
        loader = DataLoader(ds, batch_sampler=VideoBatches(ds, 32, 42 + i))
        print("training", i, i + 20, len(ds), time.ctime(), flush=True)
        result = epoch(actor, loader, *args, optimizer)
        save_checkpoint(
            state,
            {
                "episodes": i + 20,
                "actor": actor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(),
            },
        )
        save_actor(out / "latest.pt", actor, "lift", model, target_cfg)
        metrics(
            out / "progress.jsonl",
            dict(
                episodes=i + 20,
                windows=len(ds),
                **result,
                peak_MB=torch.cuda.max_memory_allocated() / 1e6,
                time=time.ctime(),
            ),
        )
        torch.cuda.empty_cache()
    save_actor(out / "best.pt", actor, "lift", model, target_cfg)
    wait_for([root / "manifest-1100.json"])
    manifest = json.loads((root / "manifest-1100.json").read_text())
    assert len({r["seed"] for r in manifest}) == 1100
    write_json(
        out / "dataset.json",
        {
            "episodes": [dict(r, episode=f"{r['index']:04}.npz", used_steps=r["steps"]) for r in manifest],
            "lift_expert_version": LiftExpert.version,
            "data_root": str(root.resolve()),
        },
    )
    validate_offline(actor, out / "offline.json")


def validate_offline(actor, path):
    args = ("cuda", torch.nn.ModuleDict(), ActionCodec(targets, model).cuda(), cfg, targets)
    val = dataset(range(1000, 1100), False)
    result = epoch(actor, DataLoader(val, batch_size=32), *args)
    write_json(path, result)
    print("offline", result, flush=True)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    train()
    torch.cuda.empty_cache()
    evaluate_actor(out / "best.pt", out / "validation-001.json")
    print("BC complete", time.ctime())
