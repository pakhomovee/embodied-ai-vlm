"""Train the action-chunk BC actor or the legacy single-command baseline."""
import argparse
import hashlib
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from torchrl.modules import TanhNormal
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.alignment import prepare_split
from so101.data.demonstrations import (
    DemonstrationDataset, VideoBatches, manifest, split_demos,
)
from so101.data.lerobot_demos import load_sim_demos
from so101.evaluation.rollouts import evaluate, seed_sequence
from so101.policy.actor import ChunkActor, InferencePolicy, RGBActor, save_actor, save_checkpoint
from so101.simulator.pickup import PICKUP_DEADLINE_STEPS
from .runtime import add_run_options, metrics, start_run, write_json


def likelihood(actor, inputs, action):
    loc, scale = actor(**inputs)
    return -TanhNormal(loc, scale, event_dims=1).log_prob(action).mean()


def chunk_loss(predicted, actions, mask):
    """Average over real future steps only, giving every start frame equal weight."""
    error = (predicted - actions).abs().mean(dim=-1)
    return ((error * mask).sum(dim=1) / mask.sum(dim=1)).mean()


def epoch(actor, loader, device, optimizer=None):
    training = optimizer is not None
    actor.train(training)
    total = count = copy_total = 0
    for inputs, action, *rest in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        action = action.to(device)
        with torch.set_grad_enabled(training):
            if rest:
                mask = rest[0].to(device)
                loss = chunk_loss(actor(**inputs), action, mask)
                if not training:
                    copy = inputs["joints"][:, -1:, :].clamp(-1, 1)
                    copy_total += float(chunk_loss(copy, action, mask)) * len(action)
            else:
                loss = likelihood(actor, inputs, action)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite BC loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()
        total += float(loss.detach()) * len(action)
        count += len(action)
    return total / count, copy_total / count


def checkpoint_score(report, primary, loss, chunked):
    if report is None:
        return (-loss,)
    score = (report[primary],)
    if chunked:
        if primary == "success_rate":
            score += (report["pickup_rate_by_300"],)
        score += (report["grasp_rate"], report["contact_rate"])
    return (*score, -loss)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--data", type=Path, help="LeRobot v3 task directory with project provenance")
    parser.add_argument("--exclude", action="append", default=[], help="Reviewed episode ID to omit")
    args = parser.parse_args(argv)
    settings, device, output = start_run(args)
    output = output.resolve()
    config = settings.bc
    if min(config.epochs, config.batch_size, config.evaluation_interval) < 1 or min(config.workers, config.evaluation_episodes) < 0:
        parser.error("BC requires positive epochs and batch size, and nonnegative worker and evaluation counts")
    if config.pickup_only and (args.task != "stack" or not config.evaluation_episodes):
        parser.error("bc.pickup_only requires Stack and at least one evaluation episode")
    if config.architecture not in ("chunk", "single") or config.encoder_lr_ratio <= 0:
        parser.error("Use bc.architecture=chunk or single and a positive bc.encoder_lr_ratio")
    chunked = config.architecture == "chunk"
    model_config = OmegaConf.to_container(settings.model, resolve=True)
    if chunked:
        model_config = dict(width=settings.model.width, height=settings.model.height,
                            **OmegaConf.to_container(settings.chunk, resolve=True))
    model_config["imagenet_normalize"] = config.pretrained_encoder
    target_config = OmegaConf.to_container(settings.targets, resolve=True)
    targets = JointTargets(**target_config)
    root = (args.data or Path("dataset/lerobot-v3-bc-v1/sim") / args.task).resolve()
    if not (root / "meta/info.json").is_file():
        parser.error(f"Missing LeRobot v3 collection at {root}. See wiki/training/runbook.md")
    size = (model_config["width"], model_config["height"])
    demos = load_sim_demos(root, args.task, targets, args.exclude)
    frozen = all(d.metadata.get("prepared") for d in demos)
    train, validation = split_demos(demos, config.validation_fraction, args.seed)
    split = manifest(train, validation)
    split["data_root"] = str(root)
    checksums = root.parent.parent / "SHA256SUMS"
    if checksums.is_file():
        split["checksums_sha256"] = hashlib.sha256(checksums.read_bytes()).hexdigest()
    if not config.include_corrections and (not frozen or args.task != "stack"):
        parser.error("bc.include_corrections=false requires a prepared Stack release")
    balance = frozen and chunked and config.phase_balance
    split["phase_balance"] = balance
    limit = None
    if config.pickup_only:
        limit = min(PICKUP_DEADLINE_STEPS, compose_run("stack_env", args.env_override).max_steps)
    entries = {row["episode"]: row for row in split["episodes"]}
    train = prepare_split(train, entries, targets, limit, size, output, config.include_corrections)
    validation = prepare_split(validation, entries, targets, limit, size, output, config.include_corrections)
    write_json(output / "dataset.json", split)
    print(f"Verified {len(train)} training and {len(validation)} validation demos "
          f"from {len(demos)} sources", flush=True)
    if not train or not validation:
        parser.error("BC requires verified demonstrations in both splits. See dataset.json for exclusions.")
    loader_settings = {"batch_size": config.batch_size, "num_workers": config.workers,
                       "persistent_workers": config.workers > 0}
    window = dict(horizon=model_config.get("horizon"), history_stride=model_config.get("history_stride", 1))
    training = DemonstrationDataset(train, targets, size, augment=True, balance_pickup=config.pickup_only,
                                    phase_balance=balance, **window)
    train_loader = DataLoader(training, batch_sampler=VideoBatches(training, config.batch_size, args.seed),
                              num_workers=config.workers, persistent_workers=config.workers > 0)
    validation_loader = DataLoader(DemonstrationDataset(validation, targets, size, **window), **loader_settings)
    weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_encoder else None
    actor = (ChunkActor if chunked else RGBActor)(**model_config, encoder_weights=weights).to(device)
    if chunked:
        head = [p for name, p in actor.named_parameters() if not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([{"params": actor.encoder.parameters(),
                                        "lr": config.learning_rate * config.encoder_lr_ratio},
                                       {"params": head}], lr=config.learning_rate, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    seeds = seed_sequence(config.evaluation_seed_start, config.evaluation_episodes, (demo.seed for demo in demos))
    policy = InferencePolicy(actor, args.task, model_config, target_config, device)
    success_key = "pickup_rate_by_300" if config.pickup_only else "success_rate"
    best = None
    objective = "l1" if chunked else "nll"
    for iteration in range(1, config.epochs + 1):
        train_loss, _ = epoch(actor, train_loader, device, optimizer)
        val_loss, copy_loss = epoch(actor, validation_loader, device)
        entry = {"epoch": iteration, f"train_{objective}": train_loss, f"validation_{objective}": val_loss}
        if chunked:
            entry["copy_l1"] = copy_loss
        report = None
        save_actor(output / "latest.pt", actor, args.task, model_config, target_config)
        if seeds and (iteration in (1, config.epochs) or iteration % config.evaluation_interval == 0):
            report = evaluate(policy, seeds, args.env_override, workers=1 if chunked else len(seeds))
            write_json(output / f"validation-{iteration:03}.json", report)
            entry["success_rate"] = report["success_rate"]
            entry["pickup_rate_by_300"] = report["pickup_rate_by_300"]
            entry.update(grasp_rate=report["grasp_rate"], contact_rate=report["contact_rate"])
        score = checkpoint_score(report, success_key, val_loss, chunked)
        if (not seeds or report is not None) and (best is None or score > best):
            best = score
            save_actor(output / "best.pt", actor, args.task, model_config, target_config)
            write_json(output / "best.json", {
                "epoch": iteration, "metric": success_key if seeds else f"validation_{objective}",
                "value": score[0] if seeds else val_loss, f"validation_{objective}": val_loss,
                "selection_score": score,
            })
        metrics(output / "metrics.jsonl", entry)
    save_checkpoint(output / "training.pt",
                    {"epoch": iteration, "actor": actor.state_dict(), "optimizer": optimizer.state_dict()})
