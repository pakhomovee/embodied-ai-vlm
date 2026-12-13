"""Maximum-likelihood fitting of the deployable squashed-Gaussian actor."""
import argparse
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from torchrl.modules import TanhNormal
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.demonstrations import (
    DemonstrationDataset, VideoBatches, load_demos, manifest, split_demos, stack_pickup_prefixes,
)
from so101.evaluation.rollouts import evaluate, seed_sequence
from so101.policy.actor import InferencePolicy, RGBActor, save_actor, save_checkpoint
from .runtime import add_run_options, metrics, start_run, write_json


def likelihood(actor, inputs, action):
    loc, scale = actor(**inputs)
    return -TanhNormal(loc, scale, event_dims=1).log_prob(action).mean()


def epoch(actor, loader, device, optimizer=None):
    training = optimizer is not None
    actor.train(training)
    total = count = 0
    for inputs, action in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        action = action.to(device)
        with torch.set_grad_enabled(training):
            loss = likelihood(actor, inputs, action)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite demonstration likelihood")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()
        total += float(loss.detach()) * len(action)
        count += len(action)
    return total / count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--data", type=Path, help="Simulation LeRobot v3 root or original PNG episode directory")
    parser.add_argument("--exclude", action="append", default=[], help="Reviewed episode ID to omit")
    args = parser.parse_args(argv)
    settings, device, output = start_run(args)
    config = settings.bc
    if min(config.epochs, config.batch_size) < 1 or min(config.workers, config.evaluation_episodes) < 0:
        parser.error("BC requires positive epochs and batch size, and nonnegative worker and evaluation counts")
    if config.pickup_only and (args.task != "stack" or not config.evaluation_episodes):
        parser.error("bc.pickup_only requires Stack and at least one evaluation episode")
    model_config = OmegaConf.to_container(settings.model, resolve=True)
    model_config["imagenet_normalize"] = config.pretrained_encoder
    target_config = OmegaConf.to_container(settings.targets, resolve=True)
    targets = JointTargets(**target_config)
    export = Path("dataset/lerobot-v3/sim") / args.task
    root = args.data or (export if export.is_dir() else Path("dataset/sim") / args.task)
    video = (root / "meta/info.json").is_file()
    if video:
        from so101.data.lerobot_demos import load_sim_demos

        demos = load_sim_demos(root, args.task, targets, args.exclude)
    else:
        demos = load_demos(root, args.task, targets, args.exclude)
    train, validation = split_demos(demos, config.validation_fraction, args.seed)
    split = manifest(train, validation)
    if config.pickup_only:
        horizon = compose_run("stack_env", args.env_override).max_steps
        train = stack_pickup_prefixes(train, horizon)
        validation = stack_pickup_prefixes(validation, horizon)
        if not train or not validation:
            parser.error("Pickup BC needs recorded pickups in both data splits")
        prefixes = {demo.directory.name: demo for demo in train + validation}
        for episode in split["episodes"]:
            prefix = prefixes.get(episode["episode"])
            episode["pickup_prefix_steps"] = 0 if prefix is None else len(prefix.actions)
            episode["pickup_phase_start"] = None if prefix is None else prefix.pickup_phase_start
    write_json(output / "dataset.json", split)
    size = (model_config["width"], model_config["height"])
    loader_settings = {"batch_size": config.batch_size, "num_workers": config.workers,
                       "persistent_workers": config.workers > 0}
    training = DemonstrationDataset(train, targets, size, augment=True, balance_pickup=config.pickup_only)
    if video:
        train_loader = DataLoader(training, batch_sampler=VideoBatches(training, config.batch_size, args.seed),
                                  num_workers=config.workers, persistent_workers=config.workers > 0)
    else:
        train_loader = DataLoader(training, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                                  **loader_settings)
    validation_loader = DataLoader(DemonstrationDataset(validation, targets, size), **loader_settings)
    weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_encoder else None
    actor = RGBActor(**model_config, encoder_weights=weights).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    seeds = seed_sequence(config.evaluation_seed_start, config.evaluation_episodes, (demo.seed for demo in demos))
    policy = InferencePolicy(actor, args.task, model_config, target_config, device)
    best = (-1.0, float("-inf"))
    for iteration in range(1, config.epochs + 1):
        train_nll = epoch(actor, train_loader, device, optimizer)
        validation_nll = epoch(actor, validation_loader, device)
        entry = {"epoch": iteration, "train_nll": train_nll, "validation_nll": validation_nll}
        score = (0.0, -validation_nll)
        save_actor(output / "latest.pt", actor, args.task, model_config, target_config)
        if seeds:
            report = evaluate(policy, seeds, args.env_override, workers=len(seeds))
            write_json(output / f"validation-{iteration:03}.json", report)
            entry["success_rate"] = report["success_rate"]
            entry["pickup_rate_by_300"] = report["pickup_rate_by_300"]
            success_key = "pickup_rate_by_300" if config.pickup_only else "success_rate"
            score = (report[success_key], -validation_nll)
        if score > best:
            best = score
            save_actor(output / "best.pt", actor, args.task, model_config, target_config)
        metrics(output / "metrics.jsonl", entry)
    save_checkpoint(output / "training.pt",
                    {"epoch": iteration, "actor": actor.state_dict(), "optimizer": optimizer.state_dict()})
