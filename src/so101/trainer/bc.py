"""Train the action-chunk BC actor or the legacy single-command baseline."""
import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.models import ResNet18_Weights

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.alignment import prepare_split
from so101.data import segments
from so101.data.attempts import AttemptBatches, IMPORTANCE, RECOVERY_SHARE, VARIANTS, analyze, schedule
from so101.data.demonstrations import (
    DemonstrationDataset, VideoBatches, manifest, split_demos,
)
from so101.data.lerobot_demos import load_sim_demos
from so101.data.lerobot_download import verify_bc_release, verify_interventions
from so101.data.real_demos import load_real_demos, motion_timing, real_split, MixedBatches
from so101.evaluation.rollouts import evaluate, seed_sequence
from so101.policy.actor import ChunkActor, InferencePolicy, RGBActor, save_actor, save_checkpoint
from so101.simulator.pickup import PICKUP_DEADLINE_STEPS
from so101.evaluation.offline import diagnose, physical_errors
from so101.policy.chunks import ActionCodec, training_statistics
from .heads import training_heads
from .runtime import add_run_options, digest, metrics, start_run, write_json


def likelihood(actor, inputs, action):
    from torchrl.modules import TanhNormal

    loc, scale = actor(**inputs)
    return -TanhNormal(loc, scale, event_dims=1).log_prob(action).mean()


def chunk_loss(predicted, actions, mask):
    """Average over real future steps only, giving every start frame equal weight."""
    error = (predicted - actions).abs().mean(dim=-1)
    return ((error * mask).sum(dim=1) / mask.sum(dim=1)).mean()


def configure_backbone(actor, config):
    if config.freeze_early_stages:
        # ResNet stem, layer1 and layer2, including running statistics.
        for layer in list(actor.encoder.children())[:6]:
            layer.requires_grad_(False).eval()
    if config.freeze_batchnorm:
        for module in actor.encoder.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()


def epoch(actor, loader, device, heads, codec, settings, targets, optimizer=None):
    training = optimizer is not None
    actor.train(training)
    heads.train(training)
    if training:
        configure_backbone(actor, settings.bc)
    totals = defaultdict(float)
    count = 0
    for inputs, action, *rest in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        action = action.to(device)
        terms = {}
        with torch.set_grad_enabled(training):
            if rest:
                mask = rest[0].to(device)
                joints = inputs["joints"]
                labels = codec.encode(action, joints)
                latent = None
                if training and "posterior" in heads:
                    state = (joints[:, 1] - actor.qmean) / actor.qstd
                    latent, terms["kl"], terms["latent_variance"] = heads["posterior"](state, labels, mask)
                prediction, maps, fused = actor.predict(**inputs, latent=latent)
                decoded = codec.decode(prediction, joints)
                # The optional fourth tensor is per-command target importance.
                # Keep the ordinary valid-step L1 comparable in the metrics.
                importance = rest[1].to(device) if training and len(rest) > 1 and "auxiliary" not in heads else mask
                terms["reconstruction"] = (chunk_loss(decoded, action, importance) if actor.linear_arm
                                           else chunk_loss(prediction, labels, importance))
                loss = terms["reconstruction"] + settings.act.kl_weight * terms.get("kl", 0.)
                if training and "auxiliary" in heads:
                    aux = {k: v.to(device) for k, v in rest[1].items()}
                    for name, value in heads["auxiliary"](maps, fused, aux).items():
                        terms["aux_" + name] = value
                        loss = loss + settings.auxiliary[name + "_weight"] * value
                absolute = decoded.detach()
                terms["l1"] = chunk_loss(absolute, action, mask)
                if not training:
                    terms["copy_l1"] = chunk_loss(joints[:, -1:, :].clamp(-1, 1), action, mask)
                    n = min(5, mask.shape[1])
                    err = physical_errors(absolute[:, :n], action[:, :n], mask[:, :n], joints, targets)
                    terms["issued_mae"] = err["limited"][err["valid"]].mean()
            else:
                loss = terms["nll"] = likelihood(actor, inputs, action)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite BC loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*actor.parameters(), *heads.parameters()], 1., error_if_nonfinite=True)
                optimizer.step()
        for key, value in {**terms, "objective": loss}.items():
            totals[key] += value.detach() * len(action)
        count += len(action)
    return {key: float(value / count) for key, value in totals.items()}


def selection_scores(report, error):
    if report is None:
        return {"offline": (-error,)}
    pickup = report["pickup_rate_by_300"]
    success = report["success_rate"]
    progress = ((report["height_success_rate_by_300"], report["mean_hold_s"]) if report["task"] == "lift"
                else (report["supported_release_rate"], report["mean_stable_s"]))
    return {"pickup": (pickup, report["pickup_rate_by_225"], report["grasp_rate"], success, -error),
            "task": (success, pickup, *progress, -error)}


def study_score(report):
    """Same priority order for mixed-study epoch selection and paired development comparisons."""
    pickup = report["pickup_rate_by_300"]
    if report["task"] == "lift":
        return report["height_success_rate_by_300"], pickup, report["success_rate"]
    return report["success_rate"], pickup, report["supported_release_rate"]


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
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    parser.add_argument("--corrections", type=Path, help="Verified LeRobot v3 intervention collection")
    parser.add_argument("--demo-variant", choices=VARIANTS + segments.VARIANTS, default=argparse.SUPPRESS,
                        help="Simulation-only D0–D7 demonstration studies")
    parser.add_argument("--segments", type=Path, default=argparse.SUPPRESS, help="Verified D6/D7 Stack additions")
    parser.add_argument("--acquisition", type=Path, default=argparse.SUPPRESS, help="Shared D7 initialization")
    parser.add_argument("--real-data", type=Path, default=argparse.SUPPRESS,
                        help="Pinned real/<task> directory. Also evaluate real holdouts for the zero-mix control.")
    parser.add_argument("--real-fraction", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--frame-cache", type=Path, default=argparse.SUPPRESS,
                        help="Shared resized real video cache for the study")
    args = parser.parse_args(argv)
    variant = getattr(args, "demo_variant", None)
    segmented = variant in segments.VARIANTS
    cropping = segmented and args.task == "stack"
    if (variant in ("D5", "D6") and not cropping
            or hasattr(args, "segments") != (cropping and variant != "D5")
            or hasattr(args, "acquisition") != (variant == "D7")):
        parser.error("D5/D6 are Stack-only. D6/D7 Stack require --segments. Both D7 tasks require --acquisition.")
    real_root = getattr(args, "real_data", None)
    fraction = getattr(args, "real_fraction", 0.)
    if not 0 <= fraction <= 1 or (not real_root and (fraction or hasattr(args, "frame_cache"))):
        parser.error("Use --real-fraction in [0,1] with --real-data")
    settings, device, output = start_run(args)
    output = output.resolve()
    config = settings.bc
    if min(config.epochs, config.batch_size, config.evaluation_interval) < 1 or min(config.workers, config.evaluation_episodes) < 0:
        parser.error("BC requires positive epochs and batch size, and nonnegative worker and evaluation counts")
    if config.pickup_only and (args.task != "stack" or not config.evaluation_episodes):
        parser.error("bc.pickup_only requires Stack and at least one evaluation episode")
    if config.architecture not in ("chunk", "single", "act") or config.encoder_lr_ratio <= 0:
        parser.error("Use bc.architecture=chunk, act or single and a positive bc.encoder_lr_ratio")
    chunked = config.architecture != "single"
    if config.sampling not in ("phase", "uniform", "keyframe"):
        parser.error("Choose phase, uniform or keyframe sampling")
    if not chunked and (settings.auxiliary.enabled or args.corrections):
        parser.error("Corrections and auxiliary heads require a chunk architecture")
    if config.architecture == "act" and (min(settings.act.encoder_layers, settings.act.decoder_layers,
                                              settings.act.posterior_layers, settings.act.latent_dim) < 1
                                          or settings.act.kl_weight < 0):
        parser.error("Invalid ACT parameters")
    model_config = OmegaConf.to_container(settings.model, resolve=True)
    if chunked:
        model_config = dict(architecture=config.architecture, width=settings.model.width, height=settings.model.height,
                            **OmegaConf.to_container(settings.chunk, resolve=True))
    model_config["imagenet_normalize"] = config.pretrained_encoder
    target_config = OmegaConf.to_container(settings.targets, resolve=True)
    targets = JointTargets(**target_config)
    root = (args.data or Path("dataset/lerobot-v3-bc-v1/sim") / args.task).resolve()
    if not (root / "meta/info.json").is_file():
        parser.error(f"Missing LeRobot v3 collection at {root}. See wiki/training/runbook.md")
    if segmented:
        if (config.split_seed != 42 or config.validation_fraction != .2 or settings.chunk.history_stride != 5
                or settings.chunk.action_representation != "absolute" or settings.chunk.previous_command
                or settings.chunk.command_conditioning != ("full" if cropping else "none")
                or root != root.parent.parent / "sim" / args.task):
            parser.error("D5–D7 require the frozen split, stride 5 and absolute D1 task conditioning")
        verify_bc_release(root.parent.parent, [args.task])
    size = (model_config["width"], model_config["height"])
    demos = load_sim_demos(root, args.task, targets, args.exclude)
    frozen = all(d.metadata.get("prepared") for d in demos)
    if real_root and (config.architecture != "chunk" or not frozen or args.corrections
                      or settings.auxiliary.enabled or config.pickup_only):
        parser.error("Mixing requires prepared simulation chunks without interventions or auxiliary heads")
    train, validation = split_demos(demos, config.validation_fraction, config.split_seed)
    if args.corrections:
        if not frozen or config.pickup_only:
            parser.error("Use a full prepared collection for intervention training")
        intervention_digest = verify_interventions(args.corrections)
        extra = load_sim_demos(args.corrections.resolve(), args.task, targets)
        if not extra:
            parser.error("No verified corrections")
        existing = {d.seed for d in demos}
        for demo in extra:
            if (not demo.metadata.get("prepared") or not demo.metadata.get("verified_intervention")
                    or not 0 < demo.metadata.get("expert_start", 0) < len(demo.actions)
                    or demo.seed in existing or not 800000 <= demo.seed < 900000):
                parser.error("Expected fresh verified intervention episodes in the 800000 seed block")
            existing.add(demo.seed)
        train.extend(extra)
        demos.extend(extra)
    split = manifest(train, validation)
    if args.corrections:
        split["intervention_sha256"] = intervention_digest
        split["intervention_root"] = str(args.corrections.resolve())
    split["data_root"] = str(root)
    checksums = root.parent.parent / "SHA256SUMS"
    if checksums.is_file():
        split["checksums_sha256"] = hashlib.sha256(checksums.read_bytes()).hexdigest()
    if not config.include_corrections and (not frozen or args.task != "stack"):
        parser.error("bc.include_corrections=false requires a prepared Stack release")
    if config.sampling == "keyframe" and not (frozen and chunked):
        parser.error("Keyframe sampling needs prepared demonstration chunks")
    balance = frozen and chunked and (config.sampling == "keyframe" or
                                      (config.phase_balance and config.sampling == "phase"))
    split.update(split_seed=config.split_seed, sampling=config.sampling if balance else "uniform")
    split["phase_balance"] = balance
    if variant and (not balance or config.sampling != "phase" or config.architecture != "chunk"
                    or config.pickup_only or settings.auxiliary.enabled or args.corrections or real_root
                    or args.exclude or not config.include_corrections):
        parser.error("D0–D7 require the full prepared simulation split and phase-balanced chunk BC")
    limit = None
    if config.pickup_only:
        limit = min(PICKUP_DEADLINE_STEPS, compose_run("stack_env", args.env_override).max_steps)
    entries = {row["episode"]: row for row in split["episodes"]}
    train = prepare_split(train, entries, targets, limit, size, output, config.include_corrections)
    validation = prepare_split(validation, entries, targets, limit, size, output, config.include_corrections)
    target_weights = None
    additions = []
    attempts = {}
    if variant:
        if not train or not validation:
            parser.error("D0–D7 need both training and validation demonstrations")
        for part, subset in (("train", train), ("validation", validation)):
            attempts[part] = [analyze(demo) for demo in subset]
            for demo, labels in zip(subset, attempts[part], strict=True):
                entries[demo.directory.name]["attempts"] = labels.summary
        if cropping:
            starts, target_weights = segments.placement_schedule(train, attempts["train"], entries)
            removed = sum(e.get("removed_steps", 0) for e in split["episodes"])
            split["placement"] = dict(removed=removed, tolerance_m=segments.TOLERANCE,
                                      audit_sha256=segments.file_hash(segments.CUTS))
            if hasattr(args, "segments"):
                additions, info = segments.load_extra(args.segments, targets, size, train, validation)
                split["segments"] = info
                for r in info["candidates"]:
                    split["episodes"].append(dict(episode=f"{r['parent']}-segment-{r['start']}",
                        seed=r["seed"], split="train", parent_episode=r["parent"],
                        source=r.get("source", "rejected"), used_steps=r.get("steps", 0)-r.get("context", 0)))
            print(f"{variant} removed {removed} post-placement commands, added {len(additions)} segments", flush=True)
        else:
            starts, target_weights = schedule(attempts["train"], "D1" if segmented else variant)
        if variant == "D7":
            split["acquisition_sha256"] = segments.file_hash(args.acquisition)
        clean_count = sum(a.clean for a in attempts["train"])
        split["demonstrations"] = dict(variant=variant, clean_train=clean_count,
                                        warmup_epochs=config.epochs // 2 if variant == "D4" else 0,
                                        recovery_share=RECOVERY_SHARE if variant == "D4" else 0.,
                                        importance=IMPORTANCE if variant == "D2" else None)
        print(f"{variant}: {clean_count}/{len(train)} clean training episodes", flush=True)
    if real_root:
        real = load_real_demos(real_root, args.task, targets, settings.chunk.history_stride,
                               getattr(args, "frame_cache", output / "rgb"), size)
        real_train, real_val, lineage = real_split(real, config.validation_fraction, config.split_seed,
                                                 settings.chunk.horizon)
        split["real"] = dict(lineage, root=str(real_root.resolve()), fraction=fraction,
                             history_stride=settings.chunk.history_stride, horizon=settings.chunk.horizon)
    if args.resume and (output / "dataset.json").exists():
        if digest(json.loads((output / "dataset.json").read_text())) != digest(split):
            parser.error("Dataset lineage changed since the saved run")
    write_json(output / "dataset.json", split)
    if real_root:
        write_json(output / "real-timing.json", motion_timing(real_train))
    print(f"Verified {len(train)} training and {len(validation)} validation demos "
          f"from {len(demos)} sources", flush=True)
    if not train or not validation:
        parser.error("BC requires verified demonstrations in both splits. See dataset.json for exclusions.")
    if config.architecture == "act":
        model_config["statistics"] = training_statistics(train, targets)
        model_config["act"] = OmegaConf.to_container(settings.act, resolve=True)
    if chunked and model_config["previous_command"]:
        if model_config["command_conditioning"] == "gripper":
            parser.error("Use either previous_command or command_conditioning")
        model_config["command_conditioning"] = "full"
    window = dict(horizon=model_config.get("horizon"), history_stride=model_config.get("history_stride", 1))
    training = DemonstrationDataset(train, targets, size, augment=True, balance_pickup=config.pickup_only,
                                    phase_balance=balance, keyframes=config.sampling == "keyframe",
                                    auxiliary=settings.auxiliary.enabled, strong_augmentation=config.strong_augmentation,
                                    target_weights=target_weights, **window)
    sampler = VideoBatches(training, config.batch_size, args.seed)
    if cropping:
        extra_count = 0
        if additions:
            supplemental = DemonstrationDataset(additions, targets, size, augment=True, **window,
                target_weights=[np.ones(len(d.actions), dtype=np.float32) for d in additions])
            extra_count = len(supplemental)
            training = ConcatDataset([training, supplemental])
        sampler = segments.SegmentBatches(sampler, starts, extra_count, args.seed)
    elif variant:
        sampler = AttemptBatches(sampler, attempts["train"], variant, starts, config.epochs, args.seed)
    if real_root:
        real_training = DemonstrationDataset(real_train, targets, size, augment=True,
                                             strong_augmentation=config.strong_augmentation, **window)
        real_heldout = DemonstrationDataset(real_val, targets, size, **window)
        real_loader = DataLoader(real_heldout, batch_size=config.batch_size, num_workers=config.workers)
        sampler = MixedBatches(sampler, len(training), len(real_training), fraction, args.seed)
        training = ConcatDataset([training, real_training])
        print(f"Eligible real starts: {len(real_training)} train, {len(real_heldout)} validation. "
              f"Requested real share: {fraction:.0%}", flush=True)
    train_loader = DataLoader(training, batch_sampler=sampler, num_workers=config.workers)
    heldout = DemonstrationDataset(validation, targets, size, **window)
    validation_loader = DataLoader(heldout, batch_size=config.batch_size, num_workers=config.workers)
    weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained_encoder else None
    actor = (ChunkActor if chunked else RGBActor)(**model_config, encoder_weights=weights).to(device)
    if variant == "D7":
        from .acquisition import initialize
        initialize(actor, args.acquisition, model_config, target_config, split["checksums_sha256"])
    heads = training_heads(model_config, args.task, settings.auxiliary).to(device)
    codec = ActionCodec(targets, model_config).to(device)
    configure_backbone(actor, config)
    if chunked:
        head = [p for name, p in actor.named_parameters() if not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([{"params": actor.encoder.parameters(),
                                        "lr": config.learning_rate * config.encoder_lr_ratio},
                                       {"params": [*head, *heads.parameters()]}],
                                      lr=config.learning_rate, weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    excluded_seeds = {e["seed"] for e in split["episodes"]}
    seeds = seed_sequence(config.evaluation_seed_start, config.evaluation_episodes, excluded_seeds)
    policy = InferencePolicy(actor, args.task, model_config, target_config, device)
    primary = ("pickup" if config.pickup_only else "task") if seeds else "offline"
    if seeds and (real_root or variant):
        primary = "study"
    best, previous, first_epoch = {}, {}, 1
    objective = "l1" if chunked else "nll"
    state_path = output / "training.pt"
    log = output / "metrics.jsonl"
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["split_hash"] != digest(split):
            parser.error("Dataset differs from optimizer checkpoint")
        actor.load_state_dict(state["actor"])
        heads.load_state_dict(state["heads"])
        optimizer.load_state_dict(state["optimizer"])
        best, previous = state["best"], state["previous"]
        first_epoch = state["epoch"] + 1
        sampler.generator.set_state(state["sampler_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        np.random.set_state(("MT19937", np.array(state["numpy_rng"][0], dtype=np.uint32),
                             *state["numpy_rng"][1:]))
        if state["finished"]:
            print("Run already complete.")
            return
    if args.resume and log.exists():
        # A kill between the metric write and the atomic optimizer commit leaves one
        # speculative row. Re-run that epoch from the last committed RNG state.
        lines = log.read_text().splitlines()[:first_epoch - 1]
        if len(lines) != first_epoch - 1:
            parser.error("Incomplete metric history for saved optimizer")
        log.write_text("".join(line + "\n" for line in lines))
    for iteration in range(first_epoch, config.epochs + 1):
        params = device, heads, codec, settings, targets
        if real_root or variant:
            sampler.epoch = iteration
        train_metrics = epoch(actor, train_loader, *params, optimizer)
        val_metrics = epoch(actor, validation_loader, *params)
        entry = {"epoch": iteration, **{"train_" + k: v for k, v in train_metrics.items()},
                 **{"validation_" + k: v for k, v in val_metrics.items()}}
        if real_root or variant:
            entry.update(sampler.samples)
        if real_root:
            entry.update({"real_validation_" + k: v for k, v in epoch(actor, real_loader, *params).items()})
        if chunked:
            entry["copy_l1"] = val_metrics["copy_l1"]
        report = None
        save_actor(output / "latest.pt", actor, args.task, model_config, target_config)
        check = iteration in (1, config.epochs) or iteration % config.evaluation_interval == 0
        if seeds and check:
            report = evaluate(policy, seeds, args.env_override)
            report["seed_exclusions"] = {"verified": True, "count": len(excluded_seeds)}
            write_json(output / f"validation-{iteration:03}.json", report)
            for key, v in report.items():
                if isinstance(v, (int, float)):
                    entry[key] = v
        if check and chunked and config.diagnostics:
            diagnostics = {}
            datasets = {"train": DemonstrationDataset(train, targets, size, **window), "validation": heldout}
            if real_root:
                datasets.update(real_train=DemonstrationDataset(real_train, targets, size, **window),
                                real_validation=real_heldout)
            for name, data in datasets.items():
                diagnostics[name] = diagnose(actor, codec, data, device, config.batch_size, attempts=attempts.get(name))
            write_json(output / f"offline-{iteration:03}.json", diagnostics)
            for name, group in diagnostics["validation"]["groups"].items():
                if name.startswith("phase/"):
                    phase = name.split("/")[1]
                    error = group["1"]["limited_mae"]
                    entry["grip_" + phase] = error[-1]
                    entry["arm_" + phase] = float(np.mean(error[:5]))
        error = val_metrics.get("issued_mae", val_metrics[objective])
        if not seeds or report is not None:
            scores = selection_scores(report, error)
            if (real_root or variant) and report is not None:
                scores["study"] = (*study_score(report), -error)
            for kind, score in scores.items():
                if kind in best and score <= best[kind]:
                    continue
                best[kind] = score
                metric = {"task": "success_rate", "pickup": "pickup_rate_by_300",
                          "study": "height_success_rate_by_300" if args.task == "lift" else "success_rate",
                          "offline": "validation_issued_mae" if chunked else "validation_nll"}[kind]
                for name in (["best_" + kind, "best"] if kind == primary else ["best_" + kind]):
                    save_actor(output / (name + ".pt"), actor, args.task, model_config, target_config)
                    write_json(output / (name + ".json"), {
                        "epoch": iteration, "metric": metric, "value": score[0] if report else error,
                        "validation_" + objective: val_metrics[objective], "selection_score": score})
        stop = bool(config.early_stop and chunked and iteration == 15 and report and previous
                    and previous["pickup"] == report["pickup_rate_by_300"] == 0
                    and report["grasp_rate"] <= previous["grasp"])
        if iteration == 10 and report:
            previous = dict(pickup=report["pickup_rate_by_300"], grasp=report["grasp_rate"])
        entry["early_stop"] = stop
        metrics(log, entry)
        rng = np.random.get_state()
        save_checkpoint(state_path, dict(epoch=iteration, actor=actor.state_dict(), heads=heads.state_dict(),
                        optimizer=optimizer.state_dict(), best=best, previous=previous, split_hash=digest(split),
                        sampler_rng=sampler.generator.get_state(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                        numpy_rng=[rng[1].tolist(), *rng[2:]], finished=stop or iteration == config.epochs))
        if stop:
            break
