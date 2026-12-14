"""Official LeRobot ACT, trained and selected on the project's fixed demonstration/rollout splits."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from math import prod
from pathlib import Path
import shutil
import subprocess
from time import monotonic

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.utils.constants import ACTION
import numpy as np
from omegaconf import OmegaConf
import torch

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.h0 import ACTFrames, load_splits, training_stats
from so101.evaluation.offline import physical_errors, summarize, windows
from so101.evaluation.protocol import SETS
from so101.evaluation.rollouts import evaluate, make_env, seed_sequence
from so101.policy.actor import save_checkpoint
from so101.policy.lerobot_act import act_config, console_policy, load_h0
from so101.visualization.artifacts import load_progress, portable
from so101.visualization.export import archive
from so101.visualization.progress import render, write_snapshot
from .bc import selection_scores, study_score
from .runtime import digest, metrics, runtime_info, write_json


GIB = 1024**3


def available_ram(meminfo=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup")):
    """Best-effort Linux headroom, including the VM container's memory cap."""
    limits = []
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except OSError:
        pass
    for cap, usage in (("memory.max", "memory.current"),
                       ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            maximum = (cgroup / cap).read_text().strip()
            if maximum != "max":
                limits.append(max(0, int(maximum) - int((cgroup / usage).read_text())))
        except OSError:
            continue
    return min(limits, default=None)


def check_resources(folder, demos, size):
    count = sum(len(d.actions) for d in demos)
    cache = prod(ACTFrames.rgb_shape(count, size))  # One byte per uint8 channel.
    ram = available_ram()
    disk = shutil.disk_usage(folder).free
    headroom = "unknown" if ram is None else f"{ram/GIB:.1f} GiB"
    print(f"{folder.name}: {count} RGB pairs at {size[0]}x{size[1]} need {cache/GIB:.1f} GiB "
          f"of host RAM ({headroom} available), {disk/GIB:.1f} GiB disk free", flush=True)
    # Leave room for the episode being decoded, validation, and simulator/optimizer buffers.
    if ram is not None and ram < cache + 4 * GIB:
        raise MemoryError(f"H0 needs {cache/GIB + 4:.1f} GiB available host RAM including 4 GiB "
                          f"headroom. Only {headroom} available. Check the VM memory limit.")
    if disk < 3 * GIB:
        raise OSError(f"H0 needs 3 GiB free under {folder} for checkpoints and reports")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(study, export=False):
    data = load_progress([study.resolve()])
    html = render(data)
    write_snapshot(study / "dashboard.html", html)
    if export:
        write_snapshot(study / "results.zip", archive(portable(data), html))


def setup(args, task, folder):
    smoke = args.smoke
    size = (64, 48) if smoke else (640, 480)
    targets = OmegaConf.to_container(compose_run("training").targets, resolve=True)
    cap_demos = getattr(args, "cap_demos", None)
    train, val, manifest = load_splits(args.data, task, JointTargets(**targets), size, folder, cap_demos)
    excluded = {e["seed"] for e in manifest["episodes"]}
    sets = {k: seed_sequence(start, 1 if smoke else count, excluded)
            for k, (start, count) in SETS.items() if k in ("selection", "development")}
    cfg = act_config(size, args.device)
    recipe = dict(architecture="lerobot_act", split_seed=42, batch_size=2 if smoke else 8,
                  epochs=2 if smoke else 100, updates_per_epoch=1 if smoke else 1000,
                  evaluation_epochs=[1, 2] if smoke else [1, 10, 25, 50, 75, 100],
                  evaluation_episodes=len(sets["selection"]), sampling="uniform", frame_cache="ram", smoke=smoke)
    if cap_demos:
        recipe["cap_demos"] = cap_demos
    env = compose_run("lift_hold_env" if task == "lift" else "stack_env", overrides(recipe))
    run = dict(task=task, seed=42, stage="bc", device=args.device, runtime=runtime_info(args.device),
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               lerobot=importlib.metadata.version("lerobot"), split_sha256=digest(manifest),
               release_sha256=file_hash(args.data / "SHA256SUMS"), evaluation_seeds=sets,
               environment=OmegaConf.to_container(env, resolve=True),
               training=dict(bc=recipe, act=asdict(cfg), targets=targets,
                             chunk=dict(horizon=cfg.chunk_size, execute=cfg.n_action_steps,
                                        command_conditioning="none", action_representation="absolute")))
    run["config_sha256"] = digest(run)
    path = folder / "run.json"
    if path.exists() and json.loads(path.read_text())["config_sha256"] != run["config_sha256"]:
        raise ValueError(f"{folder} has different settings, revision or runtime. Set a new H0_STUDY.")
    write_json(path, run)
    write_json(folder / "dataset.json", manifest)
    return run, cfg, train, val, size


def overrides(recipe):
    options = ["+lift_object=shampoo_cap"] if recipe.get("cap_demos") else []
    return options + (["max_steps=3"] if recipe["smoke"] else [])


def train_block(actor, pre, optimizer, frames, sampler, batch_size, start, count):
    actor.train()
    clip = actor.config.get_optimizer_preset().grad_clip_norm
    totals = np.zeros(3)
    then = monotonic()
    for i in range(1, count + 1):
        indices = torch.randint(len(frames), (batch_size,), generator=sampler)
        batch = pre(frames.batch(indices, actor.config.device))
        optimizer.zero_grad(set_to_none=True)
        loss, parts = actor(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite ACT loss at step {start + i}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        totals += loss.item(), parts["l1_loss"], parts["kld_loss"]
        if i % 100 == 0 or i == count or start + i == 1:
            print(f"Step {start + i}  objective {totals[0]/i:.5f}  L1 {totals[1]/i:.5f}  "
                  f"KL {totals[2]/i:.5f}  {i/(monotonic()-then):.2f} updates/s", flush=True)
    optimizer.zero_grad(set_to_none=True)
    objective, l1, kl = (totals / count).tolist()
    return dict(train_objective=objective, train_l1=l1, train_reconstruction=l1, train_kl=kl,
                optimizer_steps=start + count, sim_starts=batch_size * count)


@torch.inference_mode()
def validate(actor, pre, post, frames, targets, batch_size, smoke):
    """Zero-latent validation. Report issued MAE and physical errors using the shared limiter."""
    actor.eval()
    starts, groups = windows(frames, 50 if smoke else 1)
    ids = torch.tensor(starts)
    predictions, truth, valid, errors = [], [], [], []
    for indices in ids.split(batch_size):
        raw = frames.batch(indices, actor.config.device)
        batch = pre(raw)
        # Withhold expert labels at prediction time, including the episode-end mask.
        prediction = actor.predict_action_chunk({k: v for k, v in batch.items() if k in actor.config.input_features})
        errors.append((prediction - batch[ACTION]).abs().cpu())
        predictions.append(post(prediction).cpu())
        truth.append(raw[ACTION])
        valid.append(~raw["action_is_pad"])
    mask = torch.cat(valid)
    l1 = torch.cat(errors)[mask].mean().item()
    if not np.isfinite(l1):
        raise FloatingPointError("Nonfinite ACT validation error")

    def norm(x):
        return 2 * (x - torch.tensor(targets.lower)) / torch.tensor(targets.span) - 1

    state = frames.states[ids]
    joints = torch.stack((state, state, frames.previous(ids)), dim=1)
    values = physical_errors(norm(torch.cat(predictions)), norm(torch.cat(truth)), mask, norm(joints), targets)
    arrays = {key: value.numpy() for key, value in values.items()}
    report = {name: {str(h): summarize(arrays, rows, h) for h in (1, 5, 15, 30, 100)}
              for name, rows in groups.items()}
    result = dict(validation_l1=l1, validation_reconstruction=l1,
                  validation_issued_mae=float(np.mean(report["all"]["100"]["limited_mae"])))
    for name, group in report.items():
        if name.startswith("phase/"):
            phase = name.split("/")[1]
            error = group["1"]["limited_mae"]
            result["grip_" + phase] = error[-1]
            result["arm_" + phase] = float(np.mean(error[:5]))
    return result, {"groups": report}


def export_checkpoint(path, actor, pre, post, run, epoch):
    for component in (actor, pre, post):
        component.save_pretrained(path)
    metadata = dict(format="so101-h0-v1", task=run["task"], epoch=epoch,
                    targets=run["training"]["targets"], config_sha256=run["config_sha256"])
    if "lift_object" in run.get("environment", {}):
        metadata["lift_object"] = run["environment"]["lift_object"]
    write_json(path / "so101.json", metadata)


def rollouts(path, run, group):
    seeds = run["evaluation_seeds"][group]
    print(f"{run['task']} {path.name} · {len(seeds)} {group} rollouts", flush=True)
    if run["device"] == "cuda":
        torch.cuda.empty_cache()  # Leave room for the Vulkan renderer.
    policy = load_h0(path, run["device"])
    report = evaluate(policy, seeds, overrides(run["training"]["bc"]))
    report.update(checkpoint=path.name, checkpoint_sha256=file_hash(path / "model.safetensors"),
                  runtime=run["runtime"], config_sha256=run["config_sha256"],
                  seed_exclusions={"verified": True, "manifest": "dataset.json"})
    return report


def select(best, report, epoch, error):
    scores = selection_scores(report, error)
    scores["study"] = (*study_score(report), -error)
    for role, score in scores.items():
        if role in best and list(score) <= best[role]["selection_score"]:
            continue
        metric = "success_rate"
        if role == "pickup":
            metric = "pickup_rate_by_300"
        elif role == "study" and report["task"] == "lift":
            metric = "height_success_rate_by_300"
        best[role] = dict(epoch=epoch, metric=metric, value=score[0], selection_score=list(score),
                          checkpoint=report["checkpoint"], checkpoint_sha256=report["checkpoint_sha256"])


def publish(folder, history, best):
    # The atomic training state is authoritative after an interruption.
    write_snapshot(folder / "metrics.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in history))
    for role, row in best.items():
        write_json(folder / f"best_{role}.json", row)
    if best:
        write_json(folder / "best.json", best["study"])
    snapshot(folder.parent)


def fit(folder, run, cfg, train, val, size, state):
    check_resources(folder, train + val, size)
    recipe = run["training"]["bc"]
    targets = JointTargets(**run["training"]["targets"])
    sampler = torch.Generator().manual_seed(run["seed"])
    torch.manual_seed(run["seed"])
    actor = ACTPolicy(cfg).to(cfg.device)
    pre, post = make_act_pre_post_processors(cfg, training_stats(train))
    optimizer = cfg.get_optimizer_preset().build(actor.get_optim_params())
    history, best = [], {}
    if state:
        actor.load_state_dict(state["actor"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if cfg.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, best = state["history"], state["best"]
        state.clear()
        publish(folder, history, best)
        print(f"Resuming {run['task']} at {history[-1]['optimizer_steps']} updates", flush=True)
    count, batch_size = recipe["updates_per_epoch"], recipe["batch_size"]
    frames = ACTFrames(train, size, cfg.chunk_size)
    heldout = ACTFrames(val, size, cfg.chunk_size, split="validation")
    for epoch in range(len(history) + 1, recipe["epochs"] + 1):
        entry = train_block(actor, pre, optimizer, frames, sampler, batch_size, (epoch - 1) * count, count)
        entry["epoch"] = epoch
        if epoch in recipe["evaluation_epochs"]:
            offline, details = validate(actor, pre, post, heldout, targets, batch_size, recipe["smoke"])
            entry.update(offline)
            write_json(folder / f"offline-{epoch:03}.json", {"train": {}, "validation": details})
            path = folder / f"checkpoint-{epoch * count:06}"
            export_checkpoint(path, actor, pre, post, run, epoch)
            report = rollouts(path, run, "selection")
            write_json(folder / f"validation-{epoch:03}.json", report)
            select(best, report, epoch, entry["validation_issued_mae"])
            entry.update({k: v for k, v in report.items() if type(v) in (float, int, bool)})
        history.append(entry)
        print(json.dumps(entry, allow_nan=False), flush=True)
        save_checkpoint(folder / "resume.pt", dict(
            config_sha256=run["config_sha256"], actor=actor.state_dict(), optimizer=optimizer.state_dict(),
            sampler=sampler.get_state(), cpu_rng=torch.get_rng_state(), history=history, best=best,
            cuda_rng=torch.cuda.get_rng_state() if cfg.device == "cuda" else None))
        publish(folder, history, best)
    return best


def run_task(args, task):
    folder = args.study / ("lift-CapACT-s42" if getattr(args, "cap_demos", None) else f"{task}-H0-s42")
    run, cfg, train, val, size = setup(args, task, folder)
    state_path = folder / "resume.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else None
    if state and state["config_sha256"] != run["config_sha256"]:
        raise ValueError("Incompatible H0 resume state")
    if state and len(state["history"]) == run["training"]["bc"]["epochs"]:
        best = state["best"]
        publish(folder, state["history"], best)
        del state
    else:
        # Verify Vulkan rendering before committing to a long training run.
        env = make_env(task, overrides(run["training"]["bc"]))
        try:
            obs, _ = env.reset(seed=run["evaluation_seeds"]["selection"][0])
            if len(obs["images"]) < 2:
                raise RuntimeError("H0 needs both camera views")
        finally:
            env.close()
        best = fit(folder, run, cfg, train, val, size, state)
    chosen = best["study"]
    checkpoint = folder / chosen["checkpoint"]
    if file_hash(checkpoint / "model.safetensors") != chosen["checkpoint_sha256"]:
        raise ValueError("Selected H0 weights changed")
    destination = folder / "development.json"
    if destination.exists():
        report = json.loads(destination.read_text())
        if (report["config_sha256"] != run["config_sha256"] or
                report["checkpoint_sha256"] != chosen["checkpoint_sha256"] or
                [e["seed"] for e in report["episodes"]] != run["evaluation_seeds"]["development"]):
            raise ValueError("Development report disagrees with H0 selection")
    else:
        report = rollouts(checkpoint, run, "development")
        write_json(destination, report)
    snapshot(args.study, export=True)
    print(f"{task} {checkpoint}: {report['successes']}/{report['total']} successes, "
          f"{report['pickup_rate_by_300']:.1%} timely pickups", flush=True)
