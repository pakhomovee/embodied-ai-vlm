"""Student-only trajectories with replayed v4 teacher branches on decision boundaries."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from so101.evaluation.rollouts import make_env
from so101.expert.branches import branch_state, label_episode
from so101.expert.lift import LiftExpert
from so101.policy.actor import InferencePolicy, load_actor, save_actor, save_checkpoint
from so101.policy.observation import ObservationHistory
from so101.trainer.bc import chunk_loss
from so101.trainer.runtime import write_json

from .train_stream import (
    dataset,
    evaluate_actor,
    model,
    target_cfg,
    targets,
    validate_offline,
)


def choose(phases, rng):
    ids = np.arange(len(phases))
    if len(ids) <= 20:
        return ids
    chosen = {int(rng.choice(group)) for group in np.array_split(ids, 8)}
    for labels, n in [(("descend", "close"), 5), (("lift",), 4), (("hold",), 3)]:
        cand = [i for i, p in enumerate(phases) if i not in chosen and p in labels]
        if cand:
            chosen.update(rng.choice(cand, size=min(n, len(cand)), replace=False).tolist())
    chosen.update(
        rng.choice([i for i in ids if i not in chosen], size=20 - len(chosen), replace=False).tolist()
    )
    return np.asarray(sorted(chosen))


@torch.inference_mode()
def rollout(env, policy, seed):
    env.capture_images = True
    obs, _ = env.reset(seed=seed)
    history = ObservationHistory(targets, (192, 144), 1)
    teacher = LiftExpert(targets)
    phases, items, states, steps, commands, refs = [], [], [], [], [], []
    while not env.done:
        item = history.encode(obs)
        items.append(item)
        steps.append(env.steps)
        states.append(branch_state(env))
        refs.append(teacher.act(env, history.previous_target))
        phases.append(teacher.phase)
        batch = {k: torch.as_tensor(v, device=policy.device)[None] for k, v in item.items()}
        plan = policy.predict_chunk(batch)[0, :5].cpu().numpy()
        for i, a in enumerate(plan):
            cmd = history.command(a)
            env.capture_images = i == 4
            obs, _, _, _, info = env.step(cmd)
            assert np.array_equal(cmd, info["applied_action"])
            commands.append(cmd)
            if env.done:
                break
    ids = choose(phases, np.random.default_rng(seed))
    steps = np.asarray(steps)[ids]
    inputs = {k: np.stack([items[i][k] for i in ids]) for k in ("rgb", "joints")}
    return dict(
        **inputs,
        seed=seed,
        commands=np.stack(commands),
        phases=np.array(phases)[ids],
        steps=steps,
        states=np.stack(states)[ids],
        refs=np.stack(refs)[ids],
        reason=info["reason"],
        errors=np.asarray(commands)[::5] - np.stack(refs),
        all_phases=phases,
    )


def label_and_save(path, d):
    a, m = label_episode(int(d["seed"]), d["commands"], d["steps"], d.pop("states"), 30, target_cfg, [])
    assert np.array_equal(a[:, 0], np.stack([targets.label(c) for c in d.pop("refs")]))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, actions=a, mask=m, **d)
    tmp.replace(path)


def gather(actor, folder, seeds, workers):
    folder.mkdir(exist_ok=True, parents=True)
    files = [folder / f"{seed}.npz" for seed in seeds]
    policy = InferencePolicy(actor.eval(), "lift", model, target_cfg, "cuda")
    todo = [(s, p) for s, p in zip(seeds, files) if not p.exists()]
    if todo:
        env = make_env("lift")
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = []
                for j, (seed, path) in enumerate(todo, 1):
                    data = rollout(env, policy, seed)
                    jobs.append(pool.submit(label_and_save, path, data))
                    if len(jobs) >= workers * 2:
                        jobs.pop(0).result()
                    if j % 10 == 0 or j == len(todo):
                        print(folder, j, len(todo), seed, data["reason"], time.ctime(), flush=True)
                for job in jobs:
                    job.result()
        finally:
            env.close()
    return files


def read_samples(files):
    items = []
    for path in files:
        with np.load(path) as f:
            items.extend(
                ({"rgb": x, "joints": q}, a, m)
                for x, q, a, m in zip(f["rgb"], f["joints"], f["actions"], f["mask"], strict=True)
            )
    return items


def summarize(files):
    errors, phases = [], []
    for path in files:
        with np.load(path) as f:
            errors.append(f["errors"])
            phases.append(f["all_phases"])
    e, p = np.concatenate(errors), np.concatenate(phases)
    out = {}
    for phase in np.unique(p):
        v = e[p == phase]
        out[str(phase)] = {
            "decisions": len(v),
            "arm_rmse_deg": float(np.sqrt((v[:, :5] ** 2).mean())),
            "grip_mae_pp": float(abs(v[:, 5]).mean()),
            "bias": v.mean(0).tolist(),
        }
    return out


def anchor_ids(rnd):
    """Revisit the original 1,000 demonstrations once per five rounds."""
    start = ((rnd - 1) % 5) * 200
    return np.random.default_rng(42).permutation(1000)[start : start + 200]


def anchors(rnd, n, rng):
    ids = anchor_ids(rnd)
    ds = dataset(ids, False)
    examples = []
    for i, count in enumerate(np.bincount(rng.integers(len(ids), size=n), minlength=len(ids))):
        start, end = ds.episode_offsets[i : i + 2]
        examples.extend(ds[j] for j in rng.integers(start, end, size=count))
    rng.shuffle(examples)
    return examples


def update(actor, opt, corrections, rnd, nsteps=250):
    rng = np.random.default_rng(4200 + rnd)
    original = anchors(rnd, 24 * nsteps, rng)
    order = np.concatenate(
        [rng.permutation(len(corrections)) for _ in range(1 + 8 * nsteps // len(corrections))]
    )
    actor.train()
    actor.encoder.eval()
    total = 0.0
    for i in range(nsteps):
        data = original[24 * i : 24 * i + 24] + [corrections[j] for j in order[i * 8 : i * 8 + 8]]
        inputs, actions, mask = default_collate(data)
        pred = actor(**{k: v.cuda() for k, v in inputs.items()})
        loss = chunk_loss(pred, actions.cuda(), mask.cuda())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach())
    return total / nsteps


def score(r):
    return tuple(
        r[k]
        for k in (
            "success_rate",
            "height_success_rate_by_300",
            "pickup_rate_by_300",
            "grasp_rate",
            "mean_hold_s",
        )
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_steps(opt, rnd):
    if {int(slot["step"]) for slot in opt.state.values()} != {rnd * 250}:
        raise ValueError(f"Optimizer does not match round {rnd}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend", action="store_true", help="Resume round 5 and train rounds 6–10")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent expert replay processes")
    args = parser.parse_args()
    dest = Path("dagger")
    dest.mkdir(exist_ok=True)
    previous = 5 if args.extend else 0
    rounds = previous + 5
    suffix = "-10" if args.extend else ""
    parent = dest / "round-5" if args.extend else Path("bc")
    source = parent / ("actor.pt" if args.extend else "best.pt")
    validation = parent / ("validation.json" if args.extend else "validation-001.json")
    first_score = json.loads(validation.read_text())
    best, best_round = score(first_score), previous
    selected = dest / f"best{suffix}.pt"
    manifest = json.loads(Path("bc/dataset.json").read_text())
    test_seed = 1600000 if args.extend else 1500000
    used = {r["seed"] for r in manifest["episodes"]}
    if len(used) != 1100 or any(
        not used.isdisjoint(seeds)
        for seeds in (range(1300000, 1300100), range(1400000, 1401000), range(test_seed, test_seed + 300))
    ):
        raise ValueError("BC seeds overlap a reserved range or are not unique")
    run = {
        "stage": "dagger",
        "task": "lift",
        "rounds": rounds,
        "episodes": 100,
        "queries": 20,
        "validation_start": 1300000,
        "training_start": 1400000,
        "updates": 250,
        "batch_size": 32,
        "bc_fraction": 0.75,
        "model": model,
        "learning_rate": 1e-5,
        "freeze_encoder": True,
        "expert": 4,
        "bc_sha256": sha(Path("bc/best.pt")),
    }
    if args.extend:
        history = json.loads((dest / "run.json").read_text())
        if history["bc_sha256"] != run["bc_sha256"]:
            raise ValueError("The parent BC checkpoint changed")
        run.update(parent_sha256=sha(source), optimizer_sha256=sha(parent / "optimizer.pt"), continued_from=5)
    config = dest / f"run{suffix}.json"
    if config.exists():
        prior = json.loads(config.read_text())
        if any(prior.get(k) != v for k, v in run.items()):
            raise ValueError("Incompatible checkpoint or settings. Choose a separate run directory.")
    write_json(config, run)
    torch.manual_seed(42)
    actor, ck = load_actor(source, "cuda")
    if ck["model"] != model or ck["targets"] != target_cfg:
        raise ValueError("This recipe requires the A1 Lift model and original adapter")
    actor.encoder.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
    if previous:
        opt.load_state_dict(torch.load(parent / "optimizer.pt", map_location="cpu", weights_only=True))
        check_steps(opt, previous)
    corrections = []
    log = dest / f"metrics{suffix}.jsonl"
    entries = []
    for rnd in range(1, rounds + 1):
        torch.manual_seed(42 + rnd)
        folder = dest / f"round-{rnd}"
        path = folder / "actor.pt"
        seeds = range(1400000 + (rnd - 1) * 100, 1400000 + rnd * 100)
        files = [folder / f"{s}.npz" for s in seeds]
        if rnd > previous and not (folder / "optimizer.pt").exists():
            files = gather(actor, folder, seeds, args.workers)
        corrections.extend(read_samples(files))
        manifest["episodes"].extend(
            {"seed": s, "split": "train", "episode": str(p), "source": "dagger"} for s, p in zip(seeds, files)
        )
        if rnd <= previous:
            continue
        write_json(folder / "errors.json", summarize(files))
        print("update", rnd, "aggregate", len(corrections), time.ctime(), flush=True)
        if (folder / "optimizer.pt").exists():
            actor.load_state_dict(load_actor(path, "cpu")[1]["actor"])
            opt.load_state_dict(torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True))
            loss = json.loads((folder / "loss.json").read_text())["l1"]
        else:
            loss = update(actor, opt, corrections, rnd)
            write_json(folder / "loss.json", {"l1": loss})
            save_actor(path, actor, "lift", model, target_cfg)
            save_checkpoint(folder / "optimizer.pt", opt.state_dict())
        check_steps(opt, rnd)
        torch.cuda.empty_cache()
        if not (folder / "offline.json").exists():
            validate_offline(actor, folder / "offline.json")
        report = evaluate_actor(path, folder / "validation.json")
        write_json(dest / f"dataset{suffix}.json", manifest)
        if score(report) > best:
            best, best_round = score(report), rnd
        winner = source if best_round == previous else dest / f"round-{best_round}/actor.pt"
        shutil.copyfile(winner, selected)
        write_json(dest / f"best{suffix}.json", {"round": best_round, "score": best})
        entry = {
            "round": rnd,
            "loss": loss,
            "aggregate": len(corrections),
            "score": score(report),
            "best": best_round,
        }
        entries.append(json.dumps(entry, allow_nan=False))
        log.write_text("\n".join(entries) + "\n")
        print(entry, flush=True)
    del opt, actor, corrections
    torch.cuda.empty_cache()
    first = evaluate_actor(
        source, dest / ("test-10-parent.json" if args.extend else "test-bc.json"), 300, test_seed
    )
    result = dest / f"test{suffix}-selected.json"
    if best_round != previous:
        final = evaluate_actor(selected, result, 300, test_seed)
    else:
        final = first
        write_json(result, first)
        evaluate_actor(path, dest / f"test{suffix}-last.json", 300, test_seed)
    print("COMPLETE", best_round, score(first), score(final), time.ctime(), flush=True)


if __name__ == "__main__":
    main()
