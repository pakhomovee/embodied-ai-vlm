"""Stream balanced, multitask BC and DAgger updates on one CUDA device."""

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from so101.data.domain import PROFILES
from so101.data.multitask_windows import TASKS, prepare_bc
from so101.expert.sampling import CANDIDATE_BUDGET, SAMPLER_VERSION, validate_budget
from so101.trainer.parallel import VERSION, ParallelCollector


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("dataset/sim/multitask-bc-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--members", type=int, choices=(1, 3), default=1)
    p.add_argument("--bc-decay-epochs", type=int, help="Hold the final BC LR after these epochs")
    p.add_argument("--profile", choices=PROFILES, default="sim2real")
    p.add_argument("--validation-profile", choices=PROFILES, default="legacy")
    p.add_argument("--replay-start", type=int, default=2, help="First round in the correction buffer")
    p.add_argument("--head-lr", type=float, help="Constant continuation LR, backbone uses one tenth")
    p.add_argument("--streams", type=int, default=6)
    p.add_argument("--validation-streams", type=int, help="Concurrent validation simulators, defaults to --streams")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--bc-per-task",
        type=int,
        default=1000,
        help="Expert demonstrations per task for BC and replay",
    )
    p.add_argument(
        "--student-per-task",
        "--per-task",
        type=int,
        default=200,
        help="Full student episodes per task in each DAgger round",
    )
    p.add_argument("--block", type=int, default=40)
    p.add_argument("--rounds", type=int, default=10, help="Includes round 1 BC")
    p.add_argument("--updates", type=int, default=750)
    p.add_argument("--bc-epochs", type=int, default=2)
    p.add_argument(
        "--validation",
        type=int,
        default=100,
        help="Held-out episodes per task per round",
    )
    p.add_argument("--budget", type=int, default=CANDIDATE_BUDGET)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--native",
        action="store_true",
        help="Use 640x480 rendering before area resizing in DAgger",
    )
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument(
        "--coefficients", type=float, nargs=4, default=[1.0, 0.05, 0.1, 0.05]
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Three tiny rounds, including replay, training and validation",
    )
    a = p.parse_args(argv)
    if a.validation_streams is None:
        a.validation_streams = a.streams
    if a.smoke:
        a.validation_streams = min(a.validation_streams, 3)
        a.bc_per_task = 4
        a.student_per_task, a.block, a.rounds, a.updates, a.validation = 4, 2, 3, 2, 1
        a.workers = min(a.workers, 3)
        a.streams = min(a.streams, 3)
    if (
        min(
            a.bc_per_task,
            a.student_per_task,
            a.rounds,
            a.workers,
            a.streams,
            a.validation_streams,
            a.block,
            a.validation,
            a.bc_epochs,
            a.updates,
        )
        < 1
    ):
        p.error("All counts must be positive")
    if a.student_per_task % a.block or a.updates % (a.student_per_task // a.block):
        p.error("Use equal blocks with an integral number of updates per block")
    if max(a.student_per_task, a.validation) > 10000 or a.rounds > 99:
        p.error("Seed ranges exceeded")
    if not 2 <= a.replay_start <= max(a.rounds, 2) or (a.head_lr is not None and not 0 < a.head_lr < 1):
        p.error("Invalid replay start or continuation learning rate")
    if a.bc_decay_epochs is None:
        a.bc_decay_epochs = a.bc_epochs
    if not 1 <= a.bc_decay_epochs <= a.bc_epochs:
        p.error("Invalid BC decay duration")
    validate_budget(a.budget)
    return a


def log(out, **metrics):
    line = json.dumps(dict(time=time.time(), **metrics))
    print(line, flush=True)
    with (out / "metrics.jsonl").open("a") as f:
        print(line, file=f)


def save(path, obj):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main(a):
    import numpy as np
    import torch

    from so101.policy.multitask import MultitaskPolicy
    from so101.trainer.multitask import BatchPolicy, WindowPool, optimizer, train_steps

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this trainer")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    start = time.monotonic()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = a.data.resolve()
    if not a.smoke and not (source / "manifest.json").exists():
        raise ValueError("Use a completed expert dataset")
    recipe = (source / "recipe.json").read_bytes()
    metadata = json.loads(recipe)
    if metadata["per_task"] < a.bc_per_task or not metadata["binary_gripper"]:
        raise ValueError("Need sufficient binary-gripper demonstrations per task")
    if not a.smoke:
        entries = json.loads((source / "manifest.json").read_bytes())
        if len(entries) != len(TASKS) * metadata["per_task"]:
            raise ValueError("Incomplete BC manifest")
        bc_seeds = {entry["seed"] for entry in entries}
        for r in range(1, a.rounds + 1):
            base, count = (
                (9_000_000, a.validation)
                if r == 1
                else (5_000_000 + r * 40000, a.student_per_task)
            )
            for task_id in range(len(TASKS)):
                first = base + task_id * 10000
                if not bc_seeds.isdisjoint(range(first, first + count)):
                    raise ValueError("BC seeds overlap rollout or validation seeds")
    use_camera_aug = (a.profile in ("visual_dr", "sim2real", "stress")
                      and metadata.get("format_version", 1) == 1 and not a.smoke)
    member_seeds = [a.seed + i * 10_000_000 for i in range(a.members)]
    spec = {
        "member_seeds": member_seeds,
        "cached_bc_camera_augmentation": use_camera_aug,
        **vars(a),
        "data": str(source),
        "output": str(out),
        "sampler": SAMPLER_VERSION,
        "version": VERSION,
        "recipe_sha256": hashlib.sha256(recipe).hexdigest(),
    }
    if not a.smoke:
        spec["manifest_sha256"] = hashlib.sha256(
            (source / "manifest.json").read_bytes()
        ).hexdigest()
    if a.replay_start > 2:
        parent = out / "checkpoints" / f"round-{a.replay_start-1:02d}.pt"
        spec["parent_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
        if not (out / "latest.pt").exists():
            raise ValueError("Continuation requires the parent optimizer and actor in latest.pt")
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Output belongs to a different training recipe")
    config.write_text(json.dumps(spec, indent=2))
    latest = out / "latest.pt"
    models = torch.nn.ModuleList()
    for seed in member_seeds:
        torch.manual_seed(seed)
        models.append(MultitaskPolicy(pretrained=not latest.exists()).to(
            device="cuda", memory_format=torch.channels_last
        ))
    optimizers = [optimizer(m) for m in models]

    def weights():
        if a.members == 1:
            return {"actor": models[0].state_dict()}
        return {"actors": [m.state_dict() for m in models], "switch_seed": a.seed}

    def full_state(state):
        opts = [opt.state_dict() for opt in optimizers]
        return dict(**state, best=best, optimizer=opts[0] if a.members == 1 else opts,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    elapsed=time.monotonic() - start)

    done, best, bc_done = 0, -1.0, 0
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        actors = [ck["actor"]] if a.members == 1 else ck["actors"]
        opts = [ck["optimizer"]] if a.members == 1 else ck["optimizer"]
        for model, opt, state, opt_state in zip(models, optimizers, actors, opts, strict=True):
            model.load_state_dict(state)
            opt.load_state_dict(opt_state)
        bc_done = ck.get("bc_done", 0)
        done, best = ck["round"], ck["best"]
        if not a.replay_start-1 <= done <= a.rounds and a.replay_start > 2:
            raise ValueError("Incompatible checkpoint round")
        if a.replay_start > 2 and done == a.replay_start-1:
            origin = torch.load(parent, weights_only=True, map_location="cpu")
            originals = [origin["actor"]] if a.members == 1 else origin["actors"]
            if origin["round"] != done or any(
                not torch.equal(v, current[k])
                for old, current in zip(originals, actors, strict=True) for k, v in old.items()
            ):
                raise ValueError("Starting weights differ from the pinned parent")
            del origin
        start -= ck["elapsed"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck, actors, opts, state, opt_state
        if done == a.rounds:
            return

    def bc_files(task):
        return [
            (source / task / f"{i:04d}.npz", out / "bc" / task / f"{i:04d}.npy")
            for i in range(a.bc_per_task)
        ]

    seeds = {t: None for t in TASKS}
    if use_camera_aug:
        import cv2
        cv2.setNumThreads(1)
        for t in TASKS:
            subset = sorted((e for e in entries if e["task"] == t), key=lambda e: e["index"])
            seeds[t] = [None if e["nominal_visuals"] else e["seed"] for e in subset[:a.bc_per_task]]
        (out / "bc-camera-seeds.json").write_text(json.dumps(seeds))
    with ThreadPoolExecutor(5) as io:
        bc = {t: WindowPool(list(io.map(prepare_bc, bc_files(t))), camera_seeds=seeds[t],
                            camera_profile=a.profile) for t in TASKS}
    epoch_steps = math.ceil(sum(len(s.rows) for s in bc.values()) / 64)
    total_bc = a.bc_epochs * epoch_steps
    decay_steps = a.bc_decay_epochs * epoch_steps
    if a.smoke:
        total_bc = decay_steps = 3
    log(
        out,
        stage="prepared",
        samples={t: len(p.rows) for t, p in bc.items()},
        seconds=time.monotonic() - start,
    )

    def job(r, t, i, validation=False):
        base = 9_000_000 if validation else 5_000_000 + r * 40000
        seed = base + TASKS.index(t) * 10000 + i
        path = None if validation else out / f"round-{r:02d}" / t / f"{seed}.npy"
        return (
            t,
            seed,
            path,
            False if validation else not a.native,
            17 if a.smoke else None,
            a.budget,
            a.validation_profile if validation else a.profile,
        )

    def corrections(rounds, indices):
        return {
            t: WindowPool(
                [job(r, t, i)[2] for r in rounds for i in indices],
                prioritize_corrections=True,
            )
            for t in TASKS
        }

    def collect_train(r, collector, policy):
        past = corrections(range(a.replay_start, r), range(a.student_per_task)) if r > a.replay_start else None
        size = a.block * len(TASKS)
        updates = a.updates // (a.student_per_task // a.block)

        def learn(block):
            begin = block * a.block
            current = corrections([r], range(begin, begin + a.block))
            mix = (
                [(32, current), (16, past), (16, bc)]
                if past
                else [(32, current), (32, bc)]
            )
            return train_steps(
                models,
                optimizers,
                mix,
                updates,
                [seed + 10000 * r + block for seed in member_seeds],
                (r - 2) * a.updates + updates * block,
                (a.rounds - 1) * a.updates,
                coefficients=a.coefficients,
                fixed_lr=a.head_lr,
            )

        todo = []
        positions = {}
        counts = [0] * (a.student_per_task // a.block)
        for i in range(a.student_per_task):
            for t in TASKS:
                request = job(r, t, i)
                _, seed, path, *_ = request
                positions[seed] = i // a.block
                path.parent.mkdir(exist_ok=True, parents=True)
                if path.exists():
                    with np.load(path.with_suffix(".npz")) as z:
                        row = json.loads(str(z["row"]))
                    if (
                        row["seed"] != seed
                        or row["task"] != t
                        or (a.members == 3) != ("member_ids" in row)
                        or row["version"] != VERSION
                        or row["domain"]["profile"] != a.profile
                        or row["reason"] not in ("success", "fall", "timeout")
                        or row["small"] != request[3]
                        or row["limit"] != request[4]
                        or row["budget"] != a.budget
                        or row["sampler"] != SAMPLER_VERSION
                        or not path.with_suffix(".rgb").exists()
                    ):
                        raise ValueError(f"Incompatible correction {path}")
                    counts[i // a.block] += 1
                else:
                    todo.append(request)

        futures = []
        mark = time.monotonic()
        completed = 0

        with ThreadPoolExecutor(1) as trainer:

            def finish(row):
                nonlocal completed
                if row is not None:
                    counts[positions[row["seed"]]] += 1
                    completed += 1
                while len(futures) < len(counts) and counts[len(futures)] == size:
                    futures.append(trainer.submit(learn, len(futures)))
                for f in futures:
                    if f.done():
                        f.result()
                if row and sum(counts) % 60 == 0:
                    log(
                        out,
                        stage="collect",
                        round=r,
                        episodes=sum(counts),
                        episodes_per_second=completed / (time.monotonic() - mark),
                        trained_blocks=sum(f.done() for f in futures),
                    )

            finish(None)
            rows = collector.collect(todo, policy, finish, streams=a.streams)
            if len(futures) != len(counts):
                raise RuntimeError("Missing training blocks")
            for i, f in enumerate(futures):
                log(out, stage="update", round=r, block=i, **f.result())
        log(
            out,
            stage="rollouts",
            round=r,
            generated=len(rows),
            inference_batches=policy.counts,
            saved_windows=sum(row["saved"] for row in rows),
            timeouts=sum(row["reason"] == "timeout" for row in rows),
        )

    if done == 0 and bc_done < total_bc:

        def bc_progress(steps, elapsed, lr, losses):
            log(out, stage="bc_progress", steps=steps, total=total_bc, lr=lr,
                member_losses=losses, remaining_seconds=(total_bc - steps) * elapsed / (steps-bc_done))
            if steps % 1000 == 0 or steps == total_bc:
                save(latest, full_state(dict(**weights(), round=0, bc_done=steps)))

        log(
            out,
            stage="bc",
            **train_steps(
                models, optimizers, [(64, bc)], total_bc, member_seeds, 0, decay_steps,
                bc=True, progress=bc_progress, coefficients=a.coefficients, skip=bc_done,
            ),
        )
    torch.cuda.empty_cache()
    # The ensemble uses a single-request graph per selected member. It gains
    # nothing from waiting for other workers to form a larger batch.
    wait_ms = 0 if a.members == 3 else 1.5
    with ParallelCollector(max(a.streams, a.validation_streams), a.workers, wait_ms) as collector:
        snapshot = deepcopy(models).eval().requires_grad_(False)
        if a.members == 3:
            from so101.trainer.ensemble import EnsemblePolicy
            policy = EnsemblePolicy(snapshot, a.seed, graphs=not a.no_graphs)
        else:
            policy = BatchPolicy(snapshot[0], graphs=not a.no_graphs)
        for r in range(done + 1, a.rounds + 1):
            mark = time.monotonic()
            if r > 1:
                policy.counts.clear()
                collect_train(r, collector, policy)
                snapshot.load_state_dict(models.state_dict())
                torch.cuda.synchronize()
                # Give the native-resolution Vulkan renderers the allocator's
                # unused training blocks before increasing simulator count.
                if a.validation_streams > a.streams:
                    torch.cuda.empty_cache()
            tests = [job(r, t, i, True) for i in range(a.validation) for t in TASKS]
            val_start = time.monotonic()
            results = collector.collect(tests, policy, streams=a.validation_streams)
            val_duration = time.monotonic() - val_start
            scores = {
                t: sum(x["task"] == t and x["reason"] == "success" for x in results)
                / a.validation
                for t in TASKS
            }
            (out / f"validation-{r:02d}.json").write_text(json.dumps(results, indent=2))
            macro = sum(scores.values()) / len(TASKS)
            state = dict(**weights(), round=r, scores=scores)
            if macro > best:
                best = macro
                save(out / "best.pt", state)
            save(latest, full_state(state))
            pinned = out / "checkpoints" / f"round-{r:02d}.pt"
            pinned.parent.mkdir(exist_ok=True)
            if not pinned.exists():
                pinned.hardlink_to(latest)
            log(
                out,
                stage="validation",
                round=r,
                scores=scores,
                validation_seconds=val_duration,
                round_seconds=time.monotonic() - mark,
                total_seconds=time.monotonic() - start,
            )
    log(out, stage="complete", seconds=time.monotonic() - start, best=best)


if __name__ == "__main__":
    main(options())
