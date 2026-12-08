"""GRPO training loop (PEAR recipe) on the groups produced by craftax_rl.rollout.

One process per trainer GPU. Each step, rank 0 takes the oldest `groups_per_step` ready groups, drops groups that
started more than `max_staleness` weight versions ago, drops groups whose returns are all equal (DAPO filter), and
splits the remaining episodes over the processes by token count. Every process accumulates its episodes' gradients;
gradients are summed across processes and every process takes the same AdamW step. Rank 0 then sends the new
weights to the engines, appends a row to runs/<run>/metrics.jsonl (charted by the viewer), and prunes old episodes.

python -m craftax_rl.train --run rl-001 --gpus 2,3 --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
"""
import argparse
import datetime
import json
import os
import shutil
import statistics
import threading
import time
from pathlib import Path

import httpx
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .trainer import Trainer, group_advantages
from .credit import turn_advantages


def load_meta(d):
    try:
        return json.loads((Path(d) / "meta.json").read_text())
    except (OSError, ValueError):
        return None


def push_weights(endpoints, path, version):
    errors = []

    def one(e):
        try:
            r = httpx.post(e.rstrip("/") + "/weights", json={"path": str(path), "version": version}, timeout=600)
            if r.status_code != 200:
                errors.append(f"{e}: {r.text[:200]}")
        except httpx.HTTPError as exc:
            errors.append(f"{e}: {exc}")

    threads = [threading.Thread(target=one, args=(e,)) for e in endpoints]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def engine_generated(endpoints):
    total = 0
    for e in endpoints:
        try:
            total += httpx.get(e.rstrip("/") + "/stats", timeout=10).json()["generated"]
        except (httpx.HTTPError, ValueError, KeyError):
            pass
    return total


def plan_step(args, trainer, run_dir):
    """Rank 0: choose this step's episodes. Returns (work, info) or None if not enough groups are ready."""
    ready = sorted((run_dir / "groups" / "ready").glob("g*.json"))
    if len(ready) < args.groups_per_step:
        return None
    chosen = ready[:args.groups_per_step]
    work, info = [], dict(groups=len(chosen), kept_groups=0, eligible_episodes=0, dropped_filter=0, dropped_stale=0, metas=[], staleness=[])
    for f in chosen:
        g = json.loads(f.read_text())
        metas = [load_meta(d) for d in g["dirs"]]
        info["metas"] += [m for m in metas if m]
        stale = trainer.version - g["version_start"]
        dest = "done"
        mixed = False
        if args.credit == "turn":
            # Version_start alone misses weight changes during a long episode.
            for directory in g["dirs"]:
                record = torch.load(Path(directory) / "rollout.pt", map_location="cpu", weights_only=False)
                versions = record["versions"]
                mixed |= not bool(versions.numel()) or bool((versions != trainer.version).any())
        if stale > args.max_staleness or mixed:
            info["dropped_stale"] += 1
            dest = "stale"
        else:
            info["eligible_episodes"] += len(g["dirs"])
            if args.credit == "turn":
                rewards = []
                for directory in g["dirs"]:
                    rows = [json.loads(line) for line in (Path(directory) / "steps.jsonl").read_text().splitlines()]
                    rewards.append([row["reward"] + row.get("penalty", 0.0) for row in rows])
                advs = turn_advantages(rewards, args.gamma)
                if not any(a != 0 for episode in advs for a in episode):
                    advs = None
            else:
                advs = group_advantages(g["returns"])
            if advs is None:
                info["dropped_filter"] += 1
                dest = "filtered"
            else:
                info["kept_groups"] += 1
                info["staleness"].append(stale)
                for d, a in zip(g["dirs"], advs):
                    rec_path = Path(d) / "rollout.pt"
                    work.append(dict(path=str(rec_path), adv=a, group=g["group"],
                                     tokens=os.path.getsize(rec_path)))
        (run_dir / "groups" / dest).mkdir(exist_ok=True)
        f.replace(run_dir / "groups" / dest / f.name)
    return work, info


def split_work(work, n):
    """Greedy balance by record size (a proxy for tokens)."""
    shares = [[] for _ in range(n)]
    loads = [0] * n
    for w in sorted(work, key=lambda w: -w["tokens"]):
        k = loads.index(min(loads))
        shares[k].append(w)
        loads[k] += w["tokens"]
    return shares


def prune(args, run_dir, consumed_groups):
    """Keep every `keep_every`-th group for the viewer; delete the rest of the consumed episodes."""
    for gid in consumed_groups:
        keep = gid % args.keep_every == 0
        for d in run_dir.glob(f"g{gid:06d}-r*"):
            if keep:
                (d / "rollout.pt").unlink(missing_ok=True)
            else:
                shutil.rmtree(d, ignore_errors=True)


def worker(rank, world, args):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(args.port))
    gpu = int(args.gpus.split(",")[rank])
    torch.cuda.set_device(gpu)
    # Ranks wait in a collective while rank 0 waits for groups, which can take far longer than NCCL's default 10 min.
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", gpu),
                            timeout=datetime.timedelta(hours=24))
    trainer = Trainer(args.model, f"cuda:{gpu}", lr=args.lr, chunk_tokens=args.chunk_tokens)
    run_dir = Path(args.out) / args.run
    ckpt_dir = Path(args.checkpoints) / args.run
    weights_dir = Path(args.weights_dir) / args.run
    endpoints = args.endpoints.split(",")
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "groups" / "ready").mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        trainer.load_state(latest)
        if rank == 0:
            print(f"resumed at version {trainer.version}", flush=True)
    if rank == 0 and trainer.version > 0:
        path = trainer.export(weights_dir)
        print("push", push_weights(endpoints, path, trainer.version) or "ok", flush=True)
    episodes_total = 0
    last_gen, last_time = engine_generated(endpoints) if rank == 0 else 0, time.time()
    while True:
        # Rank 0 plans; everyone receives the plan.
        box = [None]
        if rank == 0:
            plan = plan_step(args, trainer, run_dir)
            while plan is None:
                time.sleep(5)
                plan = plan_step(args, trainer, run_dir)
            work, info = plan
            box = [dict(shares=split_work(work, world), info={k: v for k, v in info.items() if k != "metas"},
                        metas=info["metas"])]
        dist.broadcast_object_list(box, src=0)
        shares, info, metas = box[0]["shares"], box[0]["info"], box[0]["metas"]
        # Every rank sees the same empty plan. AdamW on zero gradients would still
        # decay weights and advance the version, despite having no learning signal.
        if not any(shares):
            if rank == 0:
                print("all groups filtered or stale; no optimizer update", flush=True)
            continue
        t0 = time.time()
        mine = shares[rank]
        recs = {w["path"]: torch.load(w["path"], weights_only=False) for w in mine}
        n_local = torch.tensor([sum(int(r["sampled"].sum()) for r in recs.values())], device=f"cuda:{gpu}")
        t_load = time.time() - t0
        dist.all_reduce(n_local)
        # Turn REINFORCE sums token log probabilities and averages trajectories.
        # Token-count normalization would change the objective with reply length.
        norm = max(1, info["eligible_episodes"] if args.credit == "turn" else int(n_local))
        t_wait = time.time() - t0 - t_load
        sums = torch.zeros(7, device=f"cuda:{gpu}", dtype=torch.float64)  # see the unpacking below
        for w in mine:
            try:
                st = trainer.episode(recs[w["path"]], w["adv"], norm, backward=True)
            except torch.OutOfMemoryError as exc:
                # episode() accumulates chunk gradients into the master weights.
                # Skipping here would apply an unknown partial episode with the
                # original normalization. Fail the distributed step instead.
                raise RuntimeError(
                    f"rank {rank}: OOM on {w['path']}; optimizer step aborted. "
                    "Resume from the last checkpoint after reducing chunk size "
                    "and recovering the claimed groups as documented in README.md."
                ) from exc
            sums[:6] += torch.tensor([st["tokens"], st["sampled"], st["entropy"], st["logp_diff"], st["loss"],
                                      st["rounds"]], device=sums.device, dtype=torch.float64)
        del recs
        t1 = time.time()
        dist.all_reduce(sums)
        t2 = time.time()
        trainer.all_reduce_grads()
        t3 = time.time()
        grad_norm = trainer.step()
        train_time = time.time() - t0
        print(f"rank {rank} step {trainer.version}: load {t_load:.1f}s, wait {t_wait:.1f}s, episodes {t1 - t0 - t_load - t_wait:.1f}s "
              f"({len(mine)} eps), wait {t2 - t1:.1f}s, grad all-reduce {t3 - t2:.1f}s, optimizer {time.time() - t3:.1f}s",
              flush=True)
        if rank == 0:
            path = trainer.export(weights_dir)
            errors = push_weights(endpoints, path, trainer.version)
            if errors:
                print("weight push errors:", errors, flush=True)
            if trainer.version % args.save_every == 0:
                trainer.save_state(ckpt_dir / "latest.tmp")
                (ckpt_dir / "latest.tmp").replace(latest)
            gen, nowt = engine_generated(endpoints), time.time()
            tokens, sampled, entropy, diff, loss, trained_rounds, skipped = sums.tolist()
            episodes_total += len(metas)
            rounds = sum(m["steps"] for m in metas) or 1
            row = dict(credit=args.credit, gamma=args.gamma, step=trainer.version, version=trainer.version, time=nowt, step_seconds=nowt - last_time,
                       train_seconds=train_time, groups=info["groups"], kept_groups=info["kept_groups"],
                       dropped_filter=info["dropped_filter"], dropped_stale=info["dropped_stale"],
                       episodes=len(metas), episodes_total=episodes_total,
                       return_mean=statistics.mean(m["rl_return"] for m in metas) if metas else None,
                       return_max=max(m["rl_return"] for m in metas) if metas else None,
                       env_return_mean=statistics.mean(m["episode_return"] for m in metas) if metas else None,
                       achievements_mean=statistics.mean(len(m["achievements"]) for m in metas) if metas else None,
                       length_mean=statistics.mean(m["steps"] for m in metas) if metas else None,
                       length_max=max(m["steps"] for m in metas) if metas else None,
                       forced_rate=-sum(m.get("penalty_total", 0.0) for m in metas) / rounds,
                       invalid_action_rate=(sum(m["invalid_actions"] for m in metas) / rounds
                                            if metas and all("invalid_actions" in m for m in metas) else None),
                       invalid_loop_episodes=sum(m.get("end_reason") == "invalid_reply_loop" for m in metas),
                       think_tokens_mean=sampled / max(1, trained_rounds), skipped_oom=skipped,
                       loss=loss, grad_norm=grad_norm, logp_diff=diff / max(1, sampled), entropy=entropy / max(1, sampled),
                       train_tokens=tokens, train_tok_s=tokens / max(1e-6, train_time),
                       rollout_tok_s=(gen - last_gen) / max(1e-6, nowt - last_time),
                       staleness_mean=statistics.mean(info["staleness"]) if info["staleness"] else None,
                       staleness_max=max(info["staleness"]) if info["staleness"] else None)
            last_gen, last_time = gen, nowt
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"step {trainer.version}: return {row['return_mean']}, kept {info['kept_groups']}/{info['groups']} "
                  f"groups, {tokens:,.0f} tokens in {train_time:.0f} s ({row['train_tok_s']:,.0f}/s), "
                  f"grad norm {grad_norm:.3f}, |dlogp| {row['logp_diff']:.4f}", flush=True)
            prune(args, run_dir, sorted({m["group"] for m in metas if "group" in m}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--credit", choices=("episode", "turn"), default="episode")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gpus", default="3", help="trainer GPUs, comma-separated")
    parser.add_argument("--endpoints", required=True)
    parser.add_argument("--model", default="/data/models/Qwen3.5-0.8B")
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--max-staleness", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--chunk-tokens", type=int, default=16384)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--keep-every", type=int, default=10, help="keep 1 in N groups on disk for the viewer")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--checkpoints", default="/data/craftax-rl/checkpoints")
    parser.add_argument("--weights-dir", default="/dev/shm/craftax_rl")
    parser.add_argument("--port", type=int, default=29511)
    args = parser.parse_args()
    if not 0 <= args.gamma <= 1:
        parser.error("--gamma must be between zero and one")
    if args.max_staleness is None:
        args.max_staleness = 0 if args.credit == "turn" else 4
    if args.credit == "turn" and args.max_staleness != 0:
        parser.error("turn REINFORCE requires --max-staleness 0")
    # Bind an objective to a run before workers start; legacy runs are episode mode.
    run_dir = Path(args.out) / args.run
    config = run_dir / "objective.json"
    objective = dict(credit=args.credit, gamma=args.gamma)
    if config.exists():
        if json.loads(config.read_text()) != objective:
            parser.error("objective differs from this run; use a new --run")
    else:
        if args.credit != "episode" and (run_dir.exists() and any(run_dir.iterdir()) or
                (Path(args.checkpoints) / args.run / "latest.pt").exists()):
            parser.error("turn credit requires a fresh run")
        run_dir.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(objective, indent=2) + "\n")
    world = len(args.gpus.split(","))
    mp.spawn(worker, args=(world, args), nprocs=world, join=True)


if __name__ == "__main__":
    main()
