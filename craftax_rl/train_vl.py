"""Streaming training loop for Qwen3-VL on one trainer GPU (shareddoc.md sections 5, 6 and 8).

Each step takes the next ready block of every live game (one block per game, up to --games-per-step), trains them
(trainer_vl.StreamTrainer.block), takes one optimizer step, exports the bf16 weights to /dev/shm and pushes them to the
engines, then appends a row to runs/<run>/metrics.jsonl (charted by the viewer). Blocks come from
craftax_rl.rollout_stream; consumed block JSONs move to blocks/done/ and their records are deleted.

python -m craftax_rl.train_vl --run vl-001 --gpu 3 --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from . import curriculum
from .train import engine_generated, push_weights
from .records import game_rounds
from .trainer_vl import StreamTrainer, malloc_trim


def scored_input(info):
    return dict(annotate=bool(info.get("annotate")), thinking_done=bool(info.get("thinking_done")))


def scan(blocks, trainer, require_scored):
    """Next trainable block per game, plus end markers that can be applied now. Moves unusable blocks aside.

    With require_scored a block waits for its blocks/scored/ file from craftax_rl.reward_stage (made from its current
    input) and takes its rewards from it. A block that starts after the rounds the trainer holds for its game (a game
    it did not follow from the start) gets `rebuild_from` set: the rounds in between are rebuilt before training."""
    by_game, ends = {}, []
    for f in sorted((blocks / "ready").glob("*.json")):
        try:
            info = json.loads(f.read_text())
        except ValueError:
            continue
        info["file"] = str(f)
        (ends if info.get("end") else by_game.setdefault(info["gid"], [])).append(info)
    # A game's blocks appear and are consumed in order, so its lowest waiting block is the next one.
    nxt = {}
    for gid, infos in by_game.items():
        expected = trainer.position(gid)
        infos.sort(key=lambda i: i["from_round"])
        head = infos[0]
        model_round = head.get("model_from_round", head["from_round"])
        if model_round < expected:
            for i in infos:
                Path(i["file"]).replace(blocks / "orphan" / Path(i["file"]).name)
            continue
        if head.get("annotate") and not head.get("thinking_done"):
            continue  # waiting for craftax_rl.annotate_vl to add the thinking reward
        if require_scored or head.get("scene"):
            try:
                scored = json.loads((blocks / "scored" / Path(head["file"]).name).read_text())
            except (OSError, ValueError):
                continue
            if scored.get("input") != scored_input(head):
                continue
            if head.get("scene"):
                if "advantages" not in scored:
                    continue
                head["advantages"] = scored["advantages"]
            head.update(rewards=scored["rewards"], parts=scored["parts"], reward_rules=scored.get("reward_rules"),
                        reward_error=scored.get("error"))
        head["rebuild_from"] = expected if model_round > expected else None
        nxt[gid] = head
    return nxt, [e for e in ends if e["gid"] not in by_game]


def rebuild(trainer, info, run_dir, blocks):
    """Bring the trainer's copy of the block's game up to the block's first round from recorded blocks; False (block
    moved to orphan/) if those rounds are not recorded or do not fit on the GPU."""
    source_run = Path(info.get("source_run", run_dir))
    recs = game_rounds(source_run, info.get("source_gid", info["gid"]), info["rebuild_from"], info.get("model_from_round", info["from_round"]))
    try:
        if recs is None:
            raise FileNotFoundError("earlier rounds not recorded")
        return trainer.rebuild_game(info["gid"], recs)
    except (FileNotFoundError, torch.OutOfMemoryError) as exc:
        torch.cuda.empty_cache()
        trainer.end_game(info["gid"])
        print(f"{info['gid']} block {info['block']}: cannot rebuild rounds {info['rebuild_from']}-"
              f"{info['from_round']} ({type(exc).__name__}: {str(exc)[:200]}); block orphaned", flush=True)
        Path(info["file"]).replace(blocks / "orphan" / Path(info["file"]).name)
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
    ap.add_argument("--games-per-step", type=int, default=24)
    ap.add_argument("--min-games", type=int, default=12, help="after --max-wait, train with this many blocks")
    ap.add_argument("--max-wait", type=float, default=600.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--chunk-tokens", type=int, default=4096, help="trainer piece size (whole rounds)")
    ap.add_argument("--reuse", type=int, default=2,
                    help="passes over each batch of blocks, with an optimizer step after each (rollout reuse)")
    ap.add_argument("--clip", type=float, default=0.2,
                    help="PPO clip range of the importance weight p_trainer/p_sampler per token; 0 = no correction")
    ap.add_argument("--require-scored", action=argparse.BooleanOptionalAction, default=True,
                    help="train a block only with its rewards from craftax_rl.reward_stage (blocks/scored/)")
    ap.add_argument("--replay-per-step", type=int, default=4,
                    help="at most this many replayed blocks (scripts/queue_replay.py) per step")
    ap.add_argument("--save-every", type=int, default=5,
                    help="checkpoint (fp32 master + bf16 moments, ~70 GB, background) every N steps; 0 = never")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--checkpoints", default="/data/craftax-rl/checkpoints")
    ap.add_argument("--weights-dir", default="/dev/shm/craftax_rl")
    args = ap.parse_args()

    run_dir = Path(args.out).resolve() / args.run
    blocks = run_dir / "blocks"
    for sub in ("ready", "done", "data", "orphan", "scored"):
        (blocks / sub).mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoints) / args.run
    weights_dir = Path(args.weights_dir) / args.run
    endpoints = args.endpoints.split(",")

    t0 = time.time()
    trainer = StreamTrainer(args.model, f"cuda:{args.gpu}", lr=args.lr, chunk_tokens=args.chunk_tokens, clip=args.clip)
    episodes_total, ends_seen = 0, []   # games ended (final block or end marker)
    if (ckpt_dir / "latest" / "index.json").exists():
        # Weights and optimizer resume; live games do not (their carries are gone), so their later blocks get orphaned
        # and the run continues with new games.
        trainer.load_checkpoint(ckpt_dir)
        path = trainer.export(weights_dir)
        print(f"resumed at version {trainer.version}, lr {args.lr:g}; push",
              push_weights(endpoints, path, trainer.version) or "ok", flush=True)
        rows = (run_dir / "metrics.jsonl").read_text().splitlines() if (run_dir / "metrics.jsonl").exists() else []
        episodes_total = json.loads(rows[-1]).get("episodes_total", 0) if rows else 0
    print(f"trainer up in {time.time() - t0:.0f} s on GPU {args.gpu}, lr {args.lr:g}, reuse x{args.reuse}, "
          f"clip {args.clip:g}, {'scored rewards' if args.require_scored else 'play-time rewards'}", flush=True)
    last_gen, last_time = engine_generated(endpoints), time.time()
    mem_log = run_dir / "trainer_memory.jsonl"   # GPU memory after every block
    last_save = trainer.version
    curriculum.register_service(run_dir, "train_vl")

    while True:
        waited = time.time()
        while True:
            nxt, ends = scan(blocks, trainer, args.require_scored)
            for e in ends:
                trainer.end_game(e["gid"])
                Path(e["file"]).replace(blocks / "done" / Path(e["file"]).name)
                ends_seen.append(e["gid"])
            replays = sorted((i for i in nxt.values() if i.get("replay")), key=lambda i: i["time"])
            live = sorted((i for i in nxt.values() if not i.get("replay")), key=lambda i: i["time"])
            replays = replays[:min(args.replay_per_step, args.games_per_step)]
            chosen = replays + live[:args.games_per_step - len(replays)]
            if len(chosen) >= args.games_per_step or (len(chosen) >= args.min_games and time.time() - waited > args.max_wait):
                break
            time.sleep(2)
        t_start = time.time()
        rebuilt = [0, 0]
        for info in [i for i in chosen if i["rebuild_from"] is not None]:
            done_rebuild = rebuild(trainer, info, run_dir, blocks)
            if done_rebuild:
                rebuilt = [a + b for a, b in zip(rebuilt, done_rebuild)]
            else:
                chosen.remove(info)
        t_rebuild = time.time() - t_start
        recs = {i["gid"]: torch.load(i["path"], weights_only=False) for i in chosen}
        norm = max(1, sum(int(r["sampled"].sum()) for r in recs.values()))
        t_load = time.time() - t_start
        # Rollout reuse: every pass trains the whole batch and ends with an optimizer step; only the last pass
        # extends the games (StreamTrainer.block(final=True)).
        passes, failed, stale, dropped, peak = [], 0, [], set(), 0.0
        t_blocks = t_reuse = t_opt = t_push = 0.0
        for n_pass in range(args.reuse):
            final = n_pass == args.reuse - 1
            sums = dict(tokens=0, sampled=0, seen=0, trained=0, entropy=0.0, logp_diff=0.0, loss=0.0, clipped=0)
            t_pass = time.time()
            for info in chosen:
                if info["gid"] in dropped:
                    continue
                rec = recs[info["gid"]]
                torch.cuda.reset_peak_memory_stats(trainer.device)
                try:
                    st = trainer.block(rec, info.get("advantages", info["rewards"]), norm, final=final)
                except torch.OutOfMemoryError as exc:
                    torch.cuda.empty_cache()
                    where = (f"out of memory on {info['gid']} block {info['block']} "
                             f"({int(rec['round_start'][-1]):,} stream tokens)")
                    if final:
                        print(f"{where}; game dropped: {str(exc)[:400]}", flush=True)
                        trainer.end_game(info["gid"])
                        dropped.add(info["gid"])
                        failed += 1
                    else:
                        print(f"{where} in reuse pass {n_pass + 1}; block skipped in this pass", flush=True)
                    continue
                finally:
                    gib = 2 ** 30
                    peak = max(peak, torch.cuda.max_memory_allocated(trainer.device) / gib)
                    with mem_log.open("a") as f:
                        f.write(json.dumps(dict(step=trainer.version + 1, reuse_pass=n_pass + 1, gid=info["gid"],
                                                block=info["block"], block_start=int(rec["round_start"][0]),
                                                stream_tokens=int(rec["round_start"][-1]),
                                                alloc_gib=torch.cuda.memory_allocated(trainer.device) / gib,
                                                peak_gib=torch.cuda.max_memory_allocated(trainer.device) / gib,
                                                reserved_gib=torch.cuda.memory_reserved(trainer.device) / gib)) + "\n")
                for k in sums:
                    sums[k] += st[k]
                if final:
                    if len(rec["versions"]) and not info.get("replay"):
                        stale.append(trainer.version - int(rec["versions"].min()))
                    if info["last"]:
                        trainer.end_game(info["gid"])
            if final:
                t_blocks = time.time() - t_pass
            else:
                t_reuse += time.time() - t_pass
            t0_opt = time.time()
            sums["grad_norm"] = trainer.step()
            malloc_trim()
            t_opt += time.time() - t0_opt
            t0_push = time.time()
            trainer.publish(weights_dir, lambda path, version: report_push(push_weights(endpoints, path, version)))
            t_push += time.time() - t0_push
            passes.append(sums)
        del recs
        sums, first = passes[-1], passes[0]
        grad_norm = sums["grad_norm"]
        # The block records stay in blocks/data/: a later trainer can rebuild a game from them. The done JSON keeps
        # the rewards the block was trained with.
        for info in chosen:
            src = Path(info["file"])
            tmp = blocks / "done" / (src.name + ".tmp")
            tmp.write_text(json.dumps({k: v for k, v in info.items() if k != "file"}))
            tmp.replace(blocks / "done" / src.name)
            src.unlink(missing_ok=True)
        if args.save_every and trainer.version // args.save_every > last_save // args.save_every:
            trainer.save_checkpoint(ckpt_dir)
            last_save = trainer.version

        rounds = [r for i in chosen for r in range(i["rounds"])]
        n = max(1, len(rounds))
        flat = lambda key: [x for i in chosen for x in i[key]]
        names = sorted({p for i in chosen for p in i["parts"]})
        parts = {p: sum(x for i in chosen for x in i["parts"].get(p, [])) for p in names}
        gen, now = engine_generated(endpoints), time.time()
        episodes_total += sum(bool(i["last"]) for i in chosen) + len(ends_seen)
        ends_seen.clear()
        row = dict(step=trainer.version, episodes_total=episodes_total, version=trainer.version, time=now, step_seconds=now - last_time,
                   train_seconds=now - t_start, load_s=t_load, blocks_s=t_blocks, optimizer_s=t_opt, export_push_s=t_push,
                   blocks=len(chosen), failed_blocks=failed, rounds=len(rounds),
                   games_ended=sum(bool(i["last"]) for i in chosen),
                   scene_rounds=sum(i["rounds"] for i in chosen if i.get("scene")),
                   scene_starts=sum(i["from_round"] == 0 for i in chosen if i.get("scene")),
                   fresh_starts=sum(i["from_round"] == 0 for i in chosen if not i.get("scene") and not i.get("replay")),
                   rl_reward_per_round=sum(flat("rewards")) / n,
                   **{f"{p}_per_round": v / n for p, v in parts.items()},
                   nonzero_rounds=sum(1 for x in flat("rewards") if x != 0) / n,
                   annotated_blocks=sum(bool(i.get("thinking_done")) for i in chosen),
                   thinking_per_annotated_round=(sum(sum(i["parts"].get("thinking", [])) for i in chosen)
                                                 / max(1, sum(i["rounds"] for i in chosen if i.get("thinking_done")))),
                   invalid_rate=sum(not v for v in flat("valid")) / n,
                   no_effect_rate=sum(flat("no_effect")) / n,
                   noop_rate=sum(a == "NOOP" for a in flat("actions")) / n,
                   forced_rate=sum(flat("forced")) / n,
                   achievements=sum(len(a) for a in flat("achievements")),
                   tokens=sums["tokens"], sampled=sums["sampled"], trained_tokens=sums["trained"],
                   loss=sums["loss"], grad_norm=grad_norm, logp_diff=sums["logp_diff"] / max(1, sums["seen"]),
                   entropy=sums["entropy"] / max(1, sums["seen"]),
                   reuse=args.reuse, reuse_s=t_reuse, reuse_tokens=sum(p["tokens"] for p in passes[:-1]),
                   loss_first=first["loss"], grad_norm_first=first["grad_norm"],
                   logp_diff_first=first["logp_diff"] / max(1, first["seen"]) if first["seen"] else None,
                   train_tok_s=sum(p["tokens"] for p in passes) / max(1e-6, t_blocks + t_reuse),
                   rollout_tok_s=(gen - last_gen) / max(1e-6, now - last_time),
                   staleness_mean=statistics.mean(stale) if stale else None, staleness_max=max(stale) if stale else None,
                   clip_frac=sums["clipped"] / max(1, sums["trained"]),
                   clip_frac_first=first["clipped"] / max(1, first["trained"]),
                   rebuild_rounds=rebuilt[0], rebuild_tokens=rebuilt[1], rebuild_s=t_rebuild,
                   replay_blocks=sum(bool(i.get("replay")) for i in chosen),
                   reward_errors=sum(bool(i.get("reward_error")) for i in chosen),
                   live_games=len(trainer.games), rss_gb=_rss_gb(), gpu_peak_gb=peak)
        last_gen, last_time = gen, now
        with (run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        reuse = (f", reuse x{args.reuse} +{t_reuse:.0f} s ({row['reuse_tokens']:,} tokens), grad norm first pass "
                 f"{first['grad_norm']:.3f}, |dlogp| first pass {row['logp_diff_first'] or 0:.4f}"
                 if args.reuse > 1 else "")
        print(f"step {trainer.version}: {len(chosen)} blocks, {len(rounds)} rounds, reward/round "
              f"{row['rl_reward_per_round']:+.3f}, {sums['tokens']:,} tokens ({sums['trained']:,} trained) in "
              f"{t_blocks:.0f} s, optimizer {t_opt:.0f} s, export+push {t_push:.0f} s, grad norm {grad_norm:.3f}, "
              f"|dlogp| {row['logp_diff']:.4f}, clipped {row['clip_frac']:.2%}, GPU peak {row['gpu_peak_gb']:.1f} GiB"
              f"{reuse}" + (f", rebuilt {rebuilt[0]} rounds in {t_rebuild:.0f} s" if rebuilt[0] else "")
              + (f", {row['replay_blocks']} replayed blocks" if row["replay_blocks"] else ""), flush=True)


def report_push(errors):
    if errors:
        print("weight push errors:", errors, flush=True)


def _rss_gb():
    try:
        return int(Path(f"/proc/{os.getpid()}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    main()
