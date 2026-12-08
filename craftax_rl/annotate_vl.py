"""Adds the DeepSeek thinking reward (/data/craftax-rl/deepseek-rewards/README.md) to the blocks of annotated games.

For each ready block marked "annotate" (craftax_rl.rollout_stream marks every N-th new game when runs/<run>/annotate.json
says {"every": N}), freeze the game up to the block's last round, run the pipeline (Craftax state export, spatial and
HUD claim extraction with DeepSeek, Craftax verification and scoring), add each round's thinking term (bonus + penalty,
paid once to the decision that produced the thought) to that round's RL reward as the part "thinking", and mark the
block thinking_done so the trainer takes it. Label caches persist per game, so a block extracts only its new turns.
After --max-tries failed attempts a block is released with a zero thinking term, so training never stalls on it.

Needs the DeepSeek key in ~/.credentials/deepseek.key (read by the pipeline's extract.py). Run with the harness env:

    /data/envs/harness/bin/python -m craftax_rl.annotate_vl --run vl-001
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PIPE = Path("/data/craftax-rl/deepseek-rewards")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def snapshot(episode, root, gid, n_rows):
    """The game as recorded up to round n_rows, in the pipeline's layout (root/qwen*/s*/...)."""
    d = root / "qwen" / f"s-{gid}"
    d.mkdir(parents=True, exist_ok=True)
    rows = (episode / "steps.jsonl").read_text().splitlines()[:n_rows]
    if len(rows) < n_rows:
        raise RuntimeError(f"{gid}: only {len(rows)} of {n_rows} rounds recorded")
    (d / "steps.jsonl").write_text("\n".join(rows) + "\n")
    meta = json.loads((episode / "meta.json").read_text())
    meta["final_frame"] = f"{n_rows:06d}.png"  # the frame after the last round (agent.py writes it before the hand-over)
    (d / "meta.json").write_text(json.dumps(meta))
    if not (d / "frames").exists():
        (d / "frames").symlink_to(episode / "frames")
    return f"qwen/s-{gid}"


def pipeline(work, root, log, chunk_size=None):
    env = dict(os.environ, PYTHONPATH=str(PIPE / "simulator"), JAX_PLATFORMS="cpu")
    py = sys.executable
    steps = [[py, PIPE / "export_states.py", root, work / "states.jsonl"],
             [py, PIPE / "thinking-reward/extract.py", root, "--output", work / "spatial.jsonl"],
             [py, PIPE / "thinking-reward/extract.py", root, "--hud", "--output", work / "hud.jsonl"],
             [py, PIPE / "thinking-reward/score.py", root, "--states", work / "states.jsonl",
              "--spatial-labels", work / "spatial.jsonl", "--hud-labels", work / "hud.jsonl",
              "--output", work / "scores.jsonl"]]
    with log.open("a") as out:
        for cmd in steps:
            if chunk_size and Path(cmd[1]).name == "extract.py":
                cmd.extend(["--chunk-size", str(chunk_size)])
            out.write(f"$ {' '.join(map(str, cmd))}\n")
            out.flush()
            subprocess.run([str(c) for c in cmd], check=True, env=env, stdout=out, stderr=subprocess.STDOUT,
                           timeout=1800)


def annotate(path, run_dir, max_tries):
    info = json.loads(path.read_text())
    gid, a, n = info["gid"], info["from_round"], info["rounds"]
    work = run_dir / "thinking" / gid
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        # Score long pre-enrollment histories incrementally so evidence appears
        # in the viewer while the first trainable block is still waiting.
        target = a + n
        ends = [target]
        if info.get("midgame"):
            cached = len(read_jsonl(work / "scores.jsonl"))
            ends = list(range(cached + 12, target, 12)) + [target]
        for end in ends:
            ep = snapshot(run_dir / gid, work / "root", gid, end)
            chunk = 3200 if info.get("midgame") and info.get("thinking_tries") else None
            pipeline(work, work / "root", work / "pipeline.log", chunk)
        scores = {r["turn"]: r for r in read_jsonl(work / "scores.jsonl") if r["ep"] == ep}
        thinking = [float(scores[a + i + 1]["thinking"]) for i in range(n)]  # pipeline turns count from 1
        error = None
    except Exception as exc:  # noqa: BLE001 - retried, then released with a zero term
        info["thinking_tries"] = info.get("thinking_tries", 0) + 1
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
        if info["thinking_tries"] < max_tries:
            write(path, info)
            return f"{gid} block {info['block']}: attempt {info['thinking_tries']} failed ({error})"
        thinking = [0.0] * n
    if info.get("midgame") and not info["last"]:
        # The producer permits two waiting blocks. Mark the successor before
        # making this head trainable, so the trainer never races enrollment.
        successor = path.with_name(f"{gid}-b{info['block'] + 1:05d}.json")
        while not successor.exists() and not path.with_name(f"{gid}-end.json").exists():
            time.sleep(0.5)
        if successor.exists():
            mark_midgame(successor)
    if not (info.get("scene") and json.loads((run_dir / gid / "meta.json").read_text()).get("scene_instruction")):
        info["parts"]["thinking"] = thinking
        info["rewards"] = [r + t for r, t in zip(info["rewards"], thinking)]
    info.update(thinking_done=True, thinking_error=error, thinking_seconds=round(time.time() - t0, 1))
    write(path, info)
    return (f"{gid} block {info['block']}: thinking {thinking} in {time.time() - t0:.0f} s"
            + (f" (released after errors: {error})" if error else ""))


def write(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    tmp.replace(path)


def mark_midgame(path):
    info = json.loads(path.read_text())
    if not info.get("midgame"):
        info.update(midgame=True, annotate=True)
        write(path, info)


def enroll_waiting(ready, run_dir):
    for marker in (run_dir / "thinking").glob("g*/enroll-request"):
        gid = marker.parent.name
        queue = sorted(ready.glob(f"{gid}-b*.json"))
        if len(queue) < 2:
            continue
        # Only the oldest block can be in flight. Enroll the second.
        mark_midgame(queue[1])
        marker.replace(marker.with_name("enrolled"))
        print(f"enrolled {gid} from {queue[1].stem}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--workers", type=int, default=4, help="games annotated in parallel")
    ap.add_argument("--max-tries", type=int, default=3)
    args = ap.parse_args()
    run_dir = Path(args.out).resolve() / args.run
    ready = run_dir / "blocks" / "ready"
    if not (Path.home() / ".credentials" / "deepseek.key").exists():
        sys.exit("no DeepSeek key at ~/.credentials/deepseek.key")
    print(f"annotating {run_dir} with {args.workers} workers", flush=True)
    busy = set()
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            enroll_waiting(ready, run_dir)
            for f in sorted(ready.glob("g*-b*.json")):
                try:
                    info = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                if not info.get("annotate") or info.get("thinking_done") or info["gid"] in busy:
                    continue
                # One block per game at a time, in order: the label caches and the novelty rules follow the game.
                try:
                    earlier = [g for g in ready.glob(f"{info['gid']}-b*.json")
                           if g.name < f.name and not (json.loads(g.read_text()).get("thinking_done") if g.exists() else True)]
                except FileNotFoundError:
                    continue
                if earlier:
                    continue
                busy.add(info["gid"])
                fut = pool.submit(annotate, f, run_dir, args.max_tries)
                fut.add_done_callback(lambda fu, gid=info["gid"]: (busy.discard(gid),
                                                                    print(fu.result() if not fu.exception()
                                                                          else f"{gid}: {fu.exception()!r}",
                                                                          flush=True)))
            time.sleep(2)


if __name__ == "__main__":
    main()
