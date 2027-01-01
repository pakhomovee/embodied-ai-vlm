"""Fresh closed-loop student evaluation in the pinned Home Copy simulator."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from results import HERE, PLAN, REFERENCE, SLOTS, summarize

# Use this checkout's simulator and scripts, even if another so101 is installed.
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]
SAFETENSORS_SHA = "047e8adbd19261e31eaae7515dc1d7a5cf8a4b05db4c7320205b069d733496a7"


def json_value(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def evaluate(args, root):
    from runstate import digest, gpu

    actual = digest(args.checkpoint)
    reference = (
        SAFETENSORS_SHA
        if args.checkpoint.suffix == ".safetensors"
        else REFERENCE["checkpoint_sha256"]
    )
    if actual != (args.sha256 or reference):
        raise ValueError(
            f"Unexpected checkpoint SHA-256 {actual}. Check the file and selected round."
        )

    # Do not import renderer modules until the launcher has configured the runtime.
    from rollout import configure_worker, visit
    from fast_policy import Server, shared

    if gpu()["free_mib"] < 4000:
        raise RuntimeError("Insufficient free GPU memory for CUDA evaluation")
    (root / "throughput").mkdir()
    subprocess.run([sys.executable, str(HERE / "acceleration.py")], check=True)
    ctx = mp.get_context("spawn")
    workers = args.workers
    tokens = ctx.Queue()
    calls = ctx.Queue()
    returns = [ctx.Queue() for _ in range(workers)]
    for j in range(workers):
        tokens.put(j)
    buf = shared(ctx, workers)
    server = Server(args.checkpoint, calls, returns, buf)
    if server.device != "cuda" or sorted(server.engine.graphs) != [1, 4]:
        raise RuntimeError("Expected evaluation CUDA graphs of width 1 and 4")
    server.thread.start()
    # Keep the original alternating Lift and Stack order and slot identifiers.
    todo = deque(i for pair in zip(range(45), range(45, 90)) for i in pair)
    if args.smoke:
        todo = deque([0, 45])
    total = len(todo)
    records = {}
    pending = {}
    try:
        with ProcessPoolExecutor(
            workers,
            mp_context=ctx,
            initializer=configure_worker,
            initargs=(calls, returns, tokens, buf),
        ) as pool:
            while pending or todo:
                while todo and len(pending) < workers:
                    slot = todo.popleft()
                    pending[pool.submit(visit, slot, SLOTS[slot]["case"])] = slot
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for job in finished:
                    i, record = job.result()
                    if (
                        pending.pop(job) != i
                        or i in records
                        or record["case"] != SLOTS[i]["case"]
                    ):
                        raise RuntimeError("Case mismatch")
                    records[i] = record
                    print(
                        f"{len(records)}/{total} slot={i} {record['case']['task']} win={record['ok']} ticks={record['ticks']}",
                        flush=True,
                    )
    finally:
        performance = server.shutdown()
    if digest(args.checkpoint) != actual:
        raise RuntimeError("Checkpoint changed during evaluation")
    totals = {} if args.smoke else summarize(records)
    result = dict(
        smoke=args.smoke,
        checkpoint_sha256=actual,
        plan_sha256=digest(PLAN),
        workers=workers,
        inference=performance,
        metrics=totals,
        episodes={k: records[k] for k in sorted(records)},
    )
    if actual == reference:
        delta = [
            i
            for i in sorted(records)
            if records[i]["ok"] != REFERENCE["episodes"][i]["ok"]
        ]
        print(
            "Slots whose outcome changed from the original round 16 evaluation:", delta
        )
        result["changed_outcome_slots"] = delta
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=json_value)
        stream.write("\n")
    print("Saved", args.output)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the protocol checks stay enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="round-0016.pt or model.safetensors")
    p.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    p.add_argument(
        "--smoke",
        action="store_true",
        help="One fixed case per task. No aggregate score.",
    )
    p.add_argument("--output", type=Path, required=True, help="New results JSON file")
    p.add_argument(
        "--sha256", help="Explicit hash when evaluating another compatible Home model"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists. Choose a new path.")
    if not args.checkpoint.is_file():
        p.error("Missing checkpoint")
    args.checkpoint = args.checkpoint.resolve()
    with tempfile.TemporaryDirectory(prefix="so101-eval-") as tmp:
        os.environ.update(
            HOME_RUN=tmp,
            PILOT_EXACT_WIDTHS="0",
            PILOT_GROUP="1",
            PILOT_REFERENCE_SERVO="0",
            PILOT_WAIT_MS=".32",
        )
        for k in ["SO101_ALIGNMENT", "SO101_SCAN"]:
            os.environ.pop(k, None)
        evaluate(args, Path(tmp))


if __name__ == "__main__":
    main()
