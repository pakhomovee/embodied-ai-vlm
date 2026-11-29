"""Time the serial and overlapping implementations of one readout-conditioned TA."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .bc import ROOT
from .decision_audit import OUT, W, controller, digest, scores
from .planner import Planner
from .tasks import Action
from .token_audit import LIST_PROMPT, stop
from .wood_inputs import read_count


def replay_prefixes(model, cnn, projection, out):
    folder = ROOT / "metrics/partial-plan"
    runs = json.loads((folder / "trace.json").read_text())
    with (out / "placement-replay.jsonl").open("x", buffering=1) as log:
        for run in runs:
            previous = Action[run["teacher_lead_in"][-1]].value
            for event in run["turns"]:
                frame = Image.open(
                    folder / f"{run['schedule']}-frame-{event['frame']}.png"
                ).convert("RGB")
                assert digest(frame.tobytes()) == event["frame_sha256"]
                if event["op"] == "T":
                    ids = event["tokens"]
                    _, token = model.prefix(frame, 0, run["plan"], ids[:-1])
                    assert token == ids[-1]
                    vectors, _ = model.prefix(frame, 0, run["plan"], ids)
                    latest = vectors[-1] @ projection
                    continue
                base = scores(cnn, frame, previous)
                combined = base + latest
                assert Action(int(base.argmax())).name == event["action_without_prefix"]
                assert Action(int(combined.argmax())).name == event["action"]
                ids = []
                fresh = []
                for length in range(3):
                    vectors, token = model.prefix(frame, 0, run["plan"], ids)
                    values = base + vectors[-1] @ projection
                    fresh.append(
                        {
                            "ids": ids.copy(),
                            "scores": values.tolist(),
                            "action": Action(int(values.argmax())).name,
                        }
                    )
                    if stop(model, token):
                        break
                    ids.append(token)
                row = {
                    "schedule": run["schedule"],
                    "frame": event["frame"],
                    "rgb": event["frame_sha256"],
                    "base": base.tolist(),
                    "applied": combined.tolist(),
                    "actual": event["action"],
                    "cnn": event["action_without_prefix"],
                    "fresh_prefix": fresh,
                }
                print(json.dumps(row), file=log)
                previous = Action[event["action"]].value


def main(out):
    model = Planner()
    cnn, projection = controller(), np.load(W)
    replay_prefixes(model, cnn, projection, out)
    templates = np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32)

    def base_scores(frame, start):
        begin = perf_counter() - start
        values = scores(cnn, frame, 0)
        return values, begin, perf_counter() - start

    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        (out / "overlap.jsonl").open("x", buffering=1) as log,
    ):
        for scene in ("reset0", "reset3"):
            image = Image.open(OUT / "dev" / f"3008-{scene}.png").convert("RGB")
            count = read_count(image, templates)
            plan = model.generate(
                image, LIST_PROMPT + f" Current inventory: {count} wood.", 20
            )
            context = plan + f". Current inventory: {count} wood"
            reference = None
            for repeat in range(11):
                order = ("serial", "overlap") if repeat % 2 else ("overlap", "serial")
                for mode in order:
                    frame = image.copy()
                    model.torch.cuda.synchronize()
                    start = perf_counter()

                    pending = (
                        worker.submit(base_scores, frame, start)
                        if mode == "overlap"
                        else None
                    )
                    planner_begin = perf_counter() - start
                    _, token = model.prefix(frame, 0, context, [])
                    vectors, _ = model.prefix(frame, 0, context, [token])
                    planner_end = perf_counter() - start
                    base, cnn_begin, cnn_end = (
                        pending.result() if pending else base_scores(frame, start)
                    )
                    logits = base + vectors[-1] @ projection
                    action = int(logits.argmax())
                    elapsed = perf_counter() - start
                    if reference is None:
                        reference = token, action, logits.copy()
                    assert (token, action) == reference[:2]
                    np.testing.assert_allclose(
                        logits, reference[2], rtol=1e-5, atol=1e-5
                    )
                    if repeat:
                        row = {
                            "scene": scene,
                            "rgb": digest(image.tobytes()),
                            "plan": plan,
                            "count": count,
                            "token": token,
                            "action": action,
                            "mode": mode,
                            "repeat": repeat,
                            "total_s": elapsed,
                            "cnn_begin": cnn_begin,
                            "cnn_end": cnn_end,
                            "planner_begin": planner_begin,
                            "planner_end": planner_end,
                        }
                        print(json.dumps(row), file=log)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
