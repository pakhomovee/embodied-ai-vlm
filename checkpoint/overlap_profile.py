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
from .token_audit import LIST_PROMPT
from .wood_inputs import read_count


def main(out):
    model = Planner()
    cnn, projection = controller(), np.load(W)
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
