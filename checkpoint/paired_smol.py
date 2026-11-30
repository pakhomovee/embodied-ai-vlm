"""Test frozen SmolVLM on the original matched screens, a HUD crop, and explicit wood counts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .planner import GOALS, Planner
from .tasks import STAGES


def score(out):
    inputs = Path(__file__).parent / "metrics/perception-inputs"
    model = Planner()
    with (Path(out) / "paired-smol.jsonl").open("x", buffering=1) as log:
        for row in json.loads((inputs / "labels.json").read_text()):
            if row["probe"] != "wood":
                continue
            with Image.open(inputs / row["file"]) as img:
                hud = img.crop((0, 49, 63, 63)).resize(
                    (504, 112), Image.Resampling.NEAREST
                )
                count = "How much wood is the player carrying? Choose 0 or 3."
                prompt = (
                    GOALS[0] + " Select the next subgoal. Choices: " + ", ".join(STAGES)
                )
                for mode, frame, question, choices in [
                    ("count", img, count, ["0", "3"]),
                    ("count_crop", hud, count, ["0", "3"]),
                    ("stage", img, prompt, STAGES),
                    (
                        "stage_given_count",
                        img,
                        prompt + ". Current inventory: " + row["answer"] + " wood.",
                        STAGES,
                    ),
                ]:
                    scores = model.choice_scores(frame, question, choices)
                    print(
                        json.dumps(
                            dict(
                                **row,
                                mode=mode,
                                scores=scores,
                                prediction=choices[int(np.argmax(scores))],
                            )
                        ),
                        file=log,
                    )


if __name__ == "__main__":
    import sys

    score(sys.argv[1])
