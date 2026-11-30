"""Score five existing reset pairs in ten independent image requests."""

import base64
import json
import random
from pathlib import Path

from craftax_pilot.deepseek_relay import DeepSeekRun

from .tasks import STAGES

ROOT = Path(__file__).parent / "metrics"
PROMPT = (
    "Make a wooden pickaxe. Select the next subgoal. Choices: "
    + ", ".join(STAGES)
    + ". Return exactly one choice."
)


def main():
    inputs = ROOT / "perception-inputs"
    rows = [
        r
        for r in json.loads((inputs / "labels.json").read_text())
        if r["probe"] == "wood" and 3000 <= r["seed"] < 3005
    ]
    assert len({(r["seed"], r["answer"]) for r in rows}) == len(rows) == 10
    random.Random(7).shuffle(rows)
    with (
        (ROOT / "paired-deepseek.jsonl").open("x", buffering=1) as log,
        DeepSeekRun(
            "Five paired Craftax maps: choose the next subgoal from each of ten screenshots",
            10,
        ) as run,
    ):
        for row in rows:
            png = base64.b64encode((inputs / row["file"]).read_bytes()).decode()
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + png},
                },
                {"type": "text", "text": PROMPT},
            ]
            reply = run.complete([{"role": "user", "content": content}], max_tokens=32)
            answer = reply["choices"][0]["message"]["content"].strip()
            expected = STAGES[int(row["answer"] == "3")]
            print(
                json.dumps(
                    dict(
                        **row,
                        expected=expected,
                        prediction=answer,
                        correct=answer.lower() == expected,
                        model=reply["model"],
                        api_ms=reply["relay_api_ms"],
                    )
                ),
                file=log,
            )


if __name__ == "__main__":
    main()
