"""Ten independent follow-up requests on two matched maps, following the visual pilot."""

import base64
import io
import json
import random

from PIL import Image

from craftax_pilot.deepseek_relay import DeepSeekRun

from .paired_deepseek import PROMPT, ROOT
from .tasks import STAGES


def main():
    inputs = ROOT / "perception-inputs"
    cases = [
        (row, mode)
        for row in json.loads((inputs / "labels.json").read_text())
        if row["probe"] == "wood" and row["seed"] in (3000, 3001)
        for mode in (
            ["count", "crop", "given"] if row["seed"] == 3000 else ["count", "crop"]
        )
    ]
    random.Random(11).shuffle(cases)
    with (
        (ROOT / "deepseek-diagnostic.jsonl").open("x", buffering=1) as log,
        DeepSeekRun(
            "Diagnose inventory reading on two Craftax map pairs and test stated wood on one pair; ten requests",
            10,
        ) as run,
    ):
        for row, mode in cases:
            file = inputs / row["file"]
            png = file.read_bytes()
            if mode == "crop":
                buf = io.BytesIO()
                with Image.open(file) as img:
                    img.crop((0, 49, 63, 63)).resize(
                        (504, 112), Image.Resampling.NEAREST
                    ).save(buf, "PNG")
                png = buf.getvalue()
            prompt = "How much wood is the player carrying? Return exactly 0 or 3."
            expected = row["answer"]
            if mode == "given":
                prompt = "Current inventory: " + expected + " wood. " + PROMPT
                expected = STAGES[int(expected == "3")]
            uri = "data:image/png;base64," + base64.b64encode(png).decode()
            content = [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": prompt},
            ]
            result = run.complete([{"role": "user", "content": content}], max_tokens=32)
            answer = result["choices"][0]["message"]["content"].strip()
            print(
                json.dumps(
                    dict(
                        **row,
                        mode=mode,
                        expected=expected,
                        prediction=answer,
                        correct=answer.lower() == expected,
                        api_ms=result["relay_api_ms"],
                        model=result["model"],
                    )
                ),
                file=log,
            )


if __name__ == "__main__":
    main()
