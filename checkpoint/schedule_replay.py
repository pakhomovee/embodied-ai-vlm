"""Reconstruct the first ordinary confirmation episode and verify every RGB against its log."""

import json
import sys
import textwrap
from pathlib import Path

import jax
from craftax.craftax_env import make_craftax_env_from_name
from PIL import Image, ImageDraw
from transformers import AutoTokenizer

from .decision_audit import digest
from .paired_decision import with_wood
from .schedule_data import CONFIRM, DATA, PRIMARY, SHORT
from .tasks import FLAGS, STAGES, Action, decide, image_of


def render(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = next(
        r
        for r in rows
        if (r["seed"], r["wood"], r["schedule"], r["source"], r["mode"])
        == (CONFIRM.start, 0, PRIMARY, "generated", "serial")
    )
    tokenizer = AutoTokenizer.from_pretrained(".runtime/smol")
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    key, rk = jax.random.split(jax.random.key(row["seed"]))
    obs, state = env.reset(rk, env.default_params)
    frames = []
    for event in row["events"]:
        before = image_of(obs)
        assert digest(before.tobytes()) == event["rgb"]
        key, sk = jax.random.split(key)
        obs, state, _, _, _ = env.step(
            sk, state, Action[event["action"]].value, env.default_params
        )
        after = image_of(obs)
        assert digest(after.tobytes()) == event["after"]
        assert bool(state.achievements[FLAGS[2].value]) == event["success"]
        panel = Image.new("RGB", (500, 307), "#171b21")
        for img, pos in ((before, (12, 39)), (after, (262, 39))):
            panel.paste(img.resize((210, 210), Image.Resampling.NEAREST), pos)
        draw = ImageDraw.Draw(panel)
        draw.text(
            (12, 6),
            f"Seed {row['seed']}   Action {event['tick'] + 1} of {len(row['events'])}   {PRIMARY}",
        )
        draw.text((12, 23), f"Before, wood {event['readout']}")
        draw.text((262, 23), f"After {event['action']}")
        text = tokenizer.decode(event["prefix"], skip_special_tokens=True).strip()
        draw.text(
            (12, 254), f"Short prefix: {text!r}    Pickaxe earned: {event['success']}"
        )
        draw.multiline_text((12, 272), textwrap.fill("Reset plan: " + row["plan"], 78))
        frames.append(panel)
    frames[0].save(
        DATA / "ordinary-7200.gif",
        save_all=True,
        append_images=frames[1:],
        duration=850,
        loop=0,
    )


def score_rollout_words(result):
    tokenizer = AutoTokenizer.from_pretrained(".runtime/smol")
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    with (DATA / "rollout-stages.jsonl").open("w") as log:
        for arm in ("frozen", "adapted37", "adapted91"):
            for line in (result / arm / "episodes.jsonl").read_text().splitlines():
                run = json.loads(line)
                if run["mode"] != "serial":
                    continue
                key, rk = jax.random.split(jax.random.key(run["seed"]))
                _, reset = env.reset(rk, env.default_params)
                state = with_wood(reset, run["wood"])
                frame = image_of(env.get_obs(state))
                for e in run["events"]:
                    assert digest(frame.tobytes()) == e["rgb"]
                    stage, teacher = decide(state, 0)
                    words = tokenizer.decode(
                        e["prefix"], skip_special_tokens=True
                    ).strip()
                    expected = SHORT[stage] if stage < len(SHORT) else STAGES[stage]
                    correct = words.split()[:1] == expected.split()[:1]
                    key, sk = jax.random.split(key)
                    obs, state, _, _, _ = env.step(
                        sk, state, Action[e["action"]].value, env.default_params
                    )
                    frame = image_of(obs)
                    assert digest(frame.tobytes()) == e["after"]
                    row = {
                        "arm": arm,
                        "seed": run["seed"],
                        "wood": run["wood"],
                        "schedule": run["schedule"],
                        "source": run["source"],
                        "tick": e["tick"],
                        "rgb": e["rgb"],
                        "stage": expected,
                        "prefix": words,
                        "correct_verb": correct,
                        "same_rgb": e["rgb"] == e["thought_rgb"],
                        "action": e["action"],
                        "teacher_action": teacher.name,
                    }
                    print(json.dumps(row), file=log)


if __name__ == "__main__":
    if sys.argv[1] == "--score-words":
        score_rollout_words(Path(sys.argv[2]))
    else:
        render(Path(sys.argv[1]))
