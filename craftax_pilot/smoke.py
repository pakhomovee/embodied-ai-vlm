"""Verify the first two teacher moves and save both sides of the first step."""
import argparse
import json
from pathlib import Path

from pilot import Achievement, Action, image_of, jax, make_craftax_env_from_name
import numpy as np

def score(state):
    return {a.name: bool(state.achievements[a.value])
            for a in (Achievement.COLLECT_WOOD, Achievement.COLLECT_DRINK)}

def main(out):
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    key, reset = jax.random.split(jax.random.key(1000))
    obs, state = env.reset(reset, env.default_params)
    out.mkdir(parents=True, exist_ok=False)
    before = image_of(obs)
    before.save(out / "reset.png")
    rows = [score(state)]
    for action in (Action.DOWN, Action.DO):
        key, step = jax.random.split(key)
        obs, state, _, done, _ = jax.block_until_ready(env.step(step, state, action.value, env.default_params))
        frame = image_of(obs)
        frame.save(out / f"{action.name}.png")
        assert frame.mode == "RGB" and frame.size == (63, 63) and not bool(done)
        rows.append(score(state))
        if action == Action.DOWN:
            assert not np.array_equal(before, frame)
    assert [list(row.values()) for row in rows] == [[False, False], [False, False], [True, False]]
    report = dict(seed=1000, actions=["DOWN","DO"], scores=rows, backend=jax.default_backend())
    (out / "smoke.json").write_text(json.dumps(report, indent=2))
    print(report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
