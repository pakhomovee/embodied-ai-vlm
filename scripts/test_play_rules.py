"""Play-time reward rules and the reward stage agree (CPU, real Craftax, a scripted stand-in for the model).

A game is played in a temporary run directory with runs/<tmp>/reward_rules.py; after round 5 the rules file changes
(a new part with its own label), after round 9 it gets a syntax error (the last working version stays), after round
12 it is removed. Checks: each round's parts, version and reward line follow the file at that moment; the reward
stage, scoring blocks built from the rows, gives exactly each round's play-time reward.

JAX_PLATFORMS=cpu python scripts/test_play_rules.py
"""
import asyncio
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.agent import play_episode  # noqa: E402
from craftax_rl.env import Craftax  # noqa: E402
from craftax_rl.models import PROFILES  # noqa: E402
from craftax_rl.reward_stage import Replayer, Rows, score  # noqa: E402

ACTIONS = ["LEFT", "DO", "UP", "DO", "RIGHT", "DO", "DOWN", "PLACE_TABLE", "DO", "LEFT", "nonsense", "DO", "UP",
           "DO", "RIGHT", "DO"]
V1 = "def rules(ctx):\n    p = dict(ctx.parts)\n    p['moved'] = 0.05 if ctx.action in ('LEFT', 'RIGHT', 'UP', 'DOWN') else 0.0\n    return p\n"
V2 = ("LABELS = {'stay': 'stayed put'}\ndef rules(ctx):\n    p = dict(ctx.parts, penalty=0.0)\n"
      "    p['stay'] = -0.02 if ctx.stats_before == ctx.stats_after and ctx.action == 'NOOP' else 0.0\n    return p\n")


class Scripted:
    """The parts of ModelClient that play_episode uses, replying with a fixed action list."""

    def __init__(self, profile):
        self.profile, self.model, self.url = profile, "scripted", "http://unused/v1/chat/completions"

    async def chat(self, messages, max_tokens, on_delta=None, session=None, turn=None):
        action = ACTIONS[turn % len(ACTIONS)]
        return dict(choices=[dict(message=dict(content=f'{{"action": "{action}"}}', reasoning_content="I think."),
                                  finish_reason="stop")],
                    usage=dict(prompt_tokens=100, completion_tokens=5), budget_forced=turn == 3)

    async def end_session(self, session):
        pass


async def main():
    tmp = Path(tempfile.mkdtemp())
    run = tmp / "run"
    run.mkdir()
    (run / "reward_rules.py").write_text(V1)
    craftax = Craftax(PROFILES["qwen3_vl_engine"].tile_pixels)

    async def on_round(row, last):
        if row["step"] == 5:
            (run / "reward_rules.py").write_text(V2)
        if row["step"] == 9:
            (run / "reward_rules.py").write_text(V2 + "def broken(:\n")
        if row["step"] == 12:
            (run / "reward_rules.py").unlink()

    await play_episode(Scripted(PROFILES["qwen3_vl_engine"]), craftax, 7, run / "g000000", max_steps=16,
                       meta=dict(game="g000000"), on_round=on_round)
    rows = [json.loads(line) for line in (run / "g000000" / "steps.jsonl").read_text().splitlines()]
    versions = [r["reward_rules"] for r in rows]
    v1, v2 = versions[0], versions[6]
    ok = (versions[:6] == [v1] * 6 and versions[6:13] == [v2] * 7 and versions[13:] == [None] * 3
          and v1 is not None and v2 not in (None, v1))
    ok &= all("moved" in r["parts"] for r in rows[:6]) and all("stay" in r["parts"] for r in rows[6:13])
    ok &= all(math.isclose(r["rl_reward"], sum(r["parts"].values())) for r in rows)
    ok &= rows[3]["parts"]["penalty"] == -1.0 and all(r["parts"]["penalty"] == 0.0 for r in rows[6:13])
    shown_label = any("stayed put" in r["user_text"] for r in rows[7:14])
    print(f"play time: versions {v1} x6, {v2} x7, None x3: {ok}; label shown when non-zero: {shown_label}")
    # The reward stage, on 4-round blocks built from the rows.
    replayer, cache, same = Replayer(), Rows(), True
    for a in range(0, len(rows), 4):
        part = rows[a:a + 4]
        info = dict(gid="g000000", block=a // 4, from_round=a, rounds=len(part), last=a + 4 >= len(rows),
                    rewards=[r["rl_reward"] for r in part], parts={}, annotate=False)
        out = score(info, run, replayer, cache)
        same &= out["error"] is None and out["reward_rules"] == versions[a:a + 4]
        same &= all(math.isclose(x, r["rl_reward"], abs_tol=1e-9) for x, r in zip(out["rewards"], part))
    print(f"reward stage reproduces every play-time reward and version: {same}")
    history = [json.loads(line)["event"] for line in (run / "reward_rules" / "history.jsonl").read_text().splitlines()]
    print("rules log:", history)
    print("PASS" if ok and same and shown_label else "FAIL")


asyncio.run(main())
