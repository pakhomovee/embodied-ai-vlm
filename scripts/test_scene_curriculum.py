"""Exercise branch rollout, score replay, termination and discounted release on a real recorded Craftax game."""
import argparse
import asyncio
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl import curriculum as cur
from craftax_rl.agent import play_episode
from craftax_rl.env import Craftax, ACTIONS, ACHIEVEMENTS
from craftax_rl.models import PROFILES
from craftax_rl.reward_stage import Replayer, Rows, publish_scene, score


class Scripted:
    def __init__(self, actions, history):
        self.actions = iter(actions)
        self.history = history
        self.model = "scripted"
        self.url = "http://unused/v1/chat/completions"
        self.profile = PROFILES["qwen3_vl_engine"]
        self.http = self
        self.turn = history

    async def post(self, url, json):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(history_rounds=self.history))

    async def chat(self, messages, budget, cb, session, turn):
        assert turn == self.turn
        self.turn += 1
        msg = dict(content=json.dumps(dict(action=next(self.actions))), reasoning_content="Check the map.")
        return dict(choices=[dict(message=msg, finish_reason="stop")], usage=dict(completion_tokens=5))

    async def end_session(self, session):
        pass


async def test(source):
    assert set(cur.GOAL_PHRASES) == set(ACHIEVEMENTS)
    meta = json.loads((source / "meta.json").read_text())
    rows = cur.read_rows(source)
    goal = "MAKE_WOOD_PICKAXE"
    unlock = next(r["step"] for r in rows if goal in r["new_achievements"])
    game = Craftax(meta["profile"]["tile_pixels"])
    import numpy as np
    # Compare every element of the batched counterfactual probe with the scalar game.
    key, state = game.reset(meta["seed"])
    for row in rows[:unlock+1]:
        if row["step"] in {0, unlock-2, unlock-1, unlock}:
            flags = game.action_achievements(key,state)
            assert flags.shape == (len(ACTIONS),len(ACHIEVEMENTS))
            for j, action in enumerate(ACTIONS):
                _, after, _, _ = game.step(key,state,action)
                assert np.array_equal(flags[j],after.achievements)
        key,state,_,_ = game.step(key,state,row["action"])
    print("PASS all legal actions and achievement flags against scalar Craftax",flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        cur.write_json(run / "curriculum.json", {"failure_penalty_from_game": 900000})
        assert cur.scene_failure_reward(run, "g899999") == 0
        (run / source.name).symlink_to(source)
        shutil.copyfile(source.parent/"reward_rules.py", run/"reward_rules.py")
        for idx, (offset, actions, reason) in enumerate([
            (5,[r["action"] for r in rows[unlock-4:unlock+1]],"scene_success"),
            (1,["NOOP"]*20,"scene_limit_20"), (0,["NOOP"]*40,"no_progress_40"),
            (20,[r["action"] for r in rows[unlock-19:unlock+1]],"scene_success")]):
            gid = f"g9{idx:05d}"
            scene = dict(source=source.name, seed=meta["seed"], step=unlock-offset+1, target=goal, gamma=.97) if offset else None
            seed = meta["seed"] if scene else 7
            flags = []
            async def on_round(row, last):
                flags.append(last)
            m = await play_episode(Scripted(actions, 3 if scene else 0), game, seed, run/gid,
                                   meta=dict(game=gid, scene=scene), on_round=on_round, curriculum_config=cur.DEFAULTS)
            assert m["end_reason"] == reason, (reason,m["end_reason"])
            assert flags == [False]*(len(actions)-1)+[True]
            records = cur.read_rows(run/gid)
            if scene:
                instruction = "In this scene, try to craft a wooden pickaxe."
                assert m["scene_instruction"] == instruction
                assert records[0]["user_text"] == rows[scene["step"]]["user_text"] + "\n\n" + instruction
                assert all(instruction not in r["user_text"] for r in records[1:])
            else:
                assert "scene_instruction" not in m
                assert all("In this scene, try to " not in r["user_text"] for r in records)
            assert len(actions) == len(records)
            for record in records:
                assert math.isclose(sum(record["parts"].values()), record["rl_reward"])
            if scene:
                expected_rewards = [float(goal in r["new_achievements"]) for r in records]
                assert [r["parts"] for r in records] == [{"scene_goal": x} for x in expected_rewards]
                assert sum(expected_rewards) == (reason == "scene_success")
            replay, cache = Replayer(), Rows()
            immediate = []
            for j in range(0,len(records),4):
                k = j//4
                part = records[j:j+4]
                info = dict(gid=gid, from_round=j, rounds=len(part), last=j+4>=len(records),
                            parts=dict(thinking=[-.05]*len(part)), thinking_done=True)
                scored = score(info,run,replay,cache)
                assert scored["error"] is None
                if scene:
                    want = expected_rewards[j:j+4].copy()
                    parts = {"scene_goal": want.copy()}
                    if info["last"] and reason == "scene_limit_20":
                        # A partial branch closed by a restart gets zero on the same recorded actions.
                        interrupted = score(dict(info, last=False), run, replay, cache)
                        assert interrupted["rewards"] == want
                        want[-1] = -.25
                        parts["scene_failure"] = [0.0] * (len(want)-1) + [-.25]
                    assert scored["parts"] == parts and scored["rewards"] == want
                    if info["last"] and len(records) > 4:
                        # Keep the terminal transitions fixed and vary only the sampled starting HUD.
                        for hp in (4, 5):
                            first = dict(records[0], stats=dict(records[0]["stats"], health=hp))
                            changed = SimpleNamespace(get=lambda _: [first, *records[1:]])
                            checked = score(info, run, replay, changed)
                            expected_last = 1 if reason == "scene_success" else (-.25 if hp >= 5 else 0)
                            assert checked["rewards"][-1] == expected_last and not checked["error"]
                else:
                    assert all(math.isclose(x,r["rl_reward"]-.05,abs_tol=1e-6) for x,r in zip(scored["rewards"],part))
                immediate.extend(scored["rewards"])
                if scene:
                    path = run/"blocks"/"scene_immediate"/f"{gid}-b{k:05d}.json"
                    cur.write_json(path, dict(scored,block=k,last=info["last"],gamma=.97))
                    publish_scene(run/"blocks",gid)
                    assert (run/"blocks"/"scored"/path.name).exists() == info["last"]
            if scene:
                actual = [v for p in sorted((run/"blocks"/"scored").glob(gid+"-*.json")) for v in json.loads(p.read_text())["advantages"]]
                expected = [sum(.97**(j-i)*immediate[j] for j in range(i,len(immediate))) for i in range(len(immediate))]
                assert all(math.isclose(a,b,abs_tol=1e-6) for a,b in zip(actual,expected))
                from craftax_rl.annotate_vl import snapshot
                export_file = Path(__file__).resolve().parents[1]/"deepseek-rewards"/"export_states.py"
                spec = importlib.util.spec_from_file_location("scene_export",export_file)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                root=run/f"verify-{gid}"
                snapshot(run/gid,root,gid,len(records))
                module.export(root,run/f"{gid}.jsonl")
            print(f"PASS {reason}, {len(records)} fresh actions",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    asyncio.run(test(p.parse_args().source.resolve()))
