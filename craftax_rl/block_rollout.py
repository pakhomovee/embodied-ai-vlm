"""Persistent Craftax games for block A2C; run by block_train, using the harness env.

Games pause at each block barrier but are NOT reset there. Engine sessions are
one turn long: recent reasoning/actions/outcomes are rebuilt as bounded text
context, with no old-weight KV/recurrent state carried across parameter updates.
"""
import argparse
import asyncio
import json
import time
import signal
from dataclasses import replace
from .action_format import ACTION_INSTRUCTION
from pathlib import Path

import httpx
from . import env as game
from .agent import ModelClient, parse_action, split_reply, user_turn
from .models import PROFILES
from .prompts import RULES, first_turn, feedback
from .records import wait_for_records
from .block_replay import EpisodeReplay
from .history import TurnHistory


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


async def run(args):
    root = Path(args.directory).resolve()
    profile = replace(PROFILES['qwen3_5_engine'], reply_tokens=getattr(args, 'reply_tokens', 96),
                      extra_body={'stop_on_action': True})
    env = game.Craftax(profile.tile_pixels)
    env.warmup()
    states = [env.reset(args.seed + i) for i in range(args.envs)]
    user_texts = [first_turn(False) for _ in range(args.envs)]
    system = (profile.system_prefix + '\n\n' + RULES + ACTION_INSTRUCTION).strip()
    episode_ids, lengths, returns = [0]*args.envs, [0]*args.envs, [0.]*args.envs
    histories = [TurnHistory(getattr(args, 'history_turns', 8), getattr(args, 'history_chars', 16000))
                 for _ in range(args.envs)]
    replays = [None] * args.envs
    completed_run = False
    client = ModelClient(args.endpoint, 'qwen3.5-0.8b-engine', profile, timeout=3600)
    try:
        for block in range(args.updates):
            command = root / f'command-{block:06d}.json'
            while not command.exists():
                await asyncio.sleep(.1)
            version = json.loads(command.read_text())['version']
            block_dir = root / f'block-{block:06d}'
            block_dir.mkdir()

            async def lane(i):
                rows, completed = [], []
                key, state = states[i]
                for t in range(args.horizon):
                    directory = block_dir / f'e{i:03d}-t{t:03d}'
                    directory.mkdir()
                    png = env.png(state)
                    (directory / 'observation.png').write_bytes(png)
                    if replays[i] is None:
                        replays[i] = EpisodeReplay(root, i, episode_ids[i],
                            args.seed + i + args.envs * episode_ids[i], system)
                        replays[i].meta['profile'].update(keep_history_thinking=bool(histories[i].rows.maxlen),
                            window_rounds=histories[i].rows.maxlen, history_mode='bounded_text')
                        replays[i].meta.update(history_turns=histories[i].rows.maxlen,
                                               history_chars=histories[i].max_chars)
                        replays[i].save()
                    sent_text, history_count = histories[i].context(user_texts[i])
                    started = time.monotonic()
                    live_started, last_live = time.time(), [0.]
                    replays[i].live(png, sent_text, game.stats(state), game.inventory(state), started=live_started)
                    def on_delta(content, reasoning, tokens):
                        if time.monotonic() - last_live[0] >= .5:
                            replays[i].live(png, sent_text, game.stats(state), game.inventory(state),
                                            content, reasoning, tokens, live_started)
                            last_live[0] = time.monotonic()
                    session = str(directory)
                    try:
                        reply = await client.chat([{'role': 'system', 'content': system},
                                                   user_turn(sent_text, png)],
                                                  profile.max_tokens, on_delta=on_delta, session=session)
                    finally:
                        await client.end_session(session)
                    message = reply['choices'][0]['message']
                    thinking, answer, thinking_finished = split_reply(message.get('content'), message.get('reasoning_content'))
                    action = parse_action(answer)
                    valid = action is not None
                    before = state
                    previous_achievements = set(game.unlocked(state))
                    key, state, reward, done = env.step(key, state, action or 'NOOP')
                    new = [a for a in game.unlocked(state) if a not in previous_achievements]
                    penalty = profile.budget_penalty if reply.get('budget_forced') else 0.
                    lengths[i] += 1
                    returns[i] += reward
                    user_texts[i] = feedback(lengths[i], action or 'NOOP', valid,
                                             game.outcome(action or 'NOOP', before, state), reward, new,
                                             len(game.unlocked(state)), False)
                    rows.append(dict(record=str(directory / 'rollout.pt'), observation=str(directory / 'observation.png'),
                                     reward=reward + penalty, env_reward=reward, terminated=done,
                                     action=action or 'NOOP', valid=valid, answer=answer, thinking=thinking,
                                     episode=episode_ids[i], episode_step=lengths[i]))
                    histories[i].append(step=lengths[i]-1, thinking=thinking, answer=answer,
                        action=action or 'NOOP', valid=valid, result=game.outcome(action or 'NOOP', before, state),
                        reward=reward, new_achievements=new)
                    usage = reply.get('usage') or {}
                    replays[i].append(png, env.png(state), dict(
                        user_text=sent_text, thinking=thinking, answer=answer, context_reply=answer,
                        thinking_finished=thinking_finished, finish_reason=reply['choices'][0].get('finish_reason'),
                        action=action or 'NOOP', valid=valid, result=game.outcome(action or 'NOOP', before, state),
                        reward=reward, episode_return=returns[i], new_achievements=new,
                        budget_forced=bool(reply.get('budget_forced')), penalty=penalty,
                        stats=game.stats(before), inventory=game.inventory(before), timestep=int(before.timestep),
                        prompt_tokens=usage.get('prompt_tokens'), completion_tokens=usage.get('completion_tokens'),
                        latency_s=round(time.monotonic()-started, 3), block=block, version=version, history_turns=history_count),
                        game.unlocked(state), game.stats(state), game.inventory(state))
                    if done:
                        replays[i].finish('died' if int(state.player_health) <= 0 else 'time_limit')
                        replays[i] = None
                        completed.append(dict(lane=i, episode=episode_ids[i], length=lengths[i],
                                              env_return=returns[i], achievements=game.unlocked(state)))
                        episode_ids[i] += 1
                        lengths[i], returns[i] = 0, 0.
                        histories[i].clear()
                        key, state = env.reset(args.seed + i + args.envs * episode_ids[i])
                        user_texts[i] = first_turn(False)
                states[i] = key, state
                bootstrap = block_dir / f'bootstrap-{i:03d}.png'
                bootstrap.write_bytes(env.png(state))
                return dict(transitions=rows, bootstrap=str(bootstrap), completed=completed)

            lanes = await asyncio.gather(*(lane(i) for i in range(args.envs)))
            missing = await wait_for_records([str(Path(row['record']).parent)
                                              for lane in lanes for row in lane['transitions']])
            if missing:
                raise RuntimeError(f'engine did not publish {len(missing)} turn records')
            atomic_json(root / f'ready-{block:06d}.json', dict(version=version, lanes=lanes))
            print(f'collected block {block}: {args.envs * args.horizon} turns; games paused for update', flush=True)
        completed_run = True
    finally:
        for replay in replays:
            if replay is not None:
                replay.finish('training_complete' if completed_run else 'collector_interrupted')
        await client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', required=True)
    p.add_argument('--endpoint', required=True)
    p.add_argument('--envs', type=int, default=8)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--reply-tokens', type=int, default=96)
    p.add_argument('--history-turns', type=int, default=8)
    p.add_argument('--history-chars', type=int, default=16000)
    args = p.parse_args()
    if min(args.envs, args.horizon, args.updates) < 1:
        p.error('envs, horizon and updates must be positive')
    async def supervised():
        task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        await run(args)
    asyncio.run(supervised())


if __name__ == '__main__':
    main()
