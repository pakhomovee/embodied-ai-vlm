"""Persistent Craftax games for block A2C; run by block_train, using the harness env.

Games pause at each block barrier but are NOT reset there. Engine sessions are
one turn long: this alternative uses a reactive image policy, with no old-weight
KV/recurrent state carried across parameter updates.
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx
from . import env as game
from .agent import ModelClient, parse_action, split_reply, user_turn
from .models import PROFILES
from .prompts import RULES, first_turn, feedback
from .records import wait_for_records


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


async def run(args):
    root = Path(args.directory).resolve()
    profile = PROFILES['qwen3_5_engine']
    env = game.Craftax(profile.tile_pixels)
    env.warmup()
    states = [env.reset(args.seed + i) for i in range(args.envs)]
    user_texts = [first_turn(False) for _ in range(args.envs)]
    system = (profile.system_prefix + '\n\n' + RULES).strip()
    episode_ids, lengths, returns = [0]*args.envs, [0]*args.envs, [0.]*args.envs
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
                    session = str(directory)
                    try:
                        reply = await client.chat([{'role': 'system', 'content': system},
                                                   user_turn(user_texts[i], png)],
                                                  profile.max_tokens, session=session)
                    finally:
                        await client.end_session(session)
                    message = reply['choices'][0]['message']
                    thinking, answer, _ = split_reply(message.get('content'), message.get('reasoning_content'))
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
                    if done:
                        completed.append(dict(lane=i, episode=episode_ids[i], length=lengths[i],
                                              env_return=returns[i], achievements=game.unlocked(state)))
                        episode_ids[i] += 1
                        lengths[i], returns[i] = 0, 0.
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
    finally:
        await client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', required=True)
    p.add_argument('--endpoint', required=True)
    p.add_argument('--envs', type=int, default=8)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if min(args.envs, args.horizon, args.updates) < 1:
        p.error('envs, horizon and updates must be positive')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
