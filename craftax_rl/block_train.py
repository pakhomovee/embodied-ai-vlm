"""Synchronous short-block A2C alternative for Qwen3.5, with a learned image critic.

Requires a PRIVATE fresh engine, one trainer GPU, and the existing CPU harness
Python. Updates every envs*horizon turns, without waiting for game completion.
This is single-update A2C + GAE, not PPO; there are no repeated policy epochs.
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import torch
from torch import nn

from .block_credit import gae
from .trainer import Trainer


class ImageValue(nn.Module):
    """Observation-only critic: no privileged environment state or future frames."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2), nn.ReLU(),
                                 nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(64 * 9 * 9, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def images(paths, device):
    rows = []
    for path in paths:
        with Image.open(path) as image:
            rows.append(np.array(image.convert('RGB').resize((84, 84)), dtype=np.float32) / 255.)
    return torch.from_numpy(np.stack(rows)).permute(0, 3, 1, 2).to(device)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def publish(args, actor, root):
    path = actor.export(root / 'weights')
    r = httpx.post(args.endpoint.rstrip('/') + '/weights',
                   json=dict(path=str(path), version=actor.version), timeout=600)
    r.raise_for_status()
    if not r.json().get('ok'):
        raise RuntimeError(f'engine rejected weights: {r.text}')


def run(args):
    root = Path(args.directory).resolve()
    if root.exists():
        raise ValueError('use a fresh directory; block-state resume is not implemented')
    stats = httpx.get(args.endpoint.rstrip('/') + '/stats', timeout=10)
    stats.raise_for_status()
    status = stats.json()
    if status['sessions'] or status.get('waiting', 0) or status['version'] != 0:
        raise ValueError('requires a private fresh engine (version 0, no sessions)')
    root.mkdir(parents=True)
    atomic_json(root / 'config.json', vars(args) | {'algorithm': 'block-a2c-gae', 'policy_context': 'bounded-text-history-current-image'})
    torch.manual_seed(args.seed)
    actor = Trainer(args.model, args.device, lr=args.actor_lr, chunk_tokens=args.chunk_tokens)
    critic = ImageValue().to(args.device)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    if getattr(args, 'init_checkpoint', None):
        state = actor.load_state(args.init_checkpoint)
        critic.load_state_dict(state['critic'])
        critic_opt.load_state_dict(state['critic_opt'])
        del state
    publish(args, actor, root)
    command = [args.harness_python, '-m', 'craftax_rl.block_rollout', '--directory', str(root),
               '--endpoint', args.endpoint, '--envs', str(args.envs), '--horizon', str(args.horizon),
               '--updates', str(args.updates), '--seed', str(args.seed),
               '--reply-tokens', str(getattr(args, 'reply_tokens', 96)),
               '--history-turns', str(getattr(args, 'history_turns', 8)),
               '--history-chars', str(getattr(args, 'history_chars', 16000))]
    process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1])
    episodes_total = 0
    try:
        for block in range(args.updates):
            start = time.monotonic()
            atomic_json(root / 'status.json', dict(phase='collecting', block=block, version=actor.version, time=time.time()))
            atomic_json(root / f'command-{block:06d}.json', dict(version=actor.version))
            ready = root / f'ready-{block:06d}.json'
            while not ready.exists():
                if process.poll() is not None:
                    raise RuntimeError(f'collector exited early ({process.returncode})')
                if time.monotonic() - start > args.collection_timeout:
                    raise TimeoutError('block collection timed out; no optimizer update applied')
                time.sleep(.2)
            atomic_json(root / 'status.json', dict(phase='updating', block=block, version=actor.version, time=time.time()))
            batch = json.loads(ready.read_text())
            if batch['version'] != actor.version:
                raise ValueError('stale block')
            lanes = batch['lanes']
            rows = [r for lane in lanes for r in lane['transitions']]
            obs = images([r['observation'] for r in rows], args.device)
            with torch.no_grad():
                values = critic(obs).cpu().tolist()
                bootstrap = critic(images([lane['bootstrap'] for lane in lanes], args.device)).cpu().tolist()
            advantages, targets, offset = [], [], 0
            for lane, tail in zip(lanes, bootstrap):
                transitions = lane['transitions']; length = len(transitions)
                a, target = gae([r['reward'] for r in transitions], values[offset:offset+length],
                                [r['terminated'] for r in transitions], tail, args.gamma, args.gae_lambda)
                advantages.extend(a); targets.extend(target); offset += length
            # Validate ALL records before accumulating any gradient.
            records = [torch.load(r['record'], map_location='cpu', weights_only=False) for r in rows]
            for record in records:
                if len(record['forced']) != 1 or not record['versions'].numel():
                    raise ValueError('expected one complete sampled turn per record')
                if bool((record['versions'] != actor.version).any()):
                    raise ValueError('mixed/stale sampler weights; aborting block')
            collected = time.monotonic()
            for record, advantage in zip(records, advantages):
                actor.episode(record, advantage, len(rows), backward=True)
            # One value update on fixed, detached GAE targets, using pre-update V.
            critic_opt.zero_grad(set_to_none=True)
            value_loss = .5 * (critic(obs) - torch.tensor(targets, device=args.device)).square().mean()
            if not torch.isfinite(value_loss):
                raise ValueError('non-finite value loss; aborting block')
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in actor.master):
                raise ValueError('non-finite actor gradient; aborting block')
            grad_norm = actor.step()
            critic_opt.step()
            actor.save_state(root / 'checkpoint.tmp', extra=dict(critic=critic.state_dict(),
                             critic_opt=critic_opt.state_dict(), config=vars(args), block=block))
            (root / 'checkpoint.tmp').replace(root / 'checkpoint.pt')
            publish(args, actor, root)  # next block is released only after successful weight publication
            completed = [e for lane in lanes for e in lane['completed']]
            episodes_total += len(completed)
            metric = dict(block=block, version=actor.version, step=actor.version, time=time.time(),
                          step_seconds=time.monotonic()-start, episodes_total=episodes_total,
                          env_return_mean=(sum(e['env_return'] for e in completed)/len(completed) if completed else None),
                          grad_norm=grad_norm, transitions=len(rows),
                          completed_episodes=len(completed), completed=completed,
                          collection_seconds=collected-start, update_seconds=time.monotonic()-collected,
                          mean_reward=sum(r['env_reward'] for r in rows)/len(rows),
                          invalid_rate=sum(not r['valid'] for r in rows)/len(rows),
                          value_loss=float(value_loss.detach()), actor_grad_norm=grad_norm)
            with (root / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(metric) + '\n')
            print(json.dumps(metric), flush=True)
            if (root / 'STOP').exists():
                break  # checkpoint and publication complete: safe stop requested
            if not args.keep_records:
                shutil.rmtree(root / f'block-{block:06d}')
    finally:
        atomic_json(root / 'status.json', dict(phase='stopped', version=actor.version, time=time.time()))
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', required=True)
    p.add_argument('--endpoint', required=True, help='private engine URL ending /v1')
    p.add_argument('--model', default='/data/models/Qwen3.5-0.8B')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--harness-python', default='/data/envs/harness/bin/python')
    p.add_argument('--envs', type=int, default=8)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--reply-tokens', type=int, default=96)
    p.add_argument('--history-turns', type=int, default=8, help='recent reasoning/action/outcome turns per game; 0 disables')
    p.add_argument('--history-chars', type=int, default=16000, help='maximum serialized history characters')
    p.add_argument('--init-checkpoint', help='restore actor/critic/optimizers into a NEW run with freshly reset games')
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--gae-lambda', type=float, default=.95)
    p.add_argument('--actor-lr', type=float, default=1e-6)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--chunk-tokens', type=int, default=8192)
    p.add_argument('--collection-timeout', type=float, default=3600)
    p.add_argument('--keep-records', action='store_true')
    args = p.parse_args()
    if min(args.envs, args.horizon, args.updates, args.collection_timeout, args.actor_lr, args.critic_lr, args.reply_tokens) <= 0:
        p.error('counts, timeout and learning rates must be positive')
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1):
        p.error('gamma and GAE lambda must be in [0, 1]')
    if args.history_turns < 0 or args.history_chars < 512:
        p.error('history turns must be nonnegative; history chars must be at least 512')
    run(args)


if __name__ == '__main__':
    main()
