import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
from craftax_rl.block_replay import EpisodeReplay
from craftax_rl.action_format import ACTION_INSTRUCTION
from craftax_rl.history import TurnHistory
import unittest

from craftax_rl.block_credit import gae


class GAETests(unittest.TestCase):
    def test_nonterminal_block_bootstraps(self):
        advantages, targets = gae([1, 2], [.5, 1], [False, False], 4, gamma=.5, lam=1)
        self.assertEqual(advantages, [2.5, 3])
        self.assertEqual(targets, [3, 4])

    def test_terminal_masks_bootstrap_and_reset_episode(self):
        advantages, targets = gae([1, 2, 3], [.5, 1, 9], [False, True, False], 10, gamma=1, lam=1)
        self.assertEqual(advantages, [2.5, 1, 4])
        self.assertEqual(targets, [3, 2, 13])
        self.assertEqual(gae([2], [1], [True], 999)[1], [2])

    def test_lambda_zero_is_one_step_td(self):
        self.assertEqual(gae([1, 2], [.5, 1], [False, False], 4, .5, 0)[0], [1, 3])

    def test_bad_inputs(self):
        for args in [([], [], [], 0), ([1], [], [True], 0), ([1], [0], [False], float('nan'))]:
            with self.assertRaises(ValueError):
                gae(*args)


class BlockCollectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_collector_pauses_before_episode_ends_and_preserves_state(self):
        await self.check_collector(terminal_at=100)

    async def test_actual_collector_resets_only_at_terminal(self):
        await self.check_collector(terminal_at=3)

    async def check_collector(self, terminal_at):
        source = Path(__file__).resolve().parents[1] / 'craftax_rl/block_rollout.py'
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name in ('run', 'atomic_json')]
        env_instances = []

        class State(int):
            @property
            def timestep(self): return int(self)
            @property
            def player_health(self): return 0 if self >= terminal_at else 9

        class Env:
            def __init__(self, *args):
                self.resets = 0; self.steps = 0; env_instances.append(self)
            def warmup(self): pass
            def reset(self, seed):
                self.resets += 1
                return seed, State(0)
            def png(self, state): return str(state).encode()
            def step(self, key, state, action):
                self.steps += 1
                return key, State(state+1), 0., state+1 >= terminal_at

        prompts = []
        class Client:
            def __init__(self, *args, **kwargs): pass
            async def chat(self, *args, **kwargs):
                prompts.append(args[0][-1]['text'])
                return dict(choices=[dict(message=dict(content='NOOP'))])
            async def end_session(self, session): pass
            async def close(self): pass

        async def records(*args): return []
        namespace = dict(Path=Path, json=json, asyncio=asyncio, time=time, ACTION_INSTRUCTION=ACTION_INSTRUCTION,
                         replace=lambda p, **kw: SimpleNamespace(**(vars(p) | kw)), EpisodeReplay=EpisodeReplay, TurnHistory=TurnHistory, game=SimpleNamespace(Craftax=Env, stats=lambda s: {}, inventory=lambda s: {}, unlocked=lambda s: [], outcome=lambda *a: 'no visible effect'),
                         ModelClient=Client, parse_action=lambda a: a, split_reply=lambda a, b: ('', a, True),
                         user_turn=lambda text, png: {'text': text}, first_turn=lambda x: '', feedback=lambda *a: 'previous feedback', RULES='', wait_for_records=records,
                         PROFILES={'qwen3_5_engine': SimpleNamespace(tile_pixels=64, max_tokens=16, budget_penalty=-1, system_prefix='')})
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = SimpleNamespace(directory=d, seed=0, envs=1, horizon=2, updates=2, endpoint='unused')
            (root / 'command-000000.json').write_text('{"version":0}')
            task = asyncio.create_task(namespace['run'](args))
            try:
                for _ in range(100):
                    if (root / 'ready-000000.json').exists(): break
                    await asyncio.sleep(.01)
                self.assertTrue((root / 'ready-000000.json').exists())
                self.assertFalse(task.done())
                self.assertEqual(env_instances[0].steps, 2)
                self.assertEqual(env_instances[0].resets, 1)
                first = json.loads((root / 'ready-000000.json').read_text())
                self.assertEqual(first['lanes'][0]['completed'], [])
                # Trainer may now update; no command means no further game steps.
                await asyncio.sleep(.12)
                self.assertEqual(env_instances[0].steps, 2)
                (root / 'command-000001.json').write_text('{"version":1}')
                await asyncio.wait_for(task, 3)
                second = json.loads((root / 'ready-000001.json').read_text())
                rows = second['lanes'][0]['transitions']
                self.assertEqual(rows[0]['episode_step'], 3)
                self.assertEqual(second['version'], 1)
                self.assertNotIn('<recent_turns>', prompts[0])
                self.assertIn('\"step\": 0', prompts[1])
                self.assertIn('\"step\": 1', prompts[2])
                if terminal_at == 3:
                    self.assertNotIn('<recent_turns>', prompts[3])
                else:
                    self.assertIn('\"step\": 2', prompts[3])
                self.assertEqual(env_instances[0].steps, 4)
                replay = root / 'episode-000000-lane-000'
                replay_rows = [json.loads(line) for line in (replay / 'steps.jsonl').read_text().splitlines()]
                self.assertEqual([r['step'] for r in replay_rows], list(range(min(4, terminal_at))))
                self.assertEqual([r['block'] for r in replay_rows[:3]], [0, 0, 1])
                meta = json.loads((replay / 'meta.json').read_text())
                self.assertEqual(meta['status'], 'finished')
                self.assertTrue((replay / 'frames' / meta['final_frame']).exists())
                if terminal_at == 3:
                    self.assertTrue(rows[0]['terminated'])
                    self.assertEqual(rows[1]['episode_step'], 1)
                    self.assertEqual(rows[1]['episode'], 1)
                    self.assertEqual(env_instances[0].resets, 2)
                else:
                    self.assertEqual(rows[1]['episode_step'], 4)
                    self.assertEqual(env_instances[0].resets, 1)
            finally:
                if not task.done():
                    task.cancel()
                    try: await task
                    except asyncio.CancelledError: pass

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch not installed')
class CriticTests(unittest.TestCase):
    def test_production_critic_learns_detached_bootstrap_targets(self):
        source = Path(__file__).resolve().parents[1] / 'craftax_rl/block_train.py'
        tree = ast.parse(source.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ImageValue')
        namespace = dict(nn=torch.nn)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
        torch.manual_seed(1)
        critic = namespace['ImageValue']()
        obs = torch.zeros(2, 3, 84, 84)
        with torch.no_grad():
            values = critic(obs).tolist()
        _, targets = gae([1., 1.], values, [False, True], 0., gamma=.99, lam=.95)
        target = torch.tensor(targets)
        optimizer = torch.optim.SGD(critic.parameters(), lr=.01)
        before = (critic(obs) - target).square().mean()
        optimizer.zero_grad()
        before.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None))
        optimizer.step()
        after = (critic(obs) - target).square().mean()
        self.assertLess(after.item(), before.item())
        self.assertEqual(tuple(critic(obs).shape), (2,))
        self.assertFalse(target.requires_grad)


@unittest.skipIf(torch is None, 'torch not installed')
class TrainerBarrierTests(unittest.TestCase):
    def test_production_trainer_updates_then_releases_next_live_block(self):
        import shutil
        import time
        source = Path(__file__).resolve().parents[1] / 'craftax_rl/block_train.py'
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and n.name in ('ImageValue', 'run', 'publish')]
        events, advantages, gae_inputs, critic_states = [], [], [], []
        actor_ref = []

        class Actor:
            def __init__(self, *a, **kw):
                self.version = 0; self.master = [torch.tensor(1., requires_grad=True)]; actor_ref.append(self)
            def export(self, directory):
                events.append(('publish', self.version))
                return Path(directory) / 'fake.safetensors'
            def episode(self, record, advantage, norm, backward):
                advantages.append(advantage)
                self.master[0].grad = torch.tensor(advantage)
                events.append(('gradient', self.version))
            def step(self):
                events.append(('step', self.version)); self.version += 1
                self.master[0].grad = None
                return 1.
            def save_state(self, path, extra):
                critic_states.append({k: v.clone() for k, v in extra['critic'].items()})
                torch.save(extra, path)
                events.append(('checkpoint', self.version))

        class Response:
            text = ''
            def raise_for_status(self): pass
            def json(self): return dict(version=0, sessions=0, waiting=0, ok=True)

        class Process:
            returncode = 0
            def __init__(self, *a, **kw): self.running = True
            def poll(self): return None if self.running else 0
            def terminate(self): self.running = False
            def wait(self, **kw): self.running = False

        def atomic(path, value):
            path.write_text(json.dumps(value))
            if path.name.startswith('command-'):
                version = value['version']
                events.append(('collect', version))
                # This fake persistent game reaches a terminal only in block two.
                record = path.parent / f'record-{version}.pt'
                torch.save(dict(forced=torch.tensor([False]), versions=torch.tensor([version])), record)
                row = dict(record=str(record), observation='obs', reward=1., env_reward=1.,
                           terminated=version == 1, valid=True)
                completed = [] if version == 0 else [dict(length=2, env_return=2.)]
                batch = dict(version=version, lanes=[dict(transitions=[row], bootstrap='bootstrap', completed=completed)])
                ready = path.with_name(path.name.replace('command', 'ready'))
                ready.write_text(json.dumps(batch))

        def checked_gae(rewards, values, terminal, bootstrap, gamma, lam):
            gae_inputs.append((rewards, values, terminal, bootstrap))
            return gae(rewards, values, terminal, bootstrap, gamma, lam)

        namespace = dict(torch=torch, nn=torch.nn, Path=Path, json=json, time=time, shutil=shutil,
                         Trainer=Actor, atomic_json=atomic, gae=checked_gae,
                         httpx=SimpleNamespace(get=lambda *a, **kw: Response(), post=lambda *a, **kw: Response()),
                         subprocess=SimpleNamespace(Popen=Process, TimeoutExpired=TimeoutError),
                         images=lambda paths, device: torch.zeros(len(paths), 3, 84, 84), __file__=str(source))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'fresh'
            args = SimpleNamespace(directory=str(root), endpoint='unused', seed=3, model='fake', device='cpu',
                                   actor_lr=1e-6, critic_lr=.001, chunk_tokens=64, harness_python='fake',
                                   envs=1, horizon=1, updates=2, collection_timeout=2, gamma=.9,
                                   gae_lambda=.95, keep_records=True)
            namespace['run'](args)
            self.assertEqual(events, [('publish', 0), ('collect', 0), ('gradient', 0), ('step', 0),
                                      ('checkpoint', 1), ('publish', 1), ('collect', 1), ('gradient', 1),
                                      ('step', 1), ('checkpoint', 2), ('publish', 2)])
            self.assertEqual(actor_ref[0].version, 2)
            self.assertEqual(gae_inputs[0][2], [False])
            self.assertAlmostEqual(advantages[0], 1 + .9*gae_inputs[0][3] - gae_inputs[0][1][0])
            self.assertEqual(gae_inputs[1][2], [True])
            self.assertAlmostEqual(advantages[1], 1 - gae_inputs[1][1][0])
            self.assertTrue(any(not torch.equal(critic_states[0][k], critic_states[1][k]) for k in critic_states[0]))
            metrics = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([m['completed_episodes'] for m in metrics], [0, 1])
            self.assertEqual([m['version'] for m in metrics], [1, 2])
