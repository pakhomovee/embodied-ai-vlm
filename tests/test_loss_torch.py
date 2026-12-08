"""CPU autograd checks of production loss/episode methods; no model/GPU allocation."""
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch not installed; run in server RL environment')
class LossTests(unittest.TestCase):
    def test_production_episode_matches_direct_loss_across_chunks(self):
        source = Path(__file__).resolve().parents[1] / 'craftax_rl/trainer.py'
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'token_terms']
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Trainer')
        episode = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'episode')
        nodes.append(episode)
        namespace = dict(torch=torch, EPS=1e-6, __name__='craftax_rl.test_loss', __package__='craftax_rl',
                         Carry=lambda: None, checkpoint=lambda fn, *a, **kw: fn(*a))
        weights = torch.tensor([[.2, -.3, .1]] * 12, requires_grad=True)
        stream = SimpleNamespace(ids=torch.tensor([0, 0, 0, 1, 2, 0, 0, 0, 2, 1, 0, 0]),
                                 round_start=torch.tensor([2, 6, 12]), window=torch.tensor([0, 1]),
                                 pixels=[torch.zeros(1), torch.zeros(1)], grids=[torch.zeros(1), torch.zeros(1)])
        namespace.update(stream_from_record=lambda *a: stream, plan_chunks=lambda *a: [(0, 1), (1, 2)],
                         forward_chunk=lambda m, s, c, ra, rb, e, **kw:
                         (weights[0 if ra == 0 else 6:6 if rb == 1 else 12], 0 if ra == 0 else 6))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        model = SimpleNamespace(logits=lambda hidden: hidden, image_embeds=lambda *a, **kw: None)
        indices = torch.tensor([3, 4, 8, 9])  # injected/prompt tokens stay masked
        sampled = torch.zeros(12, dtype=torch.bool); sampled[indices] = True
        lp = torch.log_softmax(weights.detach()[indices-1], -1)
        rec = dict(sampled=sampled, logp=lp.gather(1, stream.ids[indices, None]).squeeze(1),
                   topk_ids=torch.zeros((4, 1), dtype=torch.long), topk_logp=lp[:, :1],
                   forced=[False, True], round_start=stream.round_start)
        fake = SimpleNamespace(model=model, device='cpu', chat=None, chunk_tokens=100, window_budget=100,
                               slice_tokens=1, _accumulate=lambda: None)
        st = namespace['episode'](fake, rec, [2., -3.], 2, backward=True)
        actual = weights.grad.clone(); weights.grad = None
        expected = namespace['token_terms'](model, weights[indices-1], stream.ids[indices], rec['logp'],
                                            rec['topk_ids'], rec['topk_logp'], torch.tensor([2., 2., -3., -3.]))[0] / 2
        expected.backward()
        torch.testing.assert_close(actual, weights.grad)
        self.assertAlmostEqual(st['loss'], expected.item(), places=5)
        self.assertEqual(st['sampled'], 4)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue((actual[[0, 1, 4, 5, 6, 9, 10, 11]] == 0).all())
