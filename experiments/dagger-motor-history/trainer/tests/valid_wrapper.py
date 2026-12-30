"""Exercise all three canonical policy interfaces without starting a simulator."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["RUN_CODE"]) / "scripts"))
from validate_physical import Single, load_actor, mt, np, torch, wrapper

torch.set_num_threads(3)
actor, baseline, sha = load_actor(int(sys.argv[1]))
rng = np.random.default_rng(44)
for task in ("lift", "stack", "sort"):
    single = Single(actor, baseline)
    model = wrapper(single, task)
    model.reset()
    assert not model.offset.any() and np.isinf(model.slew[:5]).all()
    q = np.zeros((len(model.sides), 6), np.float32)
    q[:, 5] = 48
    prev = None
    for tick in range(22):
        obs = dict(state=dict(zip(model.sides, q.copy())),
                   images={v: rng.integers(0, 256, (480, 640, 3), np.uint8) for v in model.views},
                   prompt=next(k for k, v in mt.PROMPTS.items() if v == task))
        single.update_history(prev, q)
        prev = model.get_action(obs).reshape(-1, 6)
        assert prev.shape == q.shape and np.isfinite(prev).all()
        q = (0.5 * q + 0.5 * prev).astype(np.float32)
    assert single.history[:, :, 10].all()
    print(task, "wrapper passed", sha)
