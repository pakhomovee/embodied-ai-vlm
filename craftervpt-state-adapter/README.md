# CrafterVPT-tiny state adapter

CrafterVPT-tiny rolls out Craftax-Classic and provides a 128-dimensional target from its image projection, just before recurrence. Each saved pair contains a 1,357-dimensional state vector and the embedding from the same timestep. The state vector uses Craftax's symbolic observation plus visible arrow positions and directions. Frame rendering uses the game's random key for lighting noise, so some visual variation is absent from the state vector.

A small MLP fits the embedding with MSE and selects its checkpoint on held-out episodes. In deployment the MLP replaces Tiny's image preprocessing and CNN projection. Tiny's Transformer-XL, action head and value head use their pretrained weights.

## Run

From this directory, set up the existing [CrafterDojo checkout and Tiny weights](../crafterdojo/INSTALLATION.md), then run:

```sh
uv sync
uv run pipeline.py check
```

Later, to collect the pilot and train the adapter:

```sh
uv run pipeline.py collect artifacts/pilot
uv run pipeline.py train artifacts/pilot artifacts/adapter.pt --epochs 200 --patience 12
```

Training stops after 12 epochs without a validation MSE improvement of at least 0.00001, with a cap of 200 epochs. The pilot uses 12 seeded episodes capped at 2,048 steps and saves every fourth state. It stores at most 6,144 float16 pairs (17.4 MiB), with frames discarded immediately. Training memory-maps the pairs and shuffles minibatches. To use a trained checkpoint, call `load_state_policy` and pass the result of `encode_state(symbolic, state)` as a batch of float32 features under the policy's existing `img` key. Initialize the recurrent memory at each episode reset.

## Local setup

PyPI DNS was unavailable during verification. This fallback populated the experiment's own Python 3.12 uv environment from the already working CrafterDojo installation on the same machine:

```sh
uv venv --python 3.12
cp -cR ../crafterdojo/upstream/.venv/lib/python3.12/site-packages/. .venv/lib/python3.12/site-packages/
uv run --no-sync --no-cache pipeline.py check
```

## Results

The CPU smoke test collected eight real pairs across two Tiny episodes and verified that the state-only policy produces an action and a finite value. The rollout ran at about 98 frames/s after a five-second JAX warm-up, with 787 MiB peak process memory during the check. Budget about 4–5 minutes for the maximum-length pilot. The MLP forward and gradient computation took about 1 ms per batch of 256. Budget under a minute for 20 pilot epochs on CPU, including loading and checkpointing. This estimate uses synthetic gradients without parameter updates.

The pilot produced 3,356 pairs in 144 seconds, with 2,648 training pairs and 708 validation pairs from two held-out episodes. Training stopped at epoch 50. The best checkpoint was epoch 38 with a validation MSE of 1.045063, down from 2.129657 at epoch 1. The constant mean embedding baseline scored 1.413142 on the same validation episodes. The reloaded adapter completed a 64-step state-only gameplay smoke test. Gameplay performance has yet to be benchmarked.

## Gameplay benchmark

```sh
uv run benchmark.py artifacts/adapter.pt artifacts/gameplay-benchmark.json
```

Both policies sample actions on the same 12 unseen map seeds (10000–10011), with one episode per seed and a 2,048-step cap. The benchmark uses one environment and two PyTorch CPU threads. End-to-end throughput includes observation preprocessing, inference and simulation. Action latency includes preprocessing and inference. Timings exclude warm-up and environment reset.

| Metric | Tiny with images | Tiny with state adapter |
| --- | ---: | ---: |
| End-to-end steps/s | 101.2 | 600.8 |
| Action latency | 8.89 ms | 0.96 ms |
| Mean episode reward | 19.42 | 1.40 |
| Mean achievements unlocked | 19.83 | 2.33 |
| Craftax achievement score | 83.41 | 1.64 |
| Mean episode steps | 1,484 | 161 |
| Episodes surviving to the cap | 7/12 | 0/12 |

The adapter placed a crafting table once and crafted no wood pickaxes. Image-based Tiny placed a table and crafted a wood pickaxe on every seed. Per-seed results and achievement rates are in `artifacts/gameplay-benchmark.json`.

## Teacher-forced fine-tuning

Collect fresh, contiguous Tiny episodes and fine-tune the existing adapter:

```sh
uv run pipeline.py collect artifacts/teacher-forced --episodes 12 --seed 100 --stride 1 --policy-targets
uv run distill_policy.py artifacts/teacher-forced artifacts/adapter.pt artifacts/adapter-distilled.pt
uv run benchmark.py artifacts/adapter-distilled.pt artifacts/distilled-gameplay-benchmark.json
```

Tiny produces the actions that drive the environment and supplies a soft target over all 17 actions at each step. The cache stores state features, the teacher embedding, and teacher log probabilities in float16 (at most 70.4 MiB for this run). Fine-tuning uses `KL(teacher || student) + 0.1 × embedding MSE`. Only the MLP is optimized. The student carries its own recurrent context across 64-step chunks and detaches it at chunk boundaries to bound gradient memory.

Validation holds out whole episodes and reports action KL, top-1 action agreement, and embedding MSE. The best validation KL selects the checkpoint, including the starting adapter if fine-tuning never improves it. The gameplay benchmark still tests the policy on its own actions.
