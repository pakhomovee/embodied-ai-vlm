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
uv run pipeline.py train artifacts/pilot artifacts/adapter.pt
```

The pilot uses 12 seeded episodes capped at 2,048 steps and saves every fourth state. It stores at most 6,144 float16 pairs (17.4 MiB), with frames discarded immediately. Training memory-maps the pairs and shuffles minibatches. To use a trained checkpoint, call `load_state_policy` and pass the result of `encode_state(symbolic, state)` as a batch of float32 features under the policy's existing `img` key. Initialize the recurrent memory at each episode reset.

## Local setup

PyPI DNS was unavailable during verification. This fallback populated the experiment's own Python 3.12 uv environment from the already working CrafterDojo installation on the same machine:

```sh
uv venv --python 3.12
cp -cR ../crafterdojo/upstream/.venv/lib/python3.12/site-packages/. .venv/lib/python3.12/site-packages/
uv run --no-sync --no-cache pipeline.py check
```

## Results

The CPU smoke test collected eight real pairs across two Tiny episodes and verified that the state-only policy produces an action and a finite value. The rollout ran at about 98 frames/s after a five-second JAX warm-up, with 787 MiB peak process memory during the check. Budget about 4–5 minutes for the maximum-length pilot. The MLP forward and gradient computation took about 1 ms per batch of 256. Budget under a minute for 20 pilot epochs on CPU, including loading and checkpointing. This estimate uses synthetic gradients without parameter updates. Adapter quality has yet to be measured.
