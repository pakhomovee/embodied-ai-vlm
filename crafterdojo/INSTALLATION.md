# CrafterDojo installation report

## Setup on macOS arm64

Run from `crafterdojo`. If the checkout and environment are already set up, start at verification.

```bash
git clone https://github.com/frechele/CrafterDojo upstream
cd upstream
git checkout 6abed3299d66c7050bd005483779b909c7a2a8ce
uv venv --python 3.12
uv pip install --no-sources -e '.[crafterclip]' 'craftax==1.4.5' 'gymnasium>=1.1.0' 'jax==0.7.1'
UV_NO_SYNC=1 UV_NO_CACHE=1 HF_HUB_DISABLE_XET=1 uv run bash scripts/download_weights.sh
```

The upstream `uv sync --extra env --extra crafterclip` requests CUDA JAX. Craftax 1.4.5 supplies the renderer removed in 1.7, and disabling Xet avoids the download failure seen here. Tested with uv 0.11.16, Python 3.12.13, CrafterDojo 1.0.0, PyTorch 2.9.1, JAX 0.7.1 and safetensors 0.8.0.

## Verify from `upstream/`

```bash
export OMP_NUM_THREADS=2
uv run --no-cache --no-sync python ../verify_checkpoints.py

uv run --no-cache --no-sync python main.py mode=eval runner=vpt/bc env=craftax_pixels \
  runner.model=models/vpt/base.yaml runner.weights=models/vpt/base.safetensors \
  eval.n_episodes=1 eval.n_workers=1 eval.debug=true fabric.accelerator=cpu

# Cache the CLIP tokenizer once with network access.
export HF_HOME="$PWD/.venv/huggingface"
uv run --no-cache --no-sync python -c \
  'from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")'

HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 uv run --no-cache --no-sync python main.py \
  mode=eval runner=steve1/bc env=craftax_dojo env.task=harvest_sapling \
  'runner.eval.instruction=collect a sapling' +env.summary_only=true \
  eval.n_episodes=1 eval.n_workers=1 eval.debug=true fabric.accelerator=cpu
```

## Interactive player from the repository root

The game opens paused. Type an instruction and press Enter, then click Resume.

```bash
./crafterdojo/play_steve1.py
```

## Results

All six v1.0 checkpoints matched SHA-256 and loaded strictly. The verifier prints exact parameter counts and checks all 454 shared CrafterCLIP aliases. CrafterCLIP produced a finite 512-dimensional video embedding.

- **VPT-base** completed 10,000 steps with return 22 and 22/22 achievements. [Episode summary](upstream/outputs/vpt_bc/2026-12-11_16-25-19_local/summary/episode_0000.json).
- **Steve-1** collected a sapling in 12 steps. [Episode summary](upstream/outputs/steve1_bc/2026-12-11_16-32-03_local/summary/episode_0000.json).

The policies take `144×144×3` RGB `uint8` frames and output one of 17 discrete actions. Steve-1 also takes a 512-dimensional goal embedding. CrafterCLIP takes channels-first clips and uses a 77-token text context.

Tiny and large were load-tested only. GPU execution, retrieval quality and benchmark reproduction were outside the smoke test. Datasets are optional for verification. [CrafterPlay and CrafterCaption downloads](https://github.com/frechele/CrafterDojo#datasets).
