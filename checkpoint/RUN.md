# Crafting checkpoint

## CPU

From the repository root run `bash setup.sh` and activate `.venv`. Set `OPENBLAS_NUM_THREADS=1`, `TMPDIR=$PWD/.runtime/tmp`, and `JAX_COMPILATION_CACHE_DIR=$PWD/.cache/jax`. Run the pilot with the original commands in the root README. For crafting, run the following in a fresh checkout. Collect dev first to calibrate the episode limits. Data generation always refuses an existing output directory.

```bash
python -m checkpoint.collect --split dev
python -m checkpoint.collect --split train
python -m checkpoint.bc --epochs 180 --overfit --out checkpoint/jobs/overfit
python -m checkpoint.bc --epochs 6 --out checkpoint/jobs/cnn
python -m checkpoint.evaluate --out checkpoint/jobs/cnn
python -m checkpoint.bc --kind gru --epochs 6 --out checkpoint/jobs/gru
python -m checkpoint.evaluate --kind gru --out checkpoint/jobs/gru
python -m checkpoint.bc --kind expert --epochs 6 --out checkpoint/jobs/expert
python -m checkpoint.evaluate --kind expert --mode oracle --out checkpoint/jobs/expert
python -m checkpoint.evaluate --kind expert --mode recipe --out checkpoint/jobs/expert
python -m checkpoint.recover
python -m checkpoint.evaluate --out checkpoint/jobs/control
python -m checkpoint.evaluate --out checkpoint/jobs/recovery
```

Set `CRAFTAX_DATA_ROOT` to the parent of a staged `data/` directory if using another local disk. Manifests in `checkpoint/metrics/{train,dev}.json` record the bytes and SHA-256 of every file. Source data and resumable checkpoints live separately from the source revision. The shard archive extracts under `checkpoint/data/` at repository root. Clone training takes four train shards, and offline evaluation takes one dev shard. The PPO smoke requires **zero shards**. Inference and resume need the associated state.msgpack or runner.msgpack file.

## Colab

The first Python entry is `t4_smoke.py` at repository root. It checks for a T4, installs Craftax and Flax 0.12.12 while retaining the Colab JAX version and its CUDA plugin in the Colab interpreter, then runs a fresh single Python training process. The observed runtime provides JAX 0.11.1. An additional CUDA plugin conflicts with its preinstalled backend. Run from a checkout of the supplied commit. Allow one active GPU job. Select a durable mounted output directory for work spanning runtime restarts or copy the output directory off the runtime before teardown.

```bash
python t4_smoke.py --out ppo-smoke
python t4_smoke.py --out ppo-smoke --resume --updates 20
```

For throughput, run each shape in a fresh process and a fresh output directory with `--envs 4`, `--envs 8`, and `--envs 16`, each with `--updates 20`. Each performs one additional warmup. Timed updates synchronize before the clock stops. Compare transitions/s at fixed 64-step rollouts, minibatches of 128 and three epochs. Use matched total environment transitions to compare learning. Retain successful smaller configurations if larger shapes exhaust memory. The JSONL contains per-update successes, episode counts and loss, peak host RSS and JAX allocator stats. Log T4 allocation time separately from the CPU smoke. No 5090 allocation.

The ordinary-start environment terminates on first native MAKE_WOOD_PICKAXE, native game termination, or the 32-action limit. PPO receives +1 on that achievement, 0 otherwise. Upstream defaults to symbolic Craftax, 1024 envs, 64 steps, four epochs, eight minibatches, width 512 and optional optimistic resets. Our implementation follows the upstream clipped policy/value losses, GAE (.99, .8), entropy .01, value coefficient .5, gradient clipping 1 and Adam 2e-4. We use the shared strided CNN, constant LR, explicit per-environment ordinary resets, FP32 training, uint8 rollout storage and the goal reward. Upstream switches to ActorCriticConv for pixel names. The paper's headline results concern symbolic observations. [Baseline revision](https://github.com/MichaelTMatthews/Craftax_Baselines/tree/7ce36fa05b84a2c9e758012f1e6da402e1e3a891) · [Paper](https://proceedings.mlr.press/v235/matthews24a.html)

## Planner jobs after the smoke

Stage both data splits and the trained CNN and expert checkpoints. On a T4 with PyTorch CUDA, install `transformers>=4.50,<5`, `accelerate` and the Craftax dependencies. The frozen planner uses batch one, FP16 and one current image. Only the action adapter trains. Each planning step rebuilds the prompt with the newest image, episode-start generated list and exact action-time prefix. For two consecutive actions, both use the most recent planner vector and each uses its own latest RGB. Training samples an empty through full prefix of a teacher instruction, aligned to each live demonstration image. The cache job checks suffix invariance on three examples. The completed-instruction comparator scores each allowed phrase under the frozen model at four-action intervals and uses the oracle experiment's same trained expert. The probe emits model answers and corresponding screenshots for scoring. The following GPU workflow awaits runtime validation.

```bash
python -m checkpoint.planner probe --out checkpoint/jobs/probe
python -m checkpoint.planner cache --out checkpoint/jobs/prefix --examples 512
python -m checkpoint.planner fit --out checkpoint/jobs/prefix --expert checkpoint/jobs/cnn
python -m checkpoint.planner trace --out checkpoint/jobs/prefix --expert checkpoint/jobs/cnn
python -m checkpoint.planner completed --out checkpoint/jobs/prefix --expert checkpoint/jobs/expert
```

The optional CPU hosted experiment uses `python -m checkpoint.api openai --out openai.jsonl` or `deepseek` with a fresh output file. It allows ten matched screens and up to twelve live calls, uses all 17 actions and stops on provider errors. The subscription-sharing error concerns unsupported API input items. The local PPO, cloning and planner entry points call no hosted chat API.

A paired trace starts at a teacher-reached native Task A decision with enough wood to place a table. The trace logs the initialization actions separately. Each scheduled thought and action comes from the model. Frame IDs, hashes, PNGs, token IDs, decoded prefixes and dispatch timestamps accompany the side-by-side GIF. Run `python -m checkpoint.planner episodes --out checkpoint/jobs/prefix --expert checkpoint/jobs/cnn` for ordinary-start whole episodes using alternating thought/action steps. Interleaving gives no evidence of overlapping hardware execution.

## Host handoff

On this VM, `.git` for the shared checkout is read-only. The source bundle contains the complete Git history for a clean launcher checkout. From the shared repository root, clone the release bundle to a fresh directory and invoke the host helper with the release SHA from the handoff. The helper verifies HEAD, reads the host worker’s own help, and prints the command before dispatch. Its `--print-only` flag displays the invocation. No chat or subscription API is involved.

For later offline fits, extract `checkpoint/crafting-shards.tar` at the new checkout root. For model reload or the planner trial, extract `checkpoint/model-checkpoints.tar` there as well. These archives are separate deliverables. The smoke entry does not read either archive. [Artifact checksums](metrics/artifacts.json)


## Shared GPU queue

The live queue accepts full Git bundles via an atomic rename. Its host worker runs one root-level `gpu_job.py` at a time and supplies `CRAFTAX_OUTPUT_DIR`. The status file shows queued or running work. After return, inspect both the application log and output archive, including on failed jobs. A missing success-marker download can mask the Python exception in the log. The saved experiment inputs include local uint8 shards, the original CNN and subgoal expert, and the projection fitted on the CPU from four returned planner-feature shards.

```bash
q=/root/workspaces/embodied-ai/gpu-queue
sha=$(git rev-parse HEAD)
stage=$(mktemp -d "$q/.submit.XXXXXXXX")
git bundle create "$stage/source.bundle" HEAD
mv "$stage/source.bundle" "$q/$sha.bundle"
rmdir "$stage"
cat "$q/status.json"
```

The completed-instruction job uses all 20 development maps in A, B and supplied-wood C. The partial-plan prototype scores full A and B episodes on the first five development seeds. Its matched scheduling traces use seed 3000. The FP16 model uses its pinned processor defaults, including the image tiling that also produced the cached training states. Cached image features may be reused for consecutive thought tokens on an identical frame. A new frame triggers a new image encoding.
