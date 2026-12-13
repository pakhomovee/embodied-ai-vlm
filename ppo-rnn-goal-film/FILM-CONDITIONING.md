# FiLM goal conditioning

This Craftax-Classic experiment uses the [v2 training recipe](../ppo-rnn-goal-v2/GOAL_CONDITIONING.md). A 32-dimensional goal embedding projects to a learned scale and shift for each of the 128 adapter features before ReLU. The adapter predicts a residual over the frozen PPO-RNN logits, and neutral goals bypass the residual. FiLM has 144,753 trainable parameters versus 140,401 for v2.

## Architecture

```mermaid
flowchart LR
    observation["Symbolic observation · 1,345 features"] --> encoder["Frozen dense encoder · 512 + ReLU"]
    encoder --> gru["Frozen GRU · 512"]
    reset["Episode reset flag"] --> gru
    gru --> actor1["Frozen actor first layer · 512 + ReLU"]
    actor1 --> actor2["Frozen actor remaining layers · 512 → 17"]
    gru --> critic["Frozen critic · 512 → 512 → 1"]
    gru --> concat["Concatenate · 1,041 features"]
    actor1 --> concat
    actor2 --> concat
    concat --> features["Trainable state layer · 1,041 → 128"]
    goal["Goal ID · 32-dimensional embedding"] --> film["Trainable FiLM layer · 32 → scale and shift"]
    features --> modulate["Scale and shift 128 features · ReLU"]
    film --> modulate
    modulate --> adapter["Trainable output layer · 128 → 17"]
    actor2 --> policy["Categorical policy · 17 actions"]
    adapter -->|"Add residual for non-neutral goals"| policy
```

As in v2, the adapter receives the frozen GRU output, first actor activation and baseline logits. Instead of concatenating the goal embedding to those inputs, FiLM uses it to scale and shift the adapter's 128 hidden features: `(1 + scale) * features + shift`. ReLU and optional dropout follow. The output layer starts at zero, and neutral goal 0 uses the original actor logits exactly. The recurrent carry and value depend only on observation history. The FiLM adapter and embedding have 144,753 trainable parameters.

The A100 runs use seed 0, 21 training rounds, and the same 200 held-out rollout trials at each evaluation. The Slurm jobs are **1989154** for v2 and **1993528** for FiLM.

At round 21, FiLM succeeded on 143/200 trials (71.5%), versus 138/200 (69.0%) for v2. FiLM's best observed rate was 147/200 (73.5%) at round 18. Both runs use one training seed; the [comparison report](artifacts/1993528/comparison.md) includes uncertainty intervals and per-goal results.

Refresh the local success and loss comparison plots from the HPC run (requires SSH access and matplotlib):

```bash
python3 ppo-rnn-goal-film/refresh_plots.py
```

## Viewer

From the repository root, copy the trained checkpoint once the run finishes and launch the viewer.

```bash
uv sync --frozen --project ppo-rnn-goal-film
mkdir -p ppo-rnn-goal-film/artifacts
scp ullmann4@login1.hpc.uni-potsdam.de:/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film/runs/1993528/best_adapter.msgpack ppo-rnn-goal-film/artifacts/
uv run --project ppo-rnn-goal-film python ppo-rnn-goal-film/viewer.py
```

Open [the viewer](http://127.0.0.1:8767). It indicates whether the trained adapter is loaded.

## HPC

From the cluster repository root, submit with `sbatch ppo-rnn-goal-film/run_on_hpc.sh`. The workspace layout and dependency setup follow [HPC.md](../hpc-cluster-docs/HPC.md). Create the experiment's `logs` directory under `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film` before submitting and sync the environment with the `cuda12` extra.

Slurm job **1993537** compares FiLM with completed v2 job **1989154** after FiLM finishes. v2 reached 138/200 (69%) held-out successes at round 21. It writes the report to the FiLM run directory. To retrieve it from the repository root once the comparison finishes:

```bash
scp ullmann4@login1.hpc.uni-potsdam.de:/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film/runs/1993528/comparison.md ppo-rnn-goal-film/comparison.md
```

To regenerate it from the cluster repository root, run `ppo-rnn-goal-film/.venv/bin/python ppo-rnn-goal-film/compare.py`.
