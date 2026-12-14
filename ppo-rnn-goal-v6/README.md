# Running v6

From the repository root, install the locked environment and run the local checks.

```bash
uv sync --project ppo-rnn-goal-v6 --frozen
uv run --project ppo-rnn-goal-v6 --frozen python ppo-rnn-goal-v6/test_training.py
```

On the HPC login node, follow [HPC.md](../hpc-cluster-docs/HPC.md) to prepare the frozen CUDA environment and submit one job.

```bash
uv sync --project ppo-rnn-goal-v6 --frozen --extra cuda12
mkdir -p /work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v6/logs
sbatch ppo-rnn-goal-v6/run_on_hpc.sh
```

Slurm writes runs to `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v6/runs/<job-id>/` and logs to the sibling `logs/` directory. Copy the run directory into `ppo-rnn-goal-v6/results/` to generate the report.

```bash
uv run --project ppo-rnn-goal-v6 --frozen python ppo-rnn-goal-v6/report.py
```
