# Goal-conditioned PPO-RNN V3

Trains two actor FiLM layers and a shared goal embedding from successful first-outcome branches of a frozen Craftax PPO-RNN. See [the design](GOAL_CONDITIONING_V3.md).

The model has **68,320 trainable parameters**, with 736 in the goal embedding and 33,792 in each FiLM projection. The pretrained PPO-RNN is frozen.

From the repository root:

```bash
uv sync --project ppo-rnn-goal-v3 --frozen
uv run --project ppo-rnn-goal-v3 --frozen python ppo-rnn-goal-v3/train.py
```

HPC uses `ppo-rnn-goal-v3/run_on_hpc.sh` and the locked `cuda12` extra. Metrics and checkpoints are stored under the experiment's `artifacts/` locally and under `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v3/runs/<job-id>/` on HPC. Full-run results are pending.
