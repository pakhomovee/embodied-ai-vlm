# Goal-conditioned PPO-RNN V3

Trains two actor FiLM layers and a shared goal embedding from successful first-outcome branches of a frozen Craftax PPO-RNN. See [the design](GOAL_CONDITIONING_V3.md).

The model has **68,320 trainable parameters**, with 736 in the goal embedding and 33,792 in each FiLM projection. The pretrained PPO-RNN is frozen.

From the repository root:

```bash
uv sync --project ppo-rnn-goal-v3 --frozen
uv run --project ppo-rnn-goal-v3 --frozen python ppo-rnn-goal-v3/train.py
```

HPC uses `ppo-rnn-goal-v3/run_on_hpc.sh` and the locked `cuda12` extra. Metrics and checkpoints are stored under the experiment's `artifacts/` locally and under `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v3/runs/<job-id>/` on HPC. After 21 rounds, held-out success was **46.5% (93/200)** for the conditioned policy and **10% (20/200)** for neutral on the same trials.

## Learning curves

![Job 1993546 learning curves through round 21](results/learning_curves_1993546.png)

Open the interactive viewer from the repository root. Hover over points for exact values and use the toolbar to zoom or pan.

```bash
uv run --project ppo-rnn-goal-v3 --frozen python ppo-rnn-goal-v3/ppo_rnn_goal_v3_viewer.py
```

## Gameplay player

Run from the repository root to open the browser player. Choose a goal and press **Step** or **Run freely**. The player uses the completed HPC checkpoint in `artifacts/1993546/best.msgpack` when available, or the local `artifacts/best.msgpack`.

```bash
uv run --project ppo-rnn-goal-v3 --frozen python ppo-rnn-goal-v3/ppo_rnn_goal_v3_player.py
```

If the browser stays closed, open http://127.0.0.1:8768.
