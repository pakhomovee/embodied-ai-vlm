# PPO-RNN goal conditioning v7

Full-data PPO training with intact successful branch groups and regularization over all trajectories. See [design](GOAL_CONDITIONING_V7.md) and [run instructions](README.md).

## Intermediate results

Snapshot of HPC job `1996996` through 259 training rounds. Training is still running. Fixed validation success rose from 47.5% at round 0 to 59.0% at round 258, peaking at 61.0% at round 210. Final evaluation is pending.

![Learning curves and training diagnostics](learning_curves.png)

![Detailed loss curves](loss_curves.png)

From the repository root, regenerate the plots from the saved metrics with:

```bash
uv run --project ppo-rnn-goal-v7 --frozen python ppo-rnn-goal-v7/report.py
cp ppo-rnn-goal-v7/results/1996996/learning_curves.png ppo-rnn-goal-v7/learning_curves.png
uv run --project ppo-rnn-goal-v7 --frozen python ppo-rnn-goal-v7/plot_losses.py
```
