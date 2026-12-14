# PPO-RNN goal conditioning v6

A single Craftax Classic experiment trains direct outcome-to-FiLM with PPO and a revised action penalty. See the [design](GOAL_CONDITIONING_V6.md) and [run instructions](README.md).

## Intermediate results

These reference plots use the saved snapshot of HPC job `1996314` through seven training rounds. Full training results are pending.

![Learning curves and training diagnostics](learning_curves.png)

![Detailed loss curves](loss_curves.png)

From the repository root, regenerate the plots from the saved metrics with:

```bash
uv run --project ppo-rnn-goal-v6 --frozen python ppo-rnn-goal-v6/report.py
cp ppo-rnn-goal-v6/results/1996314/learning_curves.png ppo-rnn-goal-v6/learning_curves.png
uv run --project ppo-rnn-goal-v6 --frozen python ppo-rnn-goal-v6/plot_losses.py
```
