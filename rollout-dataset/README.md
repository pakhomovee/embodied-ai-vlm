# Craftax-Classic branching rollouts

Uses the pretrained PPO-RNN checkpoint in the sibling `craftax-ReMDM-planner` experiment for base episodes and stochastic, action-biased branches. Each retained state has at least two different first-event goals. Configure rollout lengths, checkpoint and balancing in `Config` in `generate.py`.

Branches from the same state share environment random keys at each step; policy sampling remains independent. Identical action prefixes therefore produce identical states. Datasets generated before this change need to be regenerated to have this property.

```sh
(cd rollout-dataset && uv sync)
(cd rollout-dataset && uv run python generate.py --seed 0 --num_base_episodes 10 --out data/)
(cd rollout-dataset && uv run python debug.py)
(cd rollout-dataset && uv run pytest)
```
```sh
(cd rollout-dataset && uv run python viewer.py)
```

Output: `records.jsonl` contains observations before each action plus the final observation; `states.npz` contains the full state pytree leaves indexed by state ID; `stats.json` contains configuration and counts. Restore with `restore_state` using a reset state as the tree template and replay with `rng_info.step_keys`. The parent is null because base episodes continue from their own trajectory, not a retained branch.

Assumes Craftax 1.5 Classic's `EnvState` and the sibling repository/checkpoint. Stationary event detection from two snapshots has inherent ambiguities: maxed food/drink can hide consumption, mob despawns and simultaneous transitions can obscure kills, and plant growth or other map changes can imitate placement. Simultaneous goal events are discarded. The feasibility test is a nearby heuristic, not a path planner. PPO is not goal-conditioned and rare goals may have few or no examples. No training is performed here.

Base episodes currently run serially and use only PPO-RNN; swapping the base policy requires editing `generate.py`. State checkpoints are replayable, but the JSONL does not contain the preceding base-episode actions as a fallback if a checkpoint is lost. Detector behavior and PPO results depend on the installed Craftax/JAX versions and device.

`viewer.py` opens an interactive, self-contained HTML view of `data/records.jsonl`; edit its `DATA` constant to use another dataset. It replays checkpoints and uses Craftax’s pixel renderer, so Craftax, JAX and Pillow must be installed and `states.npz` must be alongside the records. The initial render can take a while. Each branch is labeled with its final-step reward, and the viewer also shows total reward and average rollout length.

The sample dataset was generated with the sibling `craftax-ReMDM-planner` environment (Craftax 1.6.1). To view it from the repository root, run `(cd rollout-dataset && ../craftax-ReMDM-planner/.venv/bin/python viewer.py)`. Use the environment that generated other datasets; replay hashes are checked.

Retained branches contain only movement or waiting before the final goal action. This excludes preparatory interactions and multi-hit fights, even when they would be needed to reach a goal.
