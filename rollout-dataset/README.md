# Craftax-Classic branching rollouts

Uses the pretrained PPO-RNN checkpoint in the sibling `craftax-ReMDM-planner` experiment for base episodes and stochastic, action-biased branches. Each retained state has at least two different first-event goals. Configure rollout lengths, checkpoint and balancing in `Config` in `generate.py`.

```sh
uv sync
uv run python generate.py --seed 0 --num_base_episodes 10 --out data/
uv run python debug.py
uv run pytest
```

Output: `records.jsonl` contains observations before each action plus the final observation; `states.npz` contains the full state pytree leaves indexed by state ID; `stats.json` contains configuration and counts. Restore with `restore_state` using a reset state as the tree template and replay with `rng_info.step_keys`. The parent is null because base episodes continue from their own trajectory, not a retained branch.

Assumes Craftax 1.5 Classic's `EnvState` and the sibling repository/checkpoint. Stationary event detection from two snapshots has inherent ambiguities: maxed food/drink can hide consumption, mob despawns and simultaneous transitions can obscure kills, and plant growth or other map changes can imitate placement. Simultaneous goal events are discarded. The feasibility test is a nearby heuristic, not a path planner. PPO is not goal-conditioned and rare goals may have few or no examples. No training is performed here.
