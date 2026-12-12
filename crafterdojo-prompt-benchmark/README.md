# CrafterSteve-1 collection prompts

Compare four fixed collection prompts with the same policy's unconditional branch in the upstream Craftax-Classic pixel environment. Each seed runs all five conditions with matched environment and action-sampling seeds. The baseline uses a zero goal embedding, as upstream classifier-free guidance does for its unconditional branch.

Record the first achievement step for wood, sapling, stone, and coal in every rollout. Stop when all four are achieved, the environment ends, or the rollout reaches 200 steps. Blank completion cells indicate tasks that were still incomplete at the end. Means use only episodes that reached the target. Paired differences use seeds where both conditions reached the target, with negative values indicating a faster prompted run.

From the repository root, run with the existing [CrafterDojo setup](../crafterdojo/INSTALLATION.md).

```bash
(cd crafterdojo-prompt-benchmark && ../crafterdojo/upstream/.venv/bin/python benchmark.py --output rerun.csv)
```

## Results

300 rollouts across 60 matched seeds. Steps to first pickup are mean ± sample standard deviation among successful episodes. Success means reaching that row's target by step 200.

| Target | Matching prompt steps | Successes | No-prompt steps | Successes |
|---|---:|---:|---:|---:|
| Wood | 8.3 ± 7.7 | 60/60 | 7.9 ± 7.3 | 60/60 |
| Sapling | 10.6 ± 9.2 | 60/60 | 14.3 ± 22.3 | 47/60 |
| Stone | 51.0 ± 23.6 | 59/60 | 41.0 ± 21.1 | 60/60 |
| Coal | 114.8 ± 49.8 | 37/60 | 89.8 ± 42.9 | 52/60 |

[Per-rollout first completion steps](rollouts.csv) · [Per-task comparison](rollouts_summary.csv)

## Pre-equipped Dojo comparison

Each task used 20 matched world and action-sampling seeds per condition. Mining started with a wood pickaxe and used a 40-step evaluation window. Crafting started with three wood and used the built-in 10-step limit. The alternate prompt was the matching prompt for the other task in the same pair. Each cell shows successes and mean ± sample standard deviation of steps among successes.

| Dojo task | Step limit | Matching prompt | Alternate prompt | No prompt |
|---|---:|---:|---:|---:|
| `harvest_stone_with_pickaxe` | 40 | 20/20 · 10.0 ± 5.3 | 19/20 · 10.6 ± 6.8 | 19/20 · 9.9 ± 5.2 |
| `harvest_coal_with_pickaxe` | 40 | 6/20 · 23.8 ± 14.2 | 6/20 · 23.2 ± 12.5 | 3/20 · 14.0 ± 4.6 |
| `harvest_wood_pickaxe_with_wood` | 10 | 19/20 · 5.3 ± 2.2 | 14/20 · 6.2 ± 1.3 | 18/20 · 6.7 ± 1.6 |
| `harvest_wood_sword_with_wood` | 10 | 19/20 · 5.1 ± 1.7 | 11/20 · 6.5 ± 1.9 | 17/20 · 6.6 ± 2.1 |

The matching prompts improved crafting relative to the alternate prompts. Stone collection was nearly universal, and coal had the same success count under both mining prompts. Mining still required finding the resource.

[Dojo rollouts](dojo_rollouts.csv)

```bash
(cd crafterdojo-prompt-benchmark && ../crafterdojo/upstream/.venv/bin/python dojo_comparison.py --output dojo_rerun.csv)
```

### Coal with a pickaxe on 100 matched seeds

The first 20 seeds were retained and 80 were added per condition. Every rollout began with a wood pickaxe and had up to 40 steps to collect coal.

| Prompt | Successes | Steps among successes |
|---|---:|---:|
| Collect coal | 34/100 | 20.0 ± 10.6 |
| Collect stone | 33/100 | 20.7 ± 10.1 |
| No prompt | 34/100 | 19.3 ± 11.2 |

Compared with no prompt, the coal prompt succeeded on nine seeds the baseline missed, and the baseline succeeded on nine seeds the coal prompt missed.

[All 300 coal rollouts](dojo_coal_100_rollouts.csv)

```bash
(cd crafterdojo-prompt-benchmark && ../crafterdojo/upstream/.venv/bin/python dojo_comparison.py --task harvest_coal_with_pickaxe --stop-seed 100 --output dojo_coal_rerun.csv)
```
