# Craftax hybrid encoder and DAgger

The student uses a two-layer spatial CNN for the 7×9 map and an MLP for scalar features. Their outputs project to 128 dimensions. Tiny's Transformer-XL and action head are fine-tuned with the encoder using action-distribution KL. The value head stays frozen. No embedding MSE is used.

Eight DAgger rounds each collected six student-controlled episodes, capped at 1,024 steps, with Tiny providing action distributions and maintaining its own recurrent state. Replay accumulates those episodes alongside 10 earlier teacher episodes and 12 earlier student episodes. Each round trained for one pass over replay. Two separate teacher episodes were held out for checkpoint selection. An additional replay-only phase started from the best round and stopped after eight passes without improving held-out KL.

Training took about 189 seconds, plus setup. The eight rounds added 7,470 frames, giving a replay buffer of 28,714 frames. The best checkpoint came from round 6, with held-out KL 1.196. The subsequent replay-only phase did not improve it. The training and refinement scripts impose separate limits of 1,100 and 540 seconds, respectively.

![Training and validation action KL](artifacts/training-curve.png)

## Observation parity

The map is 7×9×21, including one-hot terrain and four mob/arrow occupancy channels. The scalar portion includes all 12 inventory counts and four vitals divided by 10, one-hot facing direction, light level and sleep status. `encode_state` also adds positions and directions for up to three visible arrows. The inventory, vitals, facing, light and sleep values were checked against a real reset state and against the Craftax renderer. The image renderer also includes random lighting noise that is absent from the symbolic state.

## Gameplay benchmark

The best checkpoint was evaluated on the same 12 unseen seeds and 2,048-step cap as the earlier experiments. Earlier adapter results come from their respective benchmark runs, so timings reflect different system conditions.

| Metric | Original adapter | Teacher-forced adapter | Adapter-driven | Game-by-game | Hybrid DAgger | Image Tiny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| End-to-end steps/s | 600.8 | 543.1 | 591.5 | 801.7 | 763.9 | 141.8 |
| Action latency | 0.96 ms | 1.09 ms | 0.96 ms | 0.70 ms | 0.76 ms | 6.34 ms |
| Mean reward | 1.40 | 4.17 | 5.01 | 4.15 | 4.38 | 19.42 |
| Mean achievements | 2.33 | 5.08 | 5.92 | 5.08 | 5.33 | 19.83 |
| Achievement score | 1.64 | 6.57 | 7.46 | 6.51 | 8.64 | 83.41 |
| Mean episode steps | 161 | 208 | 162 | 180 | 172 | 1,484 |
| Episodes surviving to cap | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 7/12 |
| Episodes with a wood pickaxe | 0/12 | 3/12 | 8/12 | 4/12 | 7/12 | 12/12 |

[Checkpoint](artifacts/best.pt) · [DAgger history](artifacts/history.json) · [Replay refinement history](artifacts/refine-history.json) · [Per-seed results](artifacts/benchmark.json)

## Run

This experiment has its own Python 3.12 uv environment. The local environment was populated from the existing CrafterDojo environment. With network access, use `(cd craftervpt-hybrid-dagger && uv sync)` to install the declared dependencies. The run requires Tiny weights and the earlier cached datasets under `../craftervpt-state-adapter/artifacts`.

From the repository root, run `(cd craftervpt-hybrid-dagger && uv run train.py)`, then `(cd craftervpt-hybrid-dagger && uv run refine.py)` and `(cd craftervpt-hybrid-dagger && uv run evaluate.py)`. Settings are hardcoded in the scripts. `train.py` requires a fresh `artifacts` directory to prevent overwriting a previous run.
