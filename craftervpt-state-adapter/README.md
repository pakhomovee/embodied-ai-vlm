# CrafterVPT-tiny state adapter

crafterVPT-tiny rolls out Craftax-Classic and provides a 128-dimensional target from its image projection, just before recurrence. Each saved pair contains a 1,357-dimensional state vector and the embedding from the same timestep. The state vector uses Craftax's symbolic observation plus visible arrow positions and directions. Frame rendering uses the game's random key for lighting noise, so some visual variation is absent from the state vector.

A small MLP fits the embedding with MSE and selects its checkpoint on held-out episodes. In deployment the MLP replaces Tiny's image preprocessing and CNN projection. Tiny's Transformer-XL, action head and value head use their pretrained weights.

## Run

From the repository root, set up the existing [CrafterDojo checkout and Tiny weights](../crafterdojo/INSTALLATION.md), then run:

```sh
(cd craftervpt-state-adapter && uv sync)
(cd craftervpt-state-adapter && uv run pipeline.py check)
```

Later, to collect the pilot and train the adapter:

```sh
(cd craftervpt-state-adapter && uv run pipeline.py collect artifacts/pilot)
(cd craftervpt-state-adapter && uv run pipeline.py train artifacts/pilot artifacts/adapter.pt --epochs 200 --patience 12)
```

Training stops after 12 epochs without a validation MSE improvement of at least 0.00001, with a cap of 200 epochs. The pilot uses 12 seeded episodes capped at 2,048 steps and saves every fourth state. It stores at most 6,144 float16 pairs (17.4 MiB), with frames discarded immediately. Training memory-maps the pairs and shuffles minibatches. To use a trained checkpoint, call `load_state_policy` and pass the result of `encode_state(symbolic, state)` as a batch of float32 features under the policy's existing `img` key. Initialize the recurrent memory at each episode reset.

## Local setup

PyPI DNS was unavailable during verification. This fallback populated the experiment's own Python 3.12 uv environment from the already working CrafterDojo installation on the same machine:

```sh
(cd craftervpt-state-adapter && uv venv --python 3.12)
(cd craftervpt-state-adapter && cp -cR ../crafterdojo/upstream/.venv/lib/python3.12/site-packages/. .venv/lib/python3.12/site-packages/)
(cd craftervpt-state-adapter && uv run --no-sync --no-cache pipeline.py check)
```

## Results

The CPU smoke test collected eight real pairs across two Tiny episodes and verified that the state-only policy produces an action and a finite value. The rollout ran at about 98 frames/s after a five-second JAX warm-up, with 787 MiB peak process memory during the check. Budget about 4–5 minutes for the maximum-length pilot. The MLP forward and gradient computation took about 1 ms per batch of 256. Budget under a minute for 20 pilot epochs on CPU, including loading and checkpointing. This estimate uses synthetic gradients without parameter updates.

The pilot produced 3,356 pairs in 144 seconds, with 2,648 training pairs and 708 validation pairs from two held-out episodes. Training stopped at epoch 50. The best checkpoint was epoch 38 with a validation MSE of 1.045063, down from 2.129657 at epoch 1. The constant mean embedding baseline scored 1.413142 on the same validation episodes. The reloaded adapter completed a 64-step state-only gameplay smoke test. Gameplay performance has yet to be benchmarked.

![Adapter training validation loss](artifacts/adapter-training-loss.png)

## Gameplay benchmark

```sh
(cd craftervpt-state-adapter && uv run benchmark.py artifacts/adapter.pt artifacts/gameplay-benchmark.json)
```

Both policies sample actions on the same 12 unseen map seeds (10000–10011), with one episode per seed and a 2,048-step cap. The benchmark uses one environment and two PyTorch CPU threads. End-to-end throughput includes observation preprocessing, inference and simulation. Action latency includes preprocessing and inference. Timings exclude warm-up and environment reset.

| Metric | Tiny with images | Tiny with state adapter |
| --- | ---: | ---: |
| End-to-end steps/s | 101.2 | 600.8 |
| Action latency | 8.89 ms | 0.96 ms |
| Mean episode reward | 19.42 | 1.40 |
| Mean achievements unlocked | 19.83 | 2.33 |
| Craftax achievement score | 83.41 | 1.64 |
| Mean episode steps | 1,484 | 161 |
| Episodes surviving to the cap | 7/12 | 0/12 |

The adapter placed a crafting table once and crafted no wood pickaxes. Image-based Tiny placed a table and crafted a wood pickaxe on every seed. Per-seed results and achievement rates are in `artifacts/gameplay-benchmark.json`.

## Teacher-forced fine-tuning

Collect fresh, contiguous Tiny episodes and fine-tune the existing adapter:

```sh
(cd craftervpt-state-adapter && uv run pipeline.py collect artifacts/teacher-forced --episodes 12 --seed 100 --stride 1 --policy-targets)
(cd craftervpt-state-adapter && uv run distill_policy.py artifacts/teacher-forced artifacts/adapter.pt artifacts/adapter-distilled.pt)
(cd craftervpt-state-adapter && uv run benchmark.py artifacts/adapter-distilled.pt artifacts/distilled-gameplay-benchmark.json)
```

Tiny produces the actions that drive the environment and supplies a soft target over all 17 actions at each step. The cache stores state features, the teacher embedding, and teacher log probabilities in float16 (at most 70.4 MiB for this run). Fine-tuning uses `KL(teacher || student) + 0.1 × embedding MSE`. Only the MLP is optimized. The student carries its own recurrent context across 64-step chunks and detaches it at chunk boundaries to bound gradient memory.

Validation holds out whole episodes and reports action KL, top-1 action agreement, and embedding MSE. The best validation KL selects the checkpoint, including the starting adapter if fine-tuning never improves it. The gameplay benchmark still tests the policy on its own actions.

The full run collected 22,734 contiguous steps from 12 episodes in 260 seconds. Fine-tuning stopped after 11 epochs (24 seconds), with the best validation KL at epoch 6. Held-out KL improved from 1.64139 to 0.97665, and top-1 agreement improved from 46.2% to 53.4%.

![Teacher-forced fine-tuning loss](artifacts/finetuning-loss.png)

### Gameplay after fine-tuning

All policies used the same 12 unseen seeds (10000–10011) and a 2,048-step cap. The original adapter timings are from the earlier benchmark on the same Mac.

| Metric | Original adapter | Fine-tuned adapter | Image Tiny |
| --- | ---: | ---: | ---: |
| End-to-end steps/s | 600.8 | 543.1 | 99.5 |
| Action latency | 0.96 ms | 1.09 ms | 9.04 ms |
| Mean episode reward | 1.40 | 4.17 | 19.42 |
| Mean achievements unlocked | 2.33 | 5.08 | 19.83 |
| Craftax achievement score | 1.64 | 6.57 | 83.41 |
| Mean episode steps | 161 | 208 | 1,484 |
| Episodes surviving to the cap | 0/12 | 0/12 | 7/12 |
| Episodes with a wood pickaxe crafted | 0/12 | 3/12 | 12/12 |

The fine-tuned adapter nearly tripled mean reward over the original adapter and ran 5.5× faster than Image Tiny. [Fine-tuned checkpoint](artifacts/adapter-distilled.pt) · [Per-seed results](artifacts/distilled-gameplay-benchmark.json)

## Adapter-driven distillation

Collect trajectories using the fine-tuned adapter's actions. Tiny observes the same frames with its own recurrent memory and supplies action distributions. Train only the adapter using action KL, with the Transformer and action head frozen.

```sh
(cd craftervpt-state-adapter && uv run pipeline.py collect artifacts/student-rollouts --episodes 12 --seed 200 --stride 1 --policy-targets --student artifacts/adapter-distilled.pt)
(cd craftervpt-state-adapter && uv run distill_policy.py artifacts/student-rollouts artifacts/adapter-distilled.pt artifacts/adapter-student-rollouts.pt --embedding-weight 0)
(cd craftervpt-state-adapter && uv run benchmark.py artifacts/adapter-student-rollouts.pt artifacts/student-rollouts-benchmark.json)
```

The 12 trajectories contained 2,606 steps. Held-out action KL decreased from 1.127 to 0.712 at the selected epoch 12. This is one collection and training round, starting from the teacher-forced checkpoint.

![Adapter-driven distillation action KL](artifacts/student-rollouts-training-loss.png)

The evaluation uses the same 12 unseen seeds and 2,048-step cap as the earlier benchmarks. The teacher-forced adapter results are from the earlier run.

| Metric | Teacher-forced adapter | Adapter-driven distillation | Image Tiny |
| --- | ---: | ---: | ---: |
| End-to-end steps/s | 543.1 | 591.5 | 104.9 |
| Action latency | 1.09 ms | 0.96 ms | 8.59 ms |
| Mean episode reward | 4.17 | 5.01 | 19.42 |
| Mean achievements unlocked | 5.08 | 5.92 | 19.83 |
| Craftax achievement score | 6.57 | 7.46 | 83.41 |
| Mean episode steps | 208 | 162 | 1,484 |
| Episodes surviving to the cap | 0/12 | 0/12 | 7/12 |
| Episodes with a wood pickaxe crafted | 3/12 | 8/12 | 12/12 |

[Checkpoint](artifacts/adapter-student-rollouts.pt) · [Per-seed results](artifacts/student-rollouts-benchmark.json)

## Game-by-game training

Tiny plays complete games and the adapter trains on every frame using action KL. The Transformer and action head stay frozen. Training used five epochs per game initially, followed by two. Two separately collected teacher games provide validation. The trainer saves the best adapter and the latest adapter with optimizer state after each game. Run `(cd craftervpt-state-adapter && uv run train_game_by_game.py)` to resume from the latest saved game.

Training stopped during a game after 40 completed games and 194,494 frames. The partial game was discarded. Validation KL decreased from 0.912 to its best value of 0.530 after game 38. The final benchmark evaluates that checkpoint.

![Game-by-game training action KL](artifacts/game-by-game-final-loss.png)

All policies used the same 12 unseen seeds and a 2,048-step cap. Earlier adapter results come from their respective benchmark runs, so timings reflect different system conditions. The final benchmark ran after training stopped.

![Gameplay benchmark comparison](artifacts/game-by-game-final-comparison.png)

| Metric | Original adapter | Teacher-forced adapter | Adapter-driven distillation | Game-by-game | Image Tiny |
| --- | ---: | ---: | ---: | ---: | ---: |
| End-to-end steps/s | 600.8 | 543.1 | 591.5 | 801.7 | 134.9 |
| Action latency | 0.96 ms | 1.09 ms | 0.96 ms | 0.70 ms | 6.66 ms |
| Mean episode reward | 1.40 | 4.17 | 5.01 | 4.15 | 19.42 |
| Mean achievements unlocked | 2.33 | 5.08 | 5.92 | 5.08 | 19.83 |
| Craftax achievement score | 1.64 | 6.57 | 7.46 | 6.51 | 83.41 |
| Mean episode steps | 161 | 208 | 162 | 180 | 1,484 |
| Episodes surviving to the cap | 0/12 | 0/12 | 0/12 | 0/12 | 7/12 |
| Episodes with a wood pickaxe crafted | 0/12 | 3/12 | 8/12 | 4/12 | 12/12 |

[Evaluated checkpoint](artifacts/adapter-game-by-game-final.pt) · [Training history](artifacts/game-by-game-final-history.json) · [Per-seed results](artifacts/game-by-game-final-benchmark.json) · [Resumable state](artifacts/game-by-game-resume.pt)

## Next experiment

The [hybrid CNN and DAgger experiment](../craftervpt-hybrid-dagger/README.md) fine-tunes the Transformer and action head, uses pooled replay across eight student-driven rounds, and evaluates the observation encoding. Its best checkpoint averaged 4.38 reward and crafted a wood pickaxe on 7/12 benchmark seeds.
