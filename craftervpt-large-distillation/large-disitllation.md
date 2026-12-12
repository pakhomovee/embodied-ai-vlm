# Larger hybrid policy

This experiment trains a larger spatial and scalar encoder together with Tiny's Transformer-XL and action head, using teacher action distributions and replay from teacher and student rollouts. The first run stopped at its 2.5-hour limit after 153 rounds. A 30-minute continuation then ran rounds 154–179 with the changes below.

The spatial encoder is a three-layer CNN with 64 channels and 3×3 kernels over the 7×9×21 map, followed by a 256-unit projection. The scalar features go through a two-layer MLP with 128 units. Both outputs feed a two-layer head that projects to 128 dimensions for Tiny's Transformer-XL and action head. Training minimizes a per-frame loss: action-distribution KL against Tiny plus an embedding MSE between the encoder's 128-d output and Tiny's 128-d `img_process` features, both from the cached replay. The encoder learns at 1e-4. The rest of the policy (everything outside `img_process`, including the Transformer-XL core) and the action head started at 1e-5 in the first run and were raised to 1e-4 for the continuation. AdamW uses weight decay 1e-4.

Frames are weighted 4× when they are late-game, meaning the inventory holds a diamond, an iron pickaxe, or an iron sword. The weights are normalized by their sum, so the loss scale stays comparable. Late-game frames are about 90% of teacher replay frames and 13% of student replay frames, so this mainly up-weights student data. The 4× weight, the 1e-4 core rate, and the embedding weight of 1.0 are untuned choices.

The resume logic also changed. The first version added the wall-clock time since `last.pt` was written to the elapsed time. That gap is hours long when the run is restarted later, so it could end a resumed run almost immediately. The resume now uses only the saved elapsed time. The limit is 180 training minutes, and the resumed optimizer re-applies the learning rates above.

Each round collected two teacher-controlled and six student-controlled episodes of up to 2,048 steps, with Tiny providing action distributions. Replay accumulates these alongside cached seed datasets from the state-adapter experiment. Each round then trains one pass over 12 sampled teacher and 12 sampled student replay episodes. About every five minutes of training time, the run measures teacher-forced KL on four held-out teacher seeds and plays six held-out gameplay seeds. The checkpoint with the best mean gameplay reward is saved as `best.pt`, with KL as the tie-breaker.

The best checkpoint came from round 139, with held-out gameplay reward 13.85 and held-out KL 0.438. Later gameplay checks did not beat it; the last one, at round 151, scored 11.38.

## HPC from-scratch run

Slurm job 1989129 trained from a randomly initialized student in a fresh run directory. It completed 71 rounds in about 50 minutes before its one-hour Slurm allocation ended. Its best held-out gameplay validation was at round 50: mean reward 8.83 across six seeds, with held-out action KL 0.573. At round 65, reward was 7.50 and KL was 0.507. The training curve is available at [training-curve-hpc-1989129.png](artifacts/training-curve-hpc-1989129.png). The checkpoint was not evaluated in the full 12-seed benchmark, so it is not included in the gameplay comparison below.

The 30-minute continuation did not beat that checkpoint, so `best.pt` is unchanged. Its gameplay checks scored 8.72 (round 156), 6.25 (161), 8.07 (166), 7.78 (171), and 11.20 (176). Those are on 6 seeds, so the differences are noisy. Their average is lower than the first run's rounds 111–151, which averaged about 11.9. Teacher-forced KL on held-out seeds was 0.48–0.66 against 0.44–0.49 earlier. Held-out embedding MSE fell from 3.56 at round 156 to 1.12 at round 176. Training embedding MSE ended at 1.09 in round 179, down from 3.6 in round 154. `last.pt` is round 179 and is the continuation's endpoint.

![Action KL and held-out gameplay reward by round](artifacts/training-curve.png)

From-scratch HPC training curve (job 1989129):

![HPC from-scratch training curve](artifacts/training-curve-hpc-1989129.png)

## Gameplay benchmark

The best checkpoint was evaluated on the same 12 unseen seeds and 2,048-step cap as the earlier experiments. Earlier adapter results come from their respective benchmark runs, so timings reflect different system conditions. The Image Tiny reward and achievement numbers match the earlier run exactly, which confirms the same benchmark. Its timings in this run were slower (111.0 steps/s), so compare timings only loosely.

| Metric | Original adapter | Teacher-forced adapter | Adapter-driven | Game-by-game | Hybrid DAgger | Large hybrid | Image Tiny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| End-to-end steps/s | 600.8 | 543.1 | 591.5 | 801.7 | 763.9 | 463.0 | 141.8 |
| Action latency | 0.96 ms | 1.09 ms | 0.96 ms | 0.70 ms | 0.76 ms | 1.37 ms | 6.34 ms |
| Mean reward | 1.40 | 4.17 | 5.01 | 4.15 | 4.38 | 12.44 | 19.42 |
| Mean achievements | 2.33 | 5.08 | 5.92 | 5.08 | 5.33 | 13.42 | 19.83 |
| Achievement score | 1.64 | 6.57 | 7.46 | 6.51 | 8.64 | 35.69 | 83.41 |
| Mean episode steps | 161 | 208 | 162 | 180 | 172 | 436 | 1,484 |
| Episodes surviving to cap | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 7/12 |
| Episodes with a wood pickaxe | 0/12 | 3/12 | 8/12 | 4/12 | 7/12 | 10/12 | 12/12 |
| Parameters (whole policy) | 872,165 | 872,165 | 872,165 | 872,165 | 726,277 | 1,696,741 | 3,232,165 |

The large student nearly triples the Hybrid DAgger student's mean reward, but it remains well below the image Tiny teacher. It never collected diamond, rarely reached iron tools (1/12 iron swords, 0/12 iron pickaxes), and never ate a plant. None of its episodes reached the step cap.

[Checkpoint](artifacts/best.pt) · [Training history](artifacts/history.json) · [Per-seed results](artifacts/benchmark.json)

## Run

This experiment has its own Python 3.12 uv environment. With network access, use `uv sync` to install the declared dependencies. The run requires Tiny weights and the cached datasets under `../craftervpt-state-adapter/artifacts`.

Run `uv run train.py`, then `uv run evaluate.py`. Settings are hardcoded in the scripts. `train.py` stops at a 180-minute training-time limit. It resumes from `artifacts/last.pt` if that file exists, so rerunning continues the previous run. The continuation ran with the project's `.venv` (`.venv/bin/python train.py`), because `uv run` could not resolve the CUDA torch pin on macOS.
