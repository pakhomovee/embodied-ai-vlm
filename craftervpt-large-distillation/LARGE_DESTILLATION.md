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

Slurm job 1989151 ran the same training setup on one V100 GPU. It completed in 59 minutes 17 seconds and reached round 152. Its best six-seed gameplay check was round 142, with mean reward 13.30; the final check at round 152 scored 11.17. Neither beat the then-current best checkpoint from round 139 (reward 13.85, held-out KL 0.438). At round 152, held-out KL was 0.378 and embedding MSE was 0.439. The Slurm output is at `/work/ullmann4/embodied-ai-vlm/craftervpt-large-distillation/slurm-1989151.out` on the cluster.

Job 1989151 loss and evaluation curves, plotted from all 81 recorded rounds (72–152):

![Job 1989151 training and validation curves](artifacts/training-curve-hpc-1989151.png)

[Per-round source data](artifacts/history-hpc-1989151.json).

## Three-hour HPC continuation

Slurm job 1989311 continued training for its three-hour GPU allocation. Slurm marked it `TIMEOUT` at 3:00:22; the final checkpoint and history were saved at round 400, with 358.2 minutes cumulative training time. The best six-seed gameplay result was at round 343 (5.13 cumulative hours): mean reward 17.90 and held-out KL 0.280. The last validation at round 400 scored 14.50 with held-out KL 0.248 and embedding MSE 0.403. The round 400 training losses were action KL 0.196 and embedding MSE 0.388. On the standard 12-seed benchmark, the best checkpoint scored mean reward 16.88 and mean achievements 17.75; the final checkpoint scored reward 15.23. See [benchmark-hpc-1989311.json](artifacts/benchmark-hpc-1989311.json) for per-seed results.

![Job 1989311 training and validation curves across all 400 rounds](artifacts/training-curve-hpc-1989311.png)

[Per-round source data](artifacts/history-hpc-1989311.json) · [Final round 400 checkpoint](artifacts/last-hpc-1989311.pt) · [Best round 343 checkpoint](artifacts/best-hpc-1989311.pt)


<!-- ![Action KL and held-out gameplay reward by round](artifacts/training-curve.png) -->

From-scratch HPC training curve (job 1989129):

<!-- ![HPC from-scratch training curve](artifacts/training-curve-hpc-1989129.png) -->

## Gameplay benchmark

The best checkpoint was evaluated on the same 12 unseen seeds and 2,048-step cap as the earlier experiments. Earlier adapter results come from their respective benchmark runs, so timings reflect different system conditions. The Image Tiny reward and achievement numbers match the earlier run exactly, which confirms the same benchmark. Its timings in this run were slower (111.0 steps/s), so compare timings only loosely.

| Metric | Original adapter | Teacher-forced adapter | Adapter-driven | Game-by-game | Hybrid DAgger | Large hybrid (3h) | Large hybrid (5.1h) | Image Tiny |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| End-to-end steps/s | 600.8 | 543.1 | 591.5 | 801.7 | 763.9 | 463.0 | 302.7 | 141.8 |
| Action latency | 0.96 ms | 1.09 ms | 0.96 ms | 0.70 ms | 0.76 ms | 1.37 ms | 2.40 ms | 6.34 ms |
| Mean reward | 1.40 | 4.17 | 5.01 | 4.15 | 4.38 | 12.44 | 16.88 | 19.42 |
| Mean achievements | 2.33 | 5.08 | 5.92 | 5.08 | 5.33 | 13.42 | 17.75 | 19.83 |
| Achievement score | 1.64 | 6.57 | 7.46 | 6.51 | 8.64 | 35.69 | 61.51 | 83.41 |
| Mean episode steps | 161 | 208 | 162 | 180 | 172 | 436 | 789 | 1,484 |
| Episodes surviving to cap | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 | 1/12 | 7/12 |
| Episodes with a wood pickaxe | 0/12 | 3/12 | 8/12 | 4/12 | 7/12 | 10/12 | 12/12 | 12/12 |
| Parameters (whole policy) | 872,165 | 872,165 | 872,165 | 872,165 | 726,277 | 1,696,741 | 1,696,741 | 3,232,165 |

The 5.1-hour checkpoint improves mean reward from 12.44 to 16.88 over the original large hybrid checkpoint, and all 12 episodes crafted a wood pickaxe. It collected diamond on 1/12 seeds and crafted an iron pickaxe on 7/12; it remains below the image Tiny teacher's mean reward of 19.42. Speed and latency for the new column were measured on the HPC CPU run and should be compared only loosely with the other systems.

[Checkpoint](artifacts/best-hpc-1989311.pt) · [Training history](artifacts/history-hpc-1989311.json) · [Per-seed results](artifacts/benchmark-hpc-1989311.json)

## Run

This experiment has its own Python 3.12 uv environment. With network access, use `uv sync` to install the declared dependencies. The run requires Tiny weights and the cached datasets under `../craftervpt-state-adapter/artifacts`.

Run `uv run train.py`, then `uv run evaluate.py`. Settings are hardcoded in the scripts. `train.py` defaults to a cumulative 180-minute budget and resumes from `artifacts/last.pt`; `DISTILL_TIME_LIMIT` can set another cumulative budget. The HPC continuation used a 360-minute total budget and a three-hour Slurm allocation. It ran with the project's `.venv` (`.venv/bin/python train.py`), because `uv run` could not resolve the CUDA torch pin on macOS.
