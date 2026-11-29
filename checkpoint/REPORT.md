# Initial CPU checkpoint · development maps

The subsequent CPU and T4 experiments are recorded in the [continued checkpoint](CONTINUATION.md). GPU accounting below is historical to this CPU-only run.

## Native crafting

Each cell counts distinct maps out of the same 20. All policies act in closed loop. On A, both table placement and wood-tool completion are reported. The three intermediate columns on B distinguish finding resources from finishing the longer recipe.

| Policy | A wood | A table | A tool | B wood | B table | B wood tool | B stone | B stone tool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scripted teacher | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| CNN | 20 | 15 | 15 | 20 | 14 | 14 | 5 | 0 |
| CNN + GRU | 17 | 4 | 4 | 17 | 5 | 5 | 1 | 0 |
| CNN + teacher-only fine-tune | 20 | 15 | 15 | 20 | 15 | 15 | 9 | 2 |
| CNN + recovery fine-tune | 20 | 18 | 18 | 20 | 18 | 16 | 0 | 0 |
| Expert + correct subgoal | 20 | 14 | 14 | 20 | 12 | 12 | 7 | 1 |
| Same expert + timed recipe | 20 | 14 | 14 | 20 | 14 | 14 | 5 | 0 |
| A-trained CPU PPO (B transfer) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The feed-forward CNN reached a table and crafted the tool on 15 wooden-task maps. The GRU learned the wooden craft label on all 40 held-out teacher decisions at that stage, yet reached a table on only four wooden-task maps in live play. At these training budgets, adding memory did not improve navigation.

Training used 200 ordinary-start maps per native task, with 200/200 teacher completions on each. The teacher generated 2,321 A decisions and 5,282 B decisions. Four train shards hold 7,603 transitions in 5,120,266 bytes. The single generator peaked at 636 MiB RSS and recorded 50.3 GiB free. The dev shard holds 719 decisions including C. The teacher’s longest dev demonstrations took 15 actions for A and 34 for B. We set policy limits to 32 and 72. Final-test maps were reserved.

The training labels included 400 placements, 400 wooden crafts and 200 stone crafts. Overfitting 64 examples reached 62/64 after 180 updates and 64/64 after resuming to 360 updates. Reload reproduced the CNN, GRU and expert predictions exactly on the first 64 decisions. The wood-then-water teacher regression was repeated on seeds 1000–1019 and completed 20/20. The historical linear player scored 1/20. [Regression](metrics/wood-water-regression.json) · [Pilot measurements](../results.md)

## Correct subgoals and the paired scene

The oracle supplied the current teacher stage every fourth action. The same expert with a fixed timed recipe received the same input format on the same turns. Correct subgoals alone produced 14/20 wooden and 1/20 stone tools. The recipe produced 14/20 and 0/20. One stone completion is too little evidence to assign the main limitation to planning. The frozen visual-language comparison is pending.

Task C supplied three visible wood on each paired reset. On seed 3000 exactly 31 native RGB pixels changed, all in the HUD (x=35–40, y=49–54). Across 20 pairs the teacher selected gather on every ordinary start and place on every supplied start. The recipe selected gather on both versions. [Paired screenshots](metrics/paired-reset.png)

| Paired C only | Wooden tools / 20 |
|---|---:|
| Teacher | 20 |
| CNN | 19 |
| CNN + GRU | 18 |
| CNN + teacher-only fine-tune | 19 |
| CNN + recovery fine-tune | 19 |
| Expert + correct subgoal | 20 |
| Same expert + timed recipe | 19 |

## First errors and corrective experiment

On ordinary teacher states the CNN matched 561/676 actions (83.0%). Agreement on the learner’s own states was 49.4% on A and 20.9% on B. A different move can still lead to success, so disagreement alone does not establish a failure. All five wooden-task failures collected wood and never placed a table. The following traces locate the diversion and the behavior that persisted. [Replay contact sheet](metrics/cnn-failures.png) · [Per-turn actions and oracle labels](metrics/cnn-ordinary.json)

| Seed | First diversion and consequence |
|---:|---|
| 3000 | Turn 8 moved DOWN instead of LEFT while still gathering. Turns 9–32 attempted wooden crafting with no table. |
| 3003 | Turn 3 moved LEFT away from the teacher’s route to the next tree. From turn 10 it repeated DO for 23 turns. |
| 3009 | Turn 3 continued RIGHT after the first tree. From turn 6 it attempted the wooden craft 27 times. |
| 3012 | Turn 7 continued UP after two wood. It alternated extended runs of premature crafting and DO. |
| 3017 | Turn 7 continued UP instead of turning LEFT to gather. It repeated UP through the limit. |

Starting from the same CNN, we sampled eight frames per task and seed on 64 training maps. The recovery arm followed the learner and obtained privileged teacher labels. The control followed the teacher. Both received 1,024 examples, four epochs and 64 additional Adam updates. Recovery improved A to 18/20 from the control’s 15/20, but reached stone on 0/20 B maps versus 9/20 for the control. The control crafted two stone tools. This tradeoff argues against replacing the baseline with recovery-only fine-tuning.

## Held-out actions and training budgets

Cross-entropy and stage accuracies below are evaluated on ordinary teacher trajectories (676 decisions). For the expert these offline scores use periodic oracle labels in both rows. The online recipe comparison above uses its actual timed recipe.

| Policy | CE | Gather | Place | Wood craft | Mine | Return | Stone craft |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 0.470 | 373/428 | 35/42 | 39/40 | 64/94 | 39/52 | 11/20 |
| CNN + GRU | 0.762 | 260/428 | 42/42 | 40/40 | 72/94 | 43/52 | 18/20 |
| CNN + teacher-only fine-tune | 0.528 | 361/428 | 41/42 | 40/40 | 60/94 | 36/52 | 14/20 |
| CNN + recovery fine-tune | 0.923 | 325/428 | 42/42 | 34/40 | 33/94 | 30/52 | 0/20 |
| Expert + correct subgoal | 0.481 | 378/428 | 31/42 | 40/40 | 64/94 | 44/52 | 9/20 |
| Same expert + timed recipe | 0.481 | 378/428 | 31/42 | 40/40 | 64/94 | 44/52 | 9/20 |

| CPU fit | Epochs | Updates in fit | Wall seconds |
|---|---:|---:|---:|
| CNN | 6 | 714 | 212.6 |
| CNN + GRU | 6 | 444 | 581.1 |
| CNN + teacher-only fine-tune | 4 | 64 | 34.5 |
| CNN + recovery fine-tune | 4 | 64 | 34.4 |
| Expert + correct subgoal | 6 | 714 | 281.9 |

## PPO, scheduling and compute

Task A PPO trained online on 2,304 transitions with the sparse native-achievement objective. It earned 0 wooden pickaxes in 72 completed training episodes. Its saved runner resumed with optimizer, batched game states and random key. The first CPU smoke compiled in 29.7 s, warmed in 7.2 s, and timed 256 transitions at 30.2 transitions/s (peak RSS 1135 MiB). Concurrent CPU jobs and a single-core affinity on the resumed run make these unsuitable for choosing a GPU batch size. [PPO training curve](metrics/ppo-curve.svg) · [Block timings](metrics/ppo-cpu.jsonl)

The T4 smoke, 4/8/16 throughput comparison, frozen SmolVLM perception test, completed-instruction comparison and partial-plan scheduling traces await the host runtime. A CPU wiring test exercised both schedules from identical pixels, with the trained CNN driving four real actions in each trace. It used deterministic token fixtures and a zero projection. Model-generated partial-plan behavior and inference overlap remain unmeasured. [Fixture event log](metrics/cpu-wiring.json)

Neither provider API key was exposed, so there were zero paid calls and no latency measurement. T4 use **0 GPU-hours**. RTX 5090 use **0 GPU-hours**.

[Task definitions, visible inputs and action map](PROTOCOL.md) · [CPU and Colab commands](RUN.md) · [Training manifest](metrics/train.json) · [Development manifest](metrics/dev.json)
