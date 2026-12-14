# Lift DAgger overnight study · 14 December 2026

**Keep the starting behavior cloning (BC) policy as the reference.** Adding successful expert recoveries looked promising on the first 100 simulation resets. That advantage disappeared on 300 fresh resets. Two independent retrainings of the same recipe also finished below BC. An expert warm-up helped the arm pick up the cube more often. Most of those additional pickups still ended before the required hold.

[How the trainer works](dagger.md) · [Expert controller](../simulation/tasks/lift.md) · [Training settings and counts](dagger-overnight/training.csv) · [Validation by round](dagger-overnight/validation.csv) · [Evaluation results and successful seeds](dagger-overnight/scores.csv)

## Did the first gain replicate?

In the autonomous comparisons each actor controlled the arm from reset without assistance. Success required opposing jaw contact, 5 cm underside clearance and a continuous three-second [stable hold](README.md#2-define-lift-success-as-a-three-second-hold) by action 390. Grasp means opposing contact at any point. By action 300, [pickup](../../src/so101/simulator/pickup.py) requires 0.5 seconds of grasp at 2 cm or higher. Height records a grasped crossing of 5 cm by the same deadline. A brief crossing can miss the pickup dwell.

We chose run A for confirmation after it scored 9 holds against BC's 2 on the first 100 development seeds. The comparison below uses seeds 971000–971299, reserved before scoring A on them. K and L changed both the training RNG seed and the training resets. All actors saw the same evaluation seeds.

| Actor | Grasp | Pickup | Height | Holds / 300 | Hold rate (95% Wilson interval) | Wins / losses versus BC |
|---|---:|---:|---:|---:|---:|---:|
| Starting BC | 97 | 36 | 30 | 11 | 3.7% (2.1–6.4%) | — |
| A · seed 42 | 75 | 27 | 22 | 8 | 2.7% (1.4–5.2%) | 7 / 10 |
| K · seed 43 | 72 | 22 | 21 | 3 | 1.0% (0.3–2.9%) | 3 / 11 |
| L · seed 44 | 93 | 31 | 25 | 6 | 2.0% (0.9–4.3%) | 6 / 11 |

A and BC both succeeded on just one reset. Of the 17 discordant pairs, seven favored A and ten favored BC. The difference was **−1.0 percentage point** (two-sided exact McNemar p = 0.63). The intervals describe individual actor rates. The evidence leaves room for small gains or losses. The three runs share evaluation seeds, so their counts should stay separate.

## What changed during training?

The [small pilot](dagger.md#pilot-results) reached 4/50 holds on its final update and 0/50 on the checkpoint chosen by validation. We increased collection from 16 student rollouts to 200 or 500 per run across 18 training runs. The students generated 4,800 trajectories and supplied 57,600 query states. The teacher completed 4,412 of 4,600 attempted recoveries (95.9%), yielding 75,147 additional windows. B skipped recovery attempts. The three warm-up runs contributed another 10,440 windows. These are counts across runs, with repeated seeds and some identical examples.

Every run began from the same v2 RGB and joint policy. It uses 192 × 144 front and wrist images and measured joints from two decisions five actions apart. It predicts 30 absolute commands, executes five at 30 Hz and replans. The student drove its own trajectory. The teacher used simulator state in separate branches to label 12 sampled decisions per rollout. A successful takeover after the last query contributed up to three additional windows per phase by default. Labels from earlier queries survived failed takeovers. No privileged state entered the student.

**Run A** used four rounds of 50 episodes starting at seed 941000, queries through action 180, a frozen ResNet-18 encoder, batch size 16 and two epochs per round. AdamW used a learning rate of 1e-5, weight decay of 1e-4 and gradient norm clipping at 1. Each epoch mixed every accumulated example with an equal number of BC training windows sampled with replacement. The objective was masked L1 on normalized targets.

| Round of A | Aggregate windows | Last epoch L1 | Validation grasps / 24 | Validation holds / 24 |
|---:|---:|---:|---:|---:|
| 0 | 0 | — | 9 | 0 |
| 1 | 1,246 | 0.0547 | 9 | 1 |
| **2** | **2,577** | **0.0507** | **6** | **3** |
| 3 | 3,853 | 0.0476 | 4 | 0 |
| 4 | 5,173 | 0.0443 | 0 | 0 |

Training loss kept falling as the student lost the ability to grasp. The training mixture also changed each round, so the losses are only a diagnostic. On the 100 development resets, A's **final** checkpoint made 2 grasps and 0 holds. Without recovery windows, B's final checkpoint made 5 grasps and 0 holds. B selected the initial actor, so its two holds in the next table belong to BC.

## Development screen

All rows used seeds 961000–961099. Validation on seeds 951000–951023 ranked checkpoints by holds, then height, pickup and grasp, keeping the earlier checkpoint on exact ties. Round 0 is BC. Warm-up runs count the initial teacher update as round 1. This screen informed follow-up choices, so use it for diagnosis.

| Run | Training change | Selected round | Grasp | Pickup | Height | Holds / 100 |
|---|---|---:|---:|---:|---:|---:|
| BC | Starting checkpoint | 0 | 27 | 14 | 9 | 2 |
| A | Reference DAgger settings | 2 | 26 | 15 | 13 | 9 |
| B | A without recovery windows | 0 | 27 | 14 | 9 | 2 |
| C | A with learning rate 3e-6 | 4 | 22 | 9 | 10 | 2 |
| D | C with encoder trainable | 1 | 34 | 13 | 9 | 3 |
| E | C with 5 × 100 rollouts, batch 32, seeds from 942000 | 2 | 27 | 12 | 10 | 5 |
| F | E with 8 recovery windows per phase | 2 | 30 | 13 | 12 | 5 |
| G | D with 10 epochs | 4 | 12 | 8 | 9 | 2 |
| H | C with queries through action 90 | 3 | 29 | 14 | 13 | 6 |
| I | A with learning rate 1e-6 | 1 | 33 | 14 | 13 | 7 |
| J | F with queries through action 90 | 1 | 47 | 20 | 17 | 3 |
| K | A with RNG 43 and resets from 943000 | 2 | 29 | 8 | 6 | 2 |
| L | A with RNG 44 and resets from 944000 | 1 | 40 | 15 | 7 | 3 |
| M | A with teacher warm-up | 2 | 51 | 22 | 19 | 4 |
| N | A with one epoch | 3 | 26 | 11 | 8 | 6 |
| O | A with queries through action 90 | 1 | 41 | 18 | 13 | 6 |
| P | E with learning rate 1e-5 | 2 | 23 | 9 | 7 | 2 |
| Q | C with teacher warm-up | 3 | 38 | 24 | 21 | 6 |
| R | N with teacher warm-up | 3 | 42 | 23 | 21 | 4 |

The larger runs (E, F, J, P) changed the batch size and training resets along with the collection size. Warm-up used 200 teacher episodes on seeds 941200–941399 before the four student rounds. It sampled the first chunk and phase windows from those episodes. These runs also increased the number of optimizer steps.

## Follow-up on new resets

The follow-up used seeds 981000–981299 for all eight actors. It compared a smaller learning rate and three pairs of runs with and without expert warm-up. We chose these comparisons after seeing the development screen. The last three columns count episodes that crossed 5 cm by action 300 and maintained a qualifying hold for at least the indicated duration.

| Actor | Grasp | Pickup | Height | 1 second | 2 seconds | 3 seconds / 300 |
|---|---:|---:|---:|---:|---:|---:|
| BC | 105 | 38 | 28 | 19 | 12 | 10 |
| I · learning rate 1e-6 | 98 | 37 | 31 | 12 | 7 | 6 |
| A · reference | 75 | 36 | 33 | 18 | 16 | 8 |
| M · A with warm-up | 142 | 61 | 47 | 21 | 12 | 9 |
| C · learning rate 3e-6 | 69 | 32 | 27 | 18 | 16 | 10 |
| Q · C with warm-up | 109 | 54 | 41 | 18 | 12 | 11 |
| N · one epoch | 80 | 33 | 24 | 12 | 10 | 9 |
| R · N with warm-up | 131 | 58 | 45 | 26 | 16 | 11 |

Compared with the corresponding runs without warm-up, the warm-up runs added 22–25 pickups and only 1–2 full holds per pair. Q and R each finished one hold ahead of BC, with 11 wins and 10 losses on different resets in each comparison. Neither established a dependable advantage.

**Where M lost the gain.** M reached height 47 times, then completed nine holds. Of the 38 misses after reaching height, 29 recorded at least one interruption from excessive linear or angular speed. Several failure conditions can occur in one episode. This count identifies a place to investigate, without establishing a single cause.

## Can the expert rescue a rollout?

From reset, the privileged teacher completed 299/300 holds on the confirmation seeds. To measure recovery we ran BC or A for a fixed number of actions on the first 100 of those seeds, then passed control to the teacher. The clock kept running. These are assisted results. The [takeover evaluator](../../scripts/evaluate_lift_expert.py) resets the expert controller at handoff. During data collection it can also resume a compatible student motion.

| Student actions | Remaining actions | BC then teacher / 100 | A then teacher / 100 |
|---:|---:|---:|---:|
| 90 | 300 | 99 | 100 |
| 180 | 210 | 96 | 93 |
| 195 | 195 | 81 | 70 |
| 210 | 180 | 16 | 12 |
| 225 | 165 | 9 | 5 |

At action 180 the teacher still rescued most trajectories. Waiting 30 more actions left only 90 actions to grasp, lift and settle before the 90-action hold. After 210 actions of A, 73 trials reached height by action 300, but only 12 completed the dwell. Both the remaining time and the handoff state changed. [Takeover measurements](dagger-overnight/takeovers.csv)

## Sensitivity to the simulator

We reused the 300 confirmation seeds for two separate perturbations. Lower friction changed the jaw material from 1.0 static and 0.9 dynamic to 0.7 and 0.63. The augmented reset profile varied markings, color and surface finish. Each cell shows **grasps / full holds** out of 300 autonomous trials.

| Setting | BC | A | M | Q |
|---|---:|---:|---:|---:|
| Standard | 97 / 11 | 75 / 8 | — | — |
| Lower jaw friction | 90 / 4 | 69 / 7 | — | — |
| Augmented appearance | 61 / 4 | 37 / 6 | 90 / 4 | 52 / 5 |

Both BC and A grasped much less often under appearance changes. M and Q joined the appearance test only, so there is no matched standard comparison for them on this split. A few successful holds per condition give little information about robustness on hardware.

## Next experiment

Keep queries through action 180. Starting from the warm-up policy, collect additional examples at the first confirmed grasp and first height crossing. Compare phase-balanced sampling against uniform sampling with the same total optimizer steps and identical training seeds. Measure transitions from height to one, two and three seconds of stability. Increase the validation set before picking another checkpoint and reserve new seeds for the final comparison.

## Reproduce the comparisons

Use the [training setup](runbook.md) and the original BC checkpoint with its adjacent dataset manifest. The BC checkpoint SHA-256 is `8e2c4203af057d7bfcb1a83ab96b1316918e37773b965702df216218aba91e4e`. The CSVs record training overrides, selected rounds, per-checkpoint digests and exact successful seeds. In the validation CSV the warm-up query count includes one initial query per teacher episode. The training CSV counts student queries separately.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=runs/lift-chunk-bc-v1-s42/best.pt
python scripts/train_dagger.py --task lift --bc-checkpoint "$base" --seed 42 \
  --output runs/A-recovery dagger.rounds=4 dagger.episodes_per_round=50 \
  dagger.queries_per_episode=12 dagger.evaluation_episodes=24 dagger.workers=3 \
  dagger.batch_size=16 dagger.seed_start=941000 dagger.evaluation_seed_start=951000

for actor in "$base" runs/A-recovery/best.pt; do
  python scripts/evaluate_policy.py --checkpoint "$actor" --device cuda \
    --seed-start 971000 --episodes 300 --decision-frames \
    --output "$(dirname "$actor")/confirm.json"
done

python scripts/evaluate_lift_expert.py --checkpoint runs/A-recovery/best.pt \
  --prefix 180 --seed-start 971000 --episodes 100 --output runs/A-recovery/takeover.json
```

For the development screen, use `--seed-start 961000 --episodes 100`. For the follow-up, use `--seed-start 981000 --episodes 300`. Append `dagger.initial_expert_episodes=200` to the training command to reproduce M.

The [evaluator](../../scripts/evaluate_policy.py) renders the observations consumed at decision time and advances the simulator on every action. All reported autonomous comparisons checked the seed exclusions, ordered seed lists, execution settings and environment. For the stress tests, add either `--env-override reset_profile=augmented` or both `--env-override setup.arm.jaw_material.static_friction=0.7` and `--env-override setup.arm.jaw_material.dynamic_friction=0.63`.

## Run and verification notes

The standard runs used commit `be2183c`, the evaluation CLI used `9a6b41a` and the warm-up training runs used `a5e2893`. The server ran PyTorch 2.12.1 with CUDA 12.6 and SAPIEN 3.0.3 on a shared RTX 3080 Ti. All 18 training jobs exited successfully. The results cover 2,328 validation episodes, 7,500 autonomous evaluation episodes and 1,300 teacher or takeover episodes. The same resets recur across policies and conditions.

As a cross-check we repeated 580 episodes with cameras rendering every action. Every recorded per-episode field matched the decision-only evaluation. The completed blocks covered 200 BC and 180 A episodes from seed 971000, plus 100 M and 100 Q episodes from seed 981000. The 07:59:35 cutoff interrupted three additional blocks, which are excluded.

The first training job started at 02:03 Hong Kong time. The last rendering checks had a cutoff just before 08:00. Across 1,417 samples at roughly 15-second intervals, device utilization averaged 44.9% and peaked at 100%. The device was busy in 1,412 samples. These readings include other jobs on the shared GPU. Simulation and replay also used CPU time.

We verified all 5,400 downloaded episode files against their manifest hashes and selected checkpoints against evaluation digests. The repository contains the code and compact results. Checkpoints, camera data and raw rollout reports stay outside Git.
