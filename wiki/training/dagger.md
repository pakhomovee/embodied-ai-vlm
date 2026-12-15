# Lift DAgger

The [trainer](../../src/so101/trainer/dagger.py) fine-tunes a v2 Lift chunk policy using the [privileged teacher](../../src/so101/expert/lift.py). It measures the student alone before training and after every round. The simulation teacher uses collision geometry, contact information and measured joints. The saved actor uses the same RGB and joint observations as BC.

## Run a pilot

Use the [training environment](../../README.md#setup) with the simulator renderer, the original v2 Lift checkpoint, its adjacent `dataset.json` and the curated Lift collection. If the collection is missing, run `python scripts/download_sim_demos.py --task lift`. Supply `--manifest` or `--data` for other paths. Use a new output directory for each run.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/train_dagger.py \
  --task lift --bc-checkpoint runs/lift-chunk-bc-v1-s42/best.pt \
  --output runs/lift-dagger-s42 \
  dagger.rounds=2 dagger.episodes_per_round=8 dagger.queries_per_episode=8 \
  dagger.evaluation_episodes=12 dagger.workers=4
```

Omit the Hydra overrides for the [default schedule](../../configs/dagger.yaml). Each round uses fresh seeds from 900000, skipping all demonstration and validation seeds. Fixed validation seeds start at 920000. Reserve separate seeds for comparisons after checkpoint selection.

## How labels are generated

1. The student drives the simulator alone up to the last sampled query. Queries are spread over decision boundaries through action 180. With the current checkpoint the student replans every five commands, using the current and previous decision's front and wrist images and measured joints.
2. For each query a [worker](../../src/so101/expert/branches.py) resets to the same seed and replays the actual student commands up to that point. It checks joint positions and velocities, cube pose and velocities, contact and hold state. A mismatch stops training. The worker follows the expert for one prediction horizon, normally 30 actions. This produces one coherent target chunk. Padding after termination is masked out.
3. The teacher resumes an aligned descent or a clear approach when possible. It also attempts a full recovery after the last student query. If this succeeds, the trainer adds up to three examples per phase so that closure, lifting and holding appear even when the student rarely reaches them. Use `dagger.recovery_per_phase=0` for only student-state queries. A failed recovery never removes earlier query labels.
4. Each epoch shuffles all accumulated examples with an equal number of uniformly sampled BC training windows. The loader checks the BC manifest, command compatibility and original split. The loss is masked L1 on normalized absolute commands. The encoder and its batch normalization statistics stay frozen by default. The process caches decoded training episodes and keeps all corrections in memory.
5. The updated student drives the next round. Validation uses the regular three-second hold scorer under the 1,350-action deadline. Best-checkpoint selection ranks full success, height by action 300, pickup by 300 and grasp rate in that order. Exact ties keep the earlier checkpoint, including the original BC actor at round zero.

## Check expert consistency

Lift experts v2 through v6 choose their next action from the current simulator state, clock and last applied command. A new controller can continue an aligned descent or a partly closed grasp. A low hand that needs clearance rises until it clears the cube. In v2 and v3, holding preserves the last commanded arm target so that restarting cannot accumulate joint tracking error. The phase name describes the action just issued.

New runs record `lift_expert_version` in `dataset.json`. The [episode viewer](../../scripts/visualize_dagger.py) uses [v1](../../src/so101/expert/legacy_lift.py) for unversioned runs, including the original pilot and overnight study. It selects the corresponding archived controller for v2 through v5. New runs use [expert v6](../../src/so101/expert/lift.py) with measured jaw feedback and [geometry-based pickup](../../src/so101/expert/pickup.py). Collect fresh data to train with its labels. The [current hold rule](../../README.md#lift-success-and-teacher-control) changes episode termination, so archived scores and terminal masks can differ from fresh replays.

The [replanning check](../../scripts/check_lift_replanning.py) verifies the saved prefix and regenerates reference chunks if the expert version differs. Run it from the project root with the original A-recovery dataset.

```bash
run=runs/cloud-dagger-1214/A-recovery
python scripts/check_lift_replanning.py "$run" --v2 --output runs/lift-replan-v2
python scripts/check_lift_replanning.py "$run" --legacy --output runs/lift-replan-v1
```

For each student query, execute five teacher commands, construct a new controller and compare its next 25 commands with actions 6–30 of the uninterrupted plan. Exact agreement includes the gripper. Full takeovers start from the last query in each episode. New runs allow 1,350 actions for the episode, including the three-second hold. The archived results below used a 390-action deadline.

| Check | Original expert | Expert v2 |
|---|---:|---:|
| Exact match on all 25 commands | 620/2,400 | 2,400/2,400 |
| Successful takeover without restart | 188/200 | 196/200 |
| Successful takeover with one restart after five commands | 193/200 | 196/200 |
| Successful takeover with restarts every five commands | 1/200 | 196/200 |
| Successful from reset with restarts every five commands, seeds 991000–991099 | 4/100 | 100/100 |

All three restart schedules produced identical v2 command sequences for every tested takeover and reset. Seeds 941048, 941134, 941152 and 941174 reached lifting height but timed out before completing a hold. The archived episode prefixes were used during development.

The 200 continuous takeovers averaged 4.87 clearance actions with v2, down from 11.33. Both teachers started with clearance at 1,642 of the 2,400 student states. Consistency here means following the same plan when the expert's first five actions are executed. A student that takes different actions can reach a different state and receive a different correction. These tests leave agreement with human demonstrations and learned policy performance open.

## Inspect a run

- `validation-000.json` contains the initial BC score. Compare subsequent reports on the same seeds. `metrics.jsonl` records aggregate counts and loss by round.
- `best.pt` and `latest.pt` load with the existing policy evaluator. Check `best.json` for the selected round. `training.pt` also contains optimizer state.
- `dataset.json` preserves the BC split and lists the student seeds, query counts, recovery outcomes and hashes. Each `round-NNN/<seed>.npz` stores the student prefix in `commands`, decision offsets in `steps`, actor inputs in `rgb` and `joints`, and teacher targets in `actions` with a validity `mask`. The `phases` field distinguishes student queries from examples in the expert continuation. It stays outside the network inputs.

## Pilot results

The two-round pilot used the command above with the output directory `runs/lift-dagger-recovery`. Sixteen student rollouts provided 128 queried decisions. All 16 final takeovers succeeded and supplied 232 additional recovery windows. The three checkpoints each completed 1 of 12 validation holds. Round one won the height tie-break with four height crossings by action 300.

A separate paired comparison on development seeds 930000–930049 gave the following student-only outcomes. These seeds also informed an earlier collection experiment, so reserve fresh seeds for a final test.

| Actor | Opposing grasp | Height by action 300 | Three-second hold |
|---|---:|---:|---:|
| Starting BC | 18/50 | 7/50 | 2/50 |
| Round one, selected by validation | 21/50 | 6/50 | 0/50 |
| Round two, final update | 27/50 | 7/50 | 4/50 |

The final actor grasped more frequently, but the number reaching the height threshold stayed flat. Two additional full holds are too few to establish a reliable gain. Keep the original BC checkpoint for comparisons.
