# Lift DAgger

The [trainer](../../src/so101/trainer/dagger.py) fine-tunes a v2 Lift chunk policy using the [privileged teacher](../../src/so101/expert/lift.py). It measures the student alone before training and after every round. The simulation teacher needs collision geometry, contacts and velocities. The saved actor uses the same RGB and joint observations as BC.

The [overnight study](dagger-overnight.md) compares 18 larger runs, repeats the first promising recipe on new training seeds and measures expert takeovers at fixed times.

## Run a pilot

Use the [training environment](runbook.md) with the simulator renderer, the original v2 Lift checkpoint, its adjacent `dataset.json` and the curated Lift collection. If the collection is missing, run `python scripts/download_sim_demos.py --task lift`. Supply `--manifest` or `--data` for other paths. Use a new output directory for each run.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/train_dagger.py \
  --task lift --bc-checkpoint runs/lift-chunk-bc-v1-s42/best.pt \
  --output runs/lift-dagger-s42 \
  dagger.rounds=2 dagger.episodes_per_round=8 dagger.queries_per_episode=8 \
  dagger.evaluation_episodes=12 dagger.workers=4
```

Omit the Hydra overrides for the [default schedule](../../configs/dagger.yaml). Each round uses fresh seeds from 900000, skipping all demonstration and validation seeds. Fixed validation seeds start at 920000. Reserve separate seeds for comparisons after checkpoint selection.

With `dagger.initial_expert_episodes=N` the first update uses N full teacher rollouts from reset. It takes the initial action chunk and samples phase windows from successful continuations. The next updates use student-state queries as usual and retain these initial examples. The additional seeds follow the original student seed range. The manifest marks these rows as `expert_reset` and the metric log labels this stage `expert`. A value of zero preserves the original schedule.

## How labels are generated

1. The student drives the simulator alone up to the last sampled query. Queries are spread over decision boundaries through action 180. With the current checkpoint the student replans every five commands, using the current and previous decision's front and wrist images and measured joints.
2. For each query a [worker](../../src/so101/expert/branches.py) resets to the same seed and replays the actual student commands up to that point. It checks joint positions and velocities, cube pose and velocities, contact and hold state. A mismatch stops training. The worker follows the expert for one prediction horizon, normally 30 actions. This produces one coherent target chunk. Padding after termination is masked out.
3. The teacher resumes an aligned descent or a clear approach when possible. It also attempts a full recovery after the last student query. If this succeeds, the trainer adds up to three examples per phase so that closure, lifting and holding appear even when the student rarely reaches them. Use `dagger.recovery_per_phase=0` for only student-state queries. A failed recovery never removes earlier query labels.
4. Each epoch shuffles all accumulated examples with an equal number of uniformly sampled BC training windows. The loader checks the BC manifest, command compatibility and original split. The loss is masked L1 on normalized absolute commands. The encoder and its batch normalization statistics stay frozen by default. The process caches decoded training episodes and keeps all corrections in memory.
5. The updated student drives the next round. Validation uses the regular three-second hold scorer under the 390-action deadline. Best-checkpoint selection ranks full success, height by action 300, pickup by 300 and grasp rate in that order. Exact ties keep the earlier checkpoint, including the original BC actor at round zero.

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
