# Evaluation

The [TA demonstration regression](../simulation/ta-refined.md) replays measured follower motion and recorded jaw targets. On the full archive, `ta_refined` passes 50/50 Lift, 85/100 Stack and 77/100 Sort replays. These are simulator outcomes. The data contains no official per-episode success labels. The test checks the first qualifying physics tick and stops at the end of the recorded motion, without appending extra settling time.

| Task | Initial scene | Successful episode |
|---|---|---|
| Lift | Right arm, one red cube in the right-hand zone | The TA replay uses an opposing-jaw grasp with 5 cm of underside clearance. The separate Lift Hold training task adds a three-second stable hold. [Lift scoring](../simulation/tasks/lift.md#three-second-hold-for-policy-training) |
| Stack | Right arm, red and green cubes in the right-hand zone | Release red onto green and clear the jaws. Require a prior grasp, support on green with green on the table, and low motion for 0.5 s. The 5 mm flag is diagnostic. [Stack scoring](../simulation/tasks/stack.md#reset-and-scoring) |
| Sort | Both arms, red and green cubes in the shared middle zone | Place red in the right follower's outer zone and green in the left follower's outer zone. Both cubes must be released, supported by the table and fully contained for the same stable 0.5 s. Per-arm carry is diagnostic. The live simulation budget is 45 s. [Sort scoring](../simulation/tasks/sort.md) |

The Sort mapping follows the final scene in Figure 6 and the sampled completed course demonstrations. Confirm the conflicting figure legend with the course staff before reporting a course-facing Sort result. [Sort simulator configuration](../../configs/sort_env.yaml)

The scored Lift height comes from the lowest transformed collision corner. Stack centering uses the horizontal separation between collision centers. The task scorers use elapsed physics time and enforce the contact and motion checks in the linked task pages. The course specifies the physical outcomes, and the simulator configs record the project thresholds. [Task diagrams, Figures 4–6](../../guidance/track1_details/track1_realworld_details.pdf)

The current evaluator runs Lift and Stack through the console-compatible actor. The chunk launcher uses 20 validation seeds from 600,000 for checkpoint selection and 100 development seeds from 610,000 for model comparisons. After freezing the models, evaluate on 100 held-out seeds from 700,000, excluding all parent seeds. The earlier baseline used 300,000 and 500,000. Supply the seed ranges explicitly. Compare contact, grasp and continuous pickup by actions 225 and 300 alongside full success. Both tasks use a 390-action horizon. Save `test.json` in each run directory. Check matching seed sets and resolved environments before comparing success and its Wilson 95% interval. Use `--record-dir` and `--record-seed` to collect replayable successes and failures. Sort has a simulator scorer and reference trajectory and needs a dual-arm learned policy before it can join this evaluator. [Evaluation commands](../training/runbook.md#3-train-lift-then-stack) · [Dashboard](../training/progress.md#data-contract)

The evaluator looks for `dataset.json` next to the checkpoint. Supply `--manifest PATH` if it is elsewhere. A missing explicit path stops evaluation. A missing automatic lookup produces a warning and sets `seed_exclusions.verified` to false. Check this field before reporting held-out scores. The exclusion set includes candidates rejected during BC replay.

The grading reference scores trajectory collection and deployable-policy evaluation separately. For each task, an environment earns 1 point, collection above 50% success earns 1, and a deployable policy above 50% in simulation earns 1 (20–50% earns 0.5). Simulated object poses can support collection and scoring. The evaluated policy receives only images, prompt, and proprioception. Real-robot evaluation adds up to 1 point per task for above 30% success (10–30% earns 0.5). The literature review and self-defined task/method account for 2 and 6 further points respectively, with up to 2 bonus points for approved custom-task deployment. [Project Announcement, §§4.2–4.4](../../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf)

The bundled recording exercises the adapter. Use a physics-based episode to measure whether actions achieve the task. [Available data](../data/README.md)

## BC study protocol

| Use | Starting seed | Count |
|---|---:|---:|
| Checkpoint and execution selection | 600000 | 20 |
| Architecture development | 610000 | 100 |
| Independent finalist confirmation | 620000 | 100 |
| Frozen test | 700000 | 100 |

[Seed generation](../../src/so101/evaluation/protocol.py) keeps the ten random diagnostic cases common to both tasks. All autonomous sets skip demonstration parents including rejected replays and intervention seeds. Use the [staged launcher](../training/runbook.md) for confirmation and test. The standalone evaluator also accepts explicit seed lists for diagnosis.

- **Offline** — [diagnose_bc.py](../../scripts/diagnose_bc.py) uses unaugmented starts every five steps in train and validation. Report cumulative windows of 1, 5, 15 and 30 commands, masking invalid offsets. Per-joint MAE is in degrees or gripper percentage points. Compare raw, sequentially limited, copied and measured targets, clipping magnitude and frequency. Check direction when expert displacement from the fixed anchor exceeds 1 degree or percentage point. For swaps use one middle window per episode and phase, cyclically exchanging both history frames for a camera or only the input command. Preserve the true reference for decoding. Swap L1 uses the normalized physical range.
- **Autonomous** — measure initiation at the first arm displacement above 3° from reset, and stalls when it never occurs. Contact, opposing-jaw grasp and continuous 2 cm pickup for 0.5 s use the physics clock. Report pickup by 225 and 300, height by 300 and completion by 390. Inspect mean clipping fraction, command versus measured grip gap, interruptions, falls, timeouts and mean absolute second differences divided by per-joint slew. Latencies cover all policy calls, including queued commands. Track retention, green displacement, minimum carrying offset, supported release and stable dwell. Undefined conditional rates are null.
- **Selection** — rank `best_pickup.pt` by pickup at 300, pickup at 225, grasp, success and lower physical error. Rank `best_task.pt` by success, pickup at 300, then height and hold for Lift or supported release and dwell for Stack, followed by lower physical error. The tiebreaker averages validation errors of the first five issued targets. Keep the earlier checkpoint on an exact tie.
- **Handoff** — match held-out LeRobot trajectories by identity and digest. Replay the prefix until grasp, pickup or Lift height is observed live. Retain measured history and the last issued expert command, with empty pending predictions. The remaining deadline is unchanged. Record the transfer step and skipped seeds. These reports include expert prefix events. Interpret suffix completion separately from autonomous success.
- **Comparison** — [compare_bc.py](../../scripts/compare_bc.py) rejects handoffs, unverified exclusions and mismatched environments or seed sets. It reports Wilson 95% intervals and paired gains, losses and percentage-point differences against the first report. For repeats it checks seeds 42/43/44, matching training settings, execution and parent assignments. Read the individual scores, mean, sample standard deviation and median before deciding to promote.

## Record a third-person checkpoint video

Run the evaluator from the repository root with FFmpeg on `PATH`. Use the same device, environment overrides, and seeds as the evaluation you want to inspect. Select `--video-dir` and `--record-seed` to save a third-person MP4 with the step, task measurements, and commanded and measured gripper opening.

```bash
"$PYTHON_BIN" scripts/evaluate_policy.py --device cuda \
  --checkpoint runs/lift-chunk-bc-v1-s42/best.pt \
  --episodes 1 --seed-start 610035 --record-seed 610035 \
  --video-dir runs/policy-videos/lift-bc
```

The example writes `runs/policy-videos/lift-bc/lift-610035.mp4`. Add `--record-dir` to save replayable observations and actions alongside the video. For a different view, pass `--env-override operator_view.yaw_deg=-100` or adjust `operator_view.distance_m`.

## Submission and real-robot evaluation

The intended real evaluation host has an i9-13900H, 32 GB RAM, and an RTX 4070 with 8 GB VRAM. The handout allows about 30 minutes for the team's on-site test. The December 30, 2026 presentation requires a robot or simulation video. The January 6, 2027 final submission calls for reproducible results, code, configurations, checkpoints, assets, and run instructions.
