# Architecture evaluation

| Task | Initial scene | Successful episode |
|---|---|---|
| Lift | Right arm, one red cube in the right-hand zone | Keep the cube underside at least 5 cm above the tabletop for three continuous seconds with a stable opposing-jaw grasp. The course-height metric records a crossing within 300 actions. [Lift scoring](../../src/so101/simulator/lift_env.py) |
| Stack | Right arm, red and green cubes in the right-hand zone | After grasping red, release it on top of green with green supported by the table. Both cubes must stay clear of the arms and stable for 0.5 s. Center offset is diagnostic only. [Stack scoring](../../src/so101/simulator/stack_env.py) |

The evaluator looks for `dataset.json` next to the checkpoint. Supply `--manifest PATH` if it is elsewhere. A missing explicit path stops evaluation. A missing automatic lookup produces a warning and sets `seed_exclusions.verified` to false. Check this field before reporting held-out scores. The exclusion set includes candidates rejected during BC replay.

## BC study protocol

| Use | Starting seed | Count |
|---|---:|---:|
| Checkpoint and execution selection | 600000 | 20 |
| Architecture development | 610000 | 100 |
| Independent finalist confirmation | 620000 | 100 |
| Frozen test | 700000 | 100 |

[Seed generation](../../src/so101/evaluation/protocol.py) keeps the ten random diagnostic cases common to both tasks. All autonomous sets skip demonstration parents including rejected replays and intervention seeds. Use the [staged launcher](../training/runbook.md) for confirmation and test. The standalone evaluator also accepts explicit seed lists for diagnosis.

- **Offline** — [diagnose_bc.py](../../scripts/diagnose_bc.py) uses unaugmented starts every five steps in train and validation. Report cumulative windows of 1, 5, 15 and 30 commands, masking invalid offsets. Per-joint MAE is in degrees or gripper percentage points. Compare raw, sequentially limited, copied and measured targets, clipping magnitude and frequency. Check direction when expert displacement from the fixed anchor exceeds 1 degree or percentage point. For swaps use one middle window per episode and phase, cyclically exchanging both history frames for a camera or only the input command. Preserve the true reference for decoding. Swap L1 uses the normalized physical range.
- **Autonomous** — measure initiation at the first arm displacement above 3° from reset, and stalls when it never occurs. Contact, opposing-jaw grasp and continuous 2 cm pickup for 0.5 s use the physics clock. Report pickup by 225 and 300, height by 300 and completion by the task deadline (1,350 commands at 30 Hz for all three tasks). Inspect mean clipping fraction, command versus measured grip gap, interruptions, falls, timeouts and mean absolute second differences divided by per-joint slew. Latencies cover all policy calls, including queued commands. Track retention, green displacement, minimum carrying offset, supported release and stable dwell. Undefined conditional rates are null.
- **Selection** — rank `best_pickup.pt` by pickup at 300, pickup at 225, grasp, success and lower physical error. Rank `best_task.pt` by success, pickup at 300, then height and hold for Lift or supported release and dwell for Stack, followed by lower physical error. The tiebreaker averages validation errors of the first five issued targets. Keep the earlier checkpoint on an exact tie.
- **Handoff** — match held-out LeRobot trajectories by identity and digest. Replay the prefix until grasp, pickup or Lift height is observed live. Retain measured history and the last issued expert command, with empty pending predictions. The remaining deadline is unchanged. Record the transfer step and skipped seeds. These reports include expert prefix events. Interpret suffix completion separately from autonomous success.
- **Comparison** — [compare_bc.py](../../scripts/compare_bc.py) rejects handoffs, unverified exclusions and mismatched environments or seed sets. It reports Wilson 95% intervals and paired gains, losses and percentage-point differences against the first report. For repeats it checks seeds 42/43/44, matching training settings, execution and parent assignments. Read the individual scores, mean, sample standard deviation and median before deciding to promote.

The [streamed DAgger experiment](../../README.md#reproduce-the-lift-run) has its own seed ranges and evaluation schedule.
