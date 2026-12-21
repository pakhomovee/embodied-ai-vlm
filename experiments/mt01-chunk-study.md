# MT-01 Lift · Longer action chunks in simulation

**Longer chunks can turn a postponed close into a lift in simulation.** The shortest successful chunk was nine actions at the last cube position. Across five positions, 21 actions gave the most consistent results with a one-frame delay. It still missed three positions. The [supervised hardware trial](#hardware-trial-and-dagger-recovery-on-16-december) produced close commands but missed the cube. Five actions remain the default.

[Watch the simulated approaches](../runs/console-v2/chunk-study-CYyYHNvM/MT-01-simulated-chunks.mp4) · [Trial results](records/mt01-chunk-study.csv) · [Simulation script](../scripts/mt01_chunk_study.py)

## Replaying the 00:33 home session on 16 December

The [source run](../runs/console-v2/home-ta-2vnshj9x.jsonl) sent 764 commands in 32.8 seconds. Of 153 predictions, 148 included a close at some point in their 30 actions. The earliest close was at step eight. No close made it into the five actions executed before each new prediction.

The first experiment used the recorded read and send times, camera receipt ages, calibrated initial pose and the estimated cube center of (269.1, −15.4) mm. SAPIEN generated new views, joint readings and contacts as the arm moved. All ten lengths had the same 764-command budget. Success ends a run when the cube bottom reaches 50 mm while both fingers exert opposing forces.

| Actions per plan | First close command | Peak cube clearance | Outcome |
|---|---:|---:|---|
| 5, 6, 7, 8, 10, 15 | None | ≤0.01 mm | Stayed open |
| 9 | 52 | 50.33 mm | Lift |
| 12 | 52 | 50.91 mm | Lift |
| 20 | 53 | 50.32 mm | Lift |
| 30 | 54 | 0.00 mm | Closed without a grasp |

The nine-action run first closed on the seventh action of the plan starting at command 46. The twelve-action run closed on the fourth action of the plan starting at 49. Following more of an earlier plan changes the next observations and predictions. Simply counting closes in a longer slice of the old log would miss this effect.

The video shows the first 3.75 simulated seconds at half speed. It freezes the successful trial at its final pose. Jaw opening comes from the simulated joints. Cube clearance is the lowest point on the cube.

## Robustness checks

For these trials I moved the recorded inference delays to each new planning boundary and kept the recorded wait after each send. Each trial had a 175-command budget, about seven seconds. The extra delays below are sensitivity tests added to both cameras' receipt ages. The true time between exposure and receipt is unknown.

At the last position, **9, 12, 13, 18, 19, 20, 21 and 28** lifted among all 26 lengths from 5 through 30. Of those eight, only 19, 20 and 21 still lifted with 33.3 ms more delay. With 87 ms extra, none of the 26 lifted. One trial at length 25 briefly grasped the cube and raised its bottom only 1.87 mm.

| Actions | Closes at logged ages | Lifts at logged ages | Closes with +33.3 ms | Lifts with +33.3 ms |
|---|---:|---:|---:|---:|
| 5 | 0/5 | 0/5 | 0/5 | 0/5 |
| 19 | 4/5 | 2/5 | 4/5 | 1/5 |
| 20 | 5/5 | 1/5 | 5/5 | 1/5 |
| 21 | 5/5 | 2/5 | 5/5 | 2/5 |

The five positions were (269.1, −15.4), (261.4, −15.1), (248, 0), (283, −40) and (315.6, 33.1) mm. Each cell counts distinct positions with at least one close or a successful lift. The two successful positions for 21 were the last position and (283, −40). The placements and lengths were selected during exploration and do not estimate a general success rate.

The result also depended on inference time. The median recorded warm prediction cost was 23.6 ms. With a modeled 40 ms warm prediction cost at the last position, 19 succeeded at both logged ages and +33.3 ms. Under that same cost, 20 and 21 succeeded only with the additional frame delay.

## Observation history and clearance

The [simulation executor](../scripts/mt01_chunk_study.py) keeps the checkpoint's four paired images and states at offsets −15, −10, −5 and 0 relative to each new plan. The logged camera age at each selected command determines the render time. The gripper decoder uses current opening feedback for every command, including between predictions. The controller limits stay in place. A [test with the actual checkpoint](../tests/test_mt01_chunk_study.py) reproduces the standard five-action outputs exactly. The policy file, checkpoint, wrist weights, gripper decoder and hardware console were unchanged.

As a separate test, spacing the four observations by the new chunk length made all six runs at lengths 9, 12 and 20 fail. The lowest **target** in each trial would have placed a fingertip 38–82 mm below the modeled table. The simulated fingers did not reach those targets. This makes a simple change to the stride inappropriate for hardware.

The simulated five-action baseline stayed at least 28.3 mm above the table after command 25. The corresponding physical estimate was 14.9 mm. This mismatch and the [observed lateral miss](mt01-steering.md) limit transfer to hardware. No physical robot or camera was accessed for these tests.

## Hardware trial and DAgger recovery on 16 December

The [home TA run](../runs/console-v2/home-ta-70t5d3hr.jsonl) used the corrected view, 21 actions per prediction and five-command observation spacing. It sent 260 commands at 24.45 Hz. The median interval between predictions was 861 ms. Of 13 predictions, seven contained a close and the arm received 20 close decisions. Recomputing every gripper target from the logged decisions and encoder readings reproduced all 260 sent targets.

| Commands | What happened |
|---|---|
| 99–105 | Seven close decisions lowered the requested opening from 46% to 25% of calibrated travel. |
| 106–114 | The next prediction reopened the gripper for nine commands. The prior prediction would have continued closing. The measured opening bottomed at 27.33% at command 107. The lower tip reached an estimated 15.2 mm above the table at 108. |
| 115–126 | Twelve close decisions. The first 17% target came at 122, with the lower tip already about 69 mm up. |
| 127–128 | Reopening started again. The opening reached 19.14% with the lower tip about 120 mm up. |
| 189 | One isolated close decision. |

At command 106 the [alignment analysis](../runs/console-v2/chunk21-NndY1CAw/actual.json) puts the gripper **about 21 mm to the right of the cube**. The initial top view with a stationary cube gives 21.7 mm and the contemporaneous wrist view gives 20.8 mm. Both estimates depend on the arm model. No physical gap or grip force can be inferred directly from the encoder percentages.

### What the teacher did

The [multitask collector](https://github.com/pakhomovee/embodied-ai-vlm/blob/1efb6b6cb5f6763a82dec774e011d5d9491c4462/src/so101/trainer/parallel.py#L159-L211) replays student commands and queries the [V6 Lift teacher](https://github.com/pakhomovee/embodied-ai-vlm/blob/1efb6b6cb5f6763a82dec774e011d5d9491c4462/src/so101/expert/lift.py#L231-L293) in a separate simulation. It sees the cube pose and finger contacts. The [binary gripper decoder](https://github.com/pakhomovee/embodied-ai-vlm/blob/1efb6b6cb5f6763a82dec774e011d5d9491c4462/src/so101/actuator/gripper.py#L22-L52) is identical to the class shipped with MT-01.

The [physics-only comparison](../runs/console-v2/chunk21-NndY1CAw/teacher.py) used the recorded joint pose, previous target and initial estimated cube center, with an upright 29 mm cube aligned to the table. These were settled restarts. Velocities and any actual cube displacement were unknown. The [restart at command 108](../runs/console-v2/chunk21-NndY1CAw/teacher-107.json) cleared the cube, realigned and descended before closing. At the first close the simulated lateral error was about 0.5 mm. The teacher sent eight consecutive close decisions before lifting, then kept closing during the lift. The simulated cube bottom reached 50.6 mm. The [other starts](../runs/console-v2/chunk21-NndY1CAw/recovery.log) include one rejected at command 106 because the simulated scene did not settle.

### Empty-gripper test

The [supervised gripper test](../runs/console-v2/chunk21-NndY1CAw/jaw-test-c0ovavcy.json) used only the open and close decisions from the simulated recovery, with live feedback at 30 Hz. The user held a local button. A gradual opening to 46% preceded the teacher sequence. The eighth close requested 17%. The last reading was **17.27%**. The operator confirmed that the final gap was narrower than the cube. The five other joint goals stayed unchanged. Torque remained on. This verifies empty travel. A loaded lift and an autonomous physical recovery remain unverified.

## Why the first close reversed

The [DAgger rollout](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/trainer/parallel.py#L104-L124) and [home adapter](../scripts/mt01_action_chunks.py#L65-L75) both use the sign of each action's sixth output. A positive score selects CLOSE. The [gripper decoder](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/actuator/gripper.py#L23-L52) computes one target per call. From 46% open, eight consecutive CLOSE decisions request 43, 40, 37, 34, 31, 28, 25 and 17%. OPEN immediately increases the last target by up to ten points. The decoder carries no instruction to finish an interrupted close.

The [command trace](records/mt01-closure-trace.csv) shows all three close sequences ended on the first action of a new prediction. At each boundary the last nine scores from the old prediction were positive and all nine replacements were negative. The time column measures seconds since the first send. Jaw readings precede the corresponding send.

| Replan command | Consecutive closes before it | Old score → new score for this command | Target if old score retained | Target sent |
|---|---:|---:|---:|---:|
| 106 | 7 | +1.378 → −0.230 | 17% | 35% |
| 127 | 12 | +1.819 → −9.692 | 17% | 28.5% |
| 190 | 1 | +0.671 → −2.089 | 40% | 46% |

The first reopen came 319 ms after the first close. In the separate empty-jaw test it took 468 ms from the first close request to the first reading below 20%. Conditions and timing differed. A target of 17% on one command does not mean the fingers have reached it. The logs show the change in decision, but cannot isolate which observation caused it.

### Would continuing the close have been enough?

The [physics replay](../runs/console-v2/chunk21-NndY1CAw/close_replay.py) kept the five recorded arm targets and send times fixed, rounding time to the nearest 240 Hz tick. The second row shifts the simulated cube 21 mm to the operator's right to put it in the path of the gripper. The later arm motion stays identical in command space. These are controlled comparisons, with no new model predictions.

| Simulated 29 mm cube | Recorded jaw commands | Change only decision 106 to CLOSE | Use the old plan's CLOSE decisions at 106–114 |
|---|---|---|---|
| Estimated original position | Miss | Miss | Miss even at 17% opening |
| Shifted 21 mm right | Miss | Brief opposing contacts, no lift | Lifted 50.4 mm |

In the last column, the original decisions at 115–126 already requested CLOSE, so the change bridges the whole interruption. The [25 replay cases](records/mt01-closure-replay.csv) include controls that reuse the recorded decisions with simulated feedback, a restart at command 99 and two additional depths. The shifted cases also lifted with sustained closing at 5 and 10 mm greater depth. These checks use the same recorded arm trajectory and do not estimate the success rate of a live policy. The 21 mm shift tests the measured miss in this run and is not a proposed calibration offset.

## Reproduce offline

From the project root, the default command compares ten lengths at fixed recorded times. The next command sweeps all 26 lengths at two delays using the adjusted planning times.

```sh
export PYTHONPATH="$PWD/src:$PWD"
log=runs/console-v2/home-ta-2vnshj9x.jsonl
scripts/h0/.venv/bin/python -m scripts.mt01_chunk_study "$log"
scripts/h0/.venv/bin/python -m scripts.mt01_chunk_study "$log" \
  --commands 175 --rephase --age-ms 0 87 --lengths {5..30}
scripts/h0/.venv/bin/python -m scripts.mt01_chunk_study "$log" \
  --commands 175 --rephase --age-ms 0 33.333 --lengths 5 19 20 21 \
  --xy 269.1 -15.4 --xy 261.4 -15.1 --xy 248 0 --xy 283 -40 --xy 315.6 33.1
```

Use `--plan-ms 40` with `--rephase` for the slower inference test, or `--replan-history` for the alternate history. An optional `--output` path writes a new JSON lines file without renderer messages.

The CSV contains 153 trials across 145 distinct conditions. The eight rows marked `repeat=True` matched the original results and are excluded from the counts. Empty `first_close` means the jaws never received a close. Empty `plan_ms` uses recorded prediction costs. The two clearance columns use measured and commanded angles after the first 25 commands. Blank `table_contact` means that contact was not tracked in the initial ten trials.
