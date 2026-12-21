# Why MT-01 kept the gripper open · 15 December 2026

The [23:46 and 23:47 follow-up](mt01-grasp-alignment.md) compares the center and upper-left attempts after restoring TA timing, using the newly logged red regions in both cameras.

**The 23:01 run never sent a close command.** The policy predicted a future grasp in 54 of 59 plans. Its earliest close was at step 15 of a plan. The [adapter](../scripts/mt01_course_policy.py) uses steps 1–5, then takes a new observation and replaces the forecast. All 292 executed scores were negative. The strongest was −1.726 and the threshold is zero.

## What the real arm did

The operator saw the fingers on opposite sides of a cube near the center with neither finger touching the table. At command 146 the two estimated fingertip clearances were 13.9 and 8.5 mm. The lowest estimate was 7.85 mm at command 147. Both fingertips could have been below the top of a 29 mm cube. The estimates depend on calibration and cannot establish contact or horizontal overlap.

The [logged scores](../runs/console-v2/grasp-study-144LWNua/real.csv) show how the forecast moved. Each row describes a new prediction. The last column assumes the entire plan were carried out.

| First command of plan | First positive step out of 30 | Implied close command |
|---:|---:|---:|
| 51 | 15 | 65 |
| 61 | 27 | 87 |
| 146 | 24 | 169 |

The [session](../runs/console-v2/home-ta-cnfjiv2r.jsonl) recorded identical policy, limited and sent targets throughout. After opening, the gripper target stayed at 46%. There was no request for the motor to close. A later positive score depends on the approach predicted in that same plan. Executing an old prediction would ignore the intervening observations.

The [console loop](../guidance/track1_robot_console/scripts/lift_loop.py) waits 33.3 ms after the work of each command. The run averaged 21.63 Hz. The median time between observations used for predictions was 231.9 ms, compared with 166.7 ms at the training rate of 30 Hz. Four observations thus span roughly 0.70 s instead of 0.50 s. Median time from reading the joints to sending the first action of a new plan was 39.7 ms.

## What changed the outcome in simulation

I kept the same MT-01 weights, wrist adapter, five-step execution, decoder, limits, home angles and side iPhone projection. The [wrist projection](../scripts/mt01_wrist_projection.py) maps pixels from the [estimated home mount](../configs/mt01_home_wrist.json) to the [view used for training](../output/mt01-wrist/wrist.json). It assumes points lie on one plane near the fingertips. The 110 mm distance is measured from the gripper origin along its negative Z axis. It is independent of tabletop height.

In the [fixed trajectory comparison](../runs/console-v2/grasp-study-144LWNua/pose-replay.csv), I rendered seven plausible cube locations at the real joint readings through command 161. Both the current view and a 100 mm remap gave zero close decisions in the first five steps. The next comparison allowed the policy to change the entire approach from the first observation.

Each cell below counts successful simulated lifts of at least 50 mm in five placements near the center. All start from the logged initial pose, use the logged camera receipt ages and have a budget of 292 commands. The placements in millimeters are (250, 2), (260, −8), (240, 12), (247, 2) and (253, 2).

| Virtual timing | Current wrist view | Wrist aligned at 110 mm |
|---|---:|---:|
| Recorded timing, 21.63 Hz | 0/5 | 0/5 |
| Average 30 Hz, with catch-up commands | 0/5 | 5/5 |
| At least 33.3 ms between sends, recorded prediction cost, 28.09 Hz | 0/5 | 2/5 |
| At least 33.3 ms between sends, modeled 23 ms warm predictions, 30 Hz | 0/5 | 4/5 |

The clearest example is the [center replay](../runs/console-v2/grasp-study-144LWNua/paired-final.log) at an average 30 Hz. With the aligned wrist view, the first positive step moved from 14 to 10 to 6 to 4 over successive plans starting at commands 41, 46, 51 and 56. The gripper started closing at command 59 and the cube rose 50.46 mm. With the current view those steps were 14, 10, 7 and 27. The arm missed the grasp.

The average-rate schedule keeps the logged prediction cost and allows 4 ms to acquire an observation. It can send two commands only 20.8 ms apart in the center example. The two minimum-spacing schedules estimate observation overhead from the session after subtracting the configured sleep. The last row substitutes 23 ms for warm prediction cycles. All clocks are rounded to 240 Hz physics ticks.

## Can the same computation fit the time budget?

The four-frame history normally repeats three camera pairs. An [offline benchmark](../runs/console-v2/grasp-study-144LWNua/cache.py) reused the corresponding image features only when the pixels matched exactly. It recomputed the wrist adaptation, joint inputs, temporal reasoning and actions on every prediction. With three CPU threads, synthetic images and recorded joint readings, [median warm prediction time](../runs/console-v2/grasp-study-144LWNua/cache.log) dropped from 38.57 to 21.72 ms. The 23 ms scenario is an estimate for a faster loop.

In [two simulated center approaches](../runs/console-v2/grasp-study-144LWNua/verify_steady.log) the cached calculation ran alongside the original. All 95 plans matched exactly across actions, location estimates and grasp outputs on this Mac. The original calculation drove the simulation. The default console still runs the original code.

## Earlier home console experiment

The first [optional corrected mode](mt01-console-v2.md#optional-home-grasp-correction) used the same wrist grid as replay and a faster schedule. A [mock console run](../runs/console-v2/grasp-study-144LWNua/final-clock.log) with synthetic images, recorded positions and an emulated 3 ms encoder read averaged 28.77 Hz over 292 commands. The shortest interval was 33.39 ms. Predictions were 173.6 ms apart at the median. Warm prediction calls took 35.5 ms at the median under this intermittent workload. The earlier continuous benchmark underestimated that latency.

I replayed the measured command timing with the 23:01 camera receipt ages through the corrected adapter in SAPIEN. The [final timing trace](../runs/console-v2/grasp-study-144LWNua/final_verify.log) lifted four of five center placements. At (250, 2) the first close occurred at command 59 and the cube rose 50.24 mm. The (247, 2) trial never requested closure. An [earlier timing trace](../runs/console-v2/grasp-study-144LWNua/test_clock.log) lifted all five but reached −0.24 mm estimated clearance at (247, 2). The results are sensitive to small timing changes. These tests never used a physical arm or live cameras.

## Physical feedback at 23:35

The [two new runs](../runs/console-v2/home-ta-e9ru_n6p.jsonl) used the 110 mm wrist projection and the faster schedule. The operator placed the cube at the center, then in the upper left. Both runs started with the fingers only 19.78 mm above the modeled table. The comparison below excludes the first 25 commands so that this initial clearance cannot hide a high approach.

| Placement and run | Sends per second | Median time from fifth send to next joint reading | Lowest sent target | Lowest measured pose | Close commands |
|---|---:|---:|---:|---:|---:|
| [Center, 23:01](../runs/console-v2/approach-wKvlx884/earlier.json) | 21.63 | 38.50 ms | 13.95 mm | 7.85 mm | 0/292 |
| [Center, 23:35](../runs/console-v2/approach-wKvlx884/actual-1.json) | 29.29 | 1.21 ms | 55.25 mm | 51.00 mm | 0/266 |
| [Upper left, 23:35](../runs/console-v2/approach-wKvlx884/actual-2.json) | 29.30 | 1.20 ms | 26.17 mm | 24.37 mm | 0/1028 |

Heights are kinematic estimates from sent angles and measured encoders. All raw, limited and sent targets matched in both runs. The center approach was commanded to stay above the 29 mm cube. The upper-left approach got closer but the best forecast still placed closure at step 13 or later.

The first five center commands differed by at most 0.42° on any arm joint between runs. At command 6 the faster loop saw elbow and wrist angles of 80.7° and 72.3°, compared with 77.9° and 74.4° before. By command 10 the shoulder target was −91.0° instead of −84.7°. In a [controlled replay](../runs/console-v2/approach-wKvlx884/fork.csv), keeping the rendered images fixed and substituting the earlier second joint observation shifted this target from −90.8° to −82.6°. Toggling the wrist projection alone moved it by 0.05°. This isolates early sensitivity to joint feedback. The real RGB inputs were unavailable and the later effect of the wrist view remains uncertain.

With the recorded 23:35 center timing, [SAPIEN predicted a lift](../runs/console-v2/approach-wKvlx884/simulate.log) at the nominal center. At command 31 the simulated shoulder and elbow were already about 15° and 11° away from the real readings. This explains why simulation success alone was a poor guide to this hardware change. Delaying the reads in simulation also failed to produce a reliable pickup.

The corrected launcher now delegates the entire Lift loop to the TA controller, retaining the home projection and exact image-feature reuse. A [mock timing test](../runs/console-v2/approach-wKvlx884/mock-console.log) restored a 41.67 ms median interval from send to replan reading. The [four virtual comparisons](../runs/console-v2/approach-wKvlx884/recheck.log) using that timing did not close at either placement with either wrist view. The upper-left location was approximated as (296, 45) mm. Physical descent and grasp are unverified.

The updated log records the largest red region's normalized center and pixel area in the 192 × 144 front and wrist inputs alongside the model's estimates. Other red objects can produce a region. This is diagnostic only and stores no images.

## Limits and next step

- The [178 trials](../runs/console-v2/grasp-study-144LWNua/rollouts.csv) include exploratory variants. The average-rate 110 mm condition lifted at eight of eight central placements, including the five above, and one of four outer placements. These selected locations cannot establish a hardware success rate.
- A frame's logged age starts at receipt. Adding 33 ms of unmeasured delay reduced the five central successes to three under average-rate timing and reduced four to two under steady timing.
- Gaps in the results are estimated from measured and target angles after command 25. One successful average-rate trial at 100 mm targeted 3.58 mm below the table. With 110 mm and steady timing, the center trial had a minimum target gap of 0.22 mm and estimated actual gap of −0.04 mm. Neither provides meaningful clearance for physical calibration error.
- The log contains no RGB frames. The original center simulation reached a minimum gap of 32.94 mm compared with 7.85 mm on the real trajectory. This mismatch leaves the physical cause open. Camera placement, exposure delay and joint tracking can all affect the approach.

The next useful measurement is a synchronized wrist frame, joint reading and frame timestamp near approach. Compare the cube and finger positions in that image against a render at those same angles, then check sustained timing and clearance before considering a live change. Keep the top projection fixed for this comparison. The home remap depends on the fitted mount and does not transfer automatically to a TA robot.

## Reproduce from the project root

Read only the latest finished or stopped Lift operation in the saved session.

```sh
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-cnfjiv2r.jsonl
```

Select each physical attempt in the later session.

```sh
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-e9ru_n6p.jsonl --run-number 1
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-e9ru_n6p.jsonl --run-number 2
```

Compare all four schedules with both wrist views in SAPIEN using the local checkpoints and home calibration.

```sh
PYTHONPATH="$PWD/src:$PWD" scripts/h0/.venv/bin/python -m scripts.mt01_grasp_study \
  runs/console-v2/home-ta-cnfjiv2r.jsonl --simulate --plane-mm 110 --plan-ms 23
```

The default placement is `--xy 250 2`. Add `--extra-age-ms 33` to test an extra frame of delay. Omitting `--plan-ms` runs the first three schedules. The simulation changes virtual timestamps only and never connects to the robot or cameras. The logs and CSVs linked above are local experiment artifacts.
