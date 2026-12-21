# Why the five-action Lift diverged at home

16 December 2026 · Offline tests of the existing MT-01 model and home wrist adapter

**The calibrated home start reproduced the failure in simulation.** With synchronized 30 Hz inputs, the policy closed and lifted at five of five placements from the course start. At the same placements from the home start, it never requested a close in the first 135 commands. Changing only the simulated starting pan recovered five close attempts and four lifts.

## What the first observation contains

The [TA Reset](../guidance/track1_robot_console/scripts/robot_console.py#L439-L456) targets the [course angles](../guidance/track1_robot_console/scripts/robot_console.py#L83) in the console's coordinates. The [home adapter](../scripts/mt01_home_ta.py) adds the fitted offsets to readings before inference and subtracts them from the outgoing targets. In the recorded trials, Reset skipped that conversion. A successful Reset therefore gave the policy a different starting pose from the one it saw in simulation.

| Angles in degrees | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll |
|---|---:|---:|---:|---:|---:|
| Course Reset target | 8.16 | −89.46 | 88.48 | 71.62 | 7.98 |
| [00:33 home reading](../runs/console-v2/home-ta-2vnshj9x.jsonl) | 7.60 | −89.32 | 88.40 | 71.65 | 8.04 |
| First home policy input after correction | 15.95 | −93.62 | 83.30 | 70.85 | 8.04 |
| First simulated policy input after course Reset and settling | 8.74 | −92.21 | 85.23 | 68.83 | 7.87 |

The model repeats the first observation to fill its history. Later it uses four pairs of images and arm readings spaced five commands apart. Its [state encoder](../runs/iphone-sample/calibrated/mt01/modeling_so101.py#L95-L97) scales consecutive differences by a fixed factor of six, with no elapsed time input. Those four measurements span 0.50 seconds at 30 Hz and a median of 0.644 seconds in the recorded five-action run.

## Paired simulation results

The [30 trials](records/mt01-sim-gap-starts.csv) used the same five cube centers as the [chunk study](mt01-chunk-study.md), 29 mm cube, five-step execution, checkpoint, wrist adapter, current home camera geometry, angle conversion and 135-command budget. Each comparison within a column changes the simulated starting configuration. The simulator settles before the first observation. Success requires opposing finger contacts and 50 mm of clearance under the cube.

| Simulated starting configuration | Synchronized 30 Hz | Recorded read, send and frame receipt times |
|---|---:|---:|
| Home estimate from the first hardware reading | 0/5 | 0/5 |
| Home estimate with only pan initialized at the course value | 4/5 | 2/5 |
| Full course initialization | 5/5 | 3/5 |

At the 00:33 cube position, the predictions beginning at commands 41, 46 and 51 placed the first close at slots **12 → 6 → 2** from the course start at 30 Hz. Slot 2 ran. With the home start they placed it at **12 → 9 → 27**. Each time the next prediction replaced the plan before the closing step. With recorded timing and the home start, these slots were **11 → 9 → 28**.

The [start tests](../runs/console-v2/sim-gap-OktEf3Z2/start.py) and [control runs](../runs/console-v2/sim-gap-OktEf3Z2/pose_control.py) distinguish a different physical start from different reported angles. Leaving the simulated home pose fixed and removing either the pan correction or all corrections failed at the same cube position under both clocks. Initializing directly at the previously settled course pose succeeded at 30 Hz and missed with recorded timing. That sensitivity limits how precisely the live result can be predicted. The nominal course angles before settling place one modeled fingertip 4.3 mm below the table. The nominal target has no verified physical clearance on this arm.

## Calibrated Reset in the home runner

[Watch both failures from the original home starts](../runs/console-v2/start-alignment-9u4thyJY/MT-01-home-start-failures.mp4).
The latest 21-action run appears first. The five-action run begins at 00:13.5.
Each simulation starts from the first recorded arm reading with the fitted offsets,
estimated cube position and recorded timing. The policy sees rendered images and
generates all 135 commands. Both command sequences matched the earlier simulated
failures exactly. The video plays at half speed.

The [home TA runner](../scripts/mt01_home_ta.py) now targets the settled course
pose with 1.5° less wrist flex to increase modeled gripper clearance at the shoulder.
The idle display, Reset and first observation use the same calibration.

| Target | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll | Jaw opening |
|---|---:|---:|---:|---:|---:|---:|
| Policy | 8.72° | −92.23° | 85.21° | 67.30° | 7.87° | 22.37% |
| Home console with `--corrected` | 0.38° | −87.93° | 90.31° | 68.10° | 7.87° | 22.37% |
| Home console without `--corrected` | 2.38° | −87.93° | 90.31° | 68.10° | 7.87° | 22.37% |

The direct return from both failed runs' end poses led to simulated table contact.
The staged return gave a minimum modeled fingertip height of 8.9 mm across
[17 simulated resets](../runs/console-v2/start-alignment-9u4thyJY/fitted.json)
with no jaw contact with the table. In all eight cases with modeled gripper-to-shoulder
contact, [the separation trace](../runs/console-v2/start-alignment-9u4thyJY/shoulder.json)
showed contact already present before Reset in the old folded pose. It cleared
within 0.47 seconds of simulated motion. Physical clearance remains unverified.

The [continuous Reset and rollout tests](../runs/console-v2/start-alignment-9u4thyJY/after.json)
kept the same simulated arm in the scene and allowed 450 ms to settle after Reset.
With five actions per prediction, the new start produced **3/5 lifts with recorded timing**
and **5/5 at 30 Hz**, up from 0/5 for each. The 00:33 placement succeeded under
both clocks. The 21-action run still missed at its recorded placement under both
clocks. These are simulation results with the original policy.

## What the rendered images miss

The [observation comparison](records/mt01-sim-gap-observations.csv) uses the recorded joint and close histories with simulated camera images. It assumes a stationary cube at the initial estimate. The logs contain red-region statistics and model scores, with no original image frames. Commands are numbered from one.

- At command 51 of the five-action run, the largest red patch in the top view had **5 real pixels versus 140 rendered pixels** at model resolution. It had been 134 versus 140 at command 41. The wrist still showed a large red patch. The real pan target for command 55 was 7.17° versus 5.72° with the rendered inputs. A smaller pan would steer farther left here.
- In the [21-action run](../runs/console-v2/home-ta-70t5d3hr.jsonl), the very first plan ended at 14.10° pan with the real images and 12.54° with rendered images at the same state. At command 106, the real model postponed closing to slot 10. The rendered inputs also requested opening first, then closing at slot 4. Adding 120 ms of simulated wrist delay moved that to slot 9. This delay was a sensitivity test. Actual exposure latency is unknown.
- When [replaying the same recorded motor targets](../runs/console-v2/sim-gap-OktEf3Z2/motor.py), pan tracking differed by 0.14° RMS over the first 41 commands of the five-action run and 0.17° in the 21-action run. The five-action elbow difference was larger at 1.51° RMS. The discrepancies in commanded steering already appear upstream of motor tracking.

The five-action result does not generalize directly to 21 actions. At the 21-action run's estimated position and recorded timing, both course and home starts missed. The [interrupted close](mt01-chunk-study.md#why-the-first-close-reversed) is a separate effect.

**Reading the data.** In the start CSV, `real`, `pan` and `full` correspond to the three table rows in order. All rows are simulations. The observation CSV compares hardware (`hw`) against [fixed-state image replay](../runs/console-v2/sim-gap-OktEf3Z2/matched.py) and [prediction](../runs/console-v2/sim-gap-OktEf3Z2/predict.py). The `endpan` columns give the last pan target in the executed part of each plan. The `close` columns give the first positive slot anywhere in the 30-step forecast, with −1 for none. Red pixel counts describe the largest region detected in each view. Small regions may be unrelated to the cube.
