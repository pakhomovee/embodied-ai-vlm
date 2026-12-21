# MT-01 home Lift · 23:46 and 23:47 on 15 December 2026

The [steering follow-up](mt01-steering.md) compares the actual commands and motion with the new pan calibration. It also tests the two cameras independently.

The [two runs](../runs/console-v2/home-ta-_p1k3d58.jsonl) used the restored TA wait, the 110 mm wrist projection and cached image features. The center approach reached the cube's height again. The operator saw the open fingers move to the right of the cube without touching it. The recorded joint angles and red regions agree with that observation.

| Placement | Commands | Rate | Lowest finger after step 25 | Lowest target after step 25 | Earliest close in a 30-step plan |
|---|---:|---:|---:|---:|---:|
| [Upper left](../runs/console-v2/grasp-geometry-ExZYidWp/result-1.json) | 326 | 23.19 Hz | 20.6 mm | 25.8 mm | 16 |
| [Middle](../runs/console-v2/grasp-geometry-ExZYidWp/result-2.json) | 465 | 23.24 Hz | 8.7 mm | 9.1 mm | 11 |

Only the first five steps of each prediction are executed. All 791 sent targets agreed with the raw and limited targets. After opening, the commanded opening was 46% and the measured opening was about 45.5% in both runs. No close command went out. The [previous center approach](mt01-grasp-study.md#physical-feedback-at-2335) stayed at least 51 mm above the table.

## What the camera measurements show

The [offline calculation](../scripts/mt01_grasp_alignment.py) assumes a stationary red 29 mm cube. It uses the early front view before the hand blocks the cube. It separately estimates the cube center from each large wrist region, undoing the wrist remap and interpolating the joint readings at frame receipt. The lateral error is the distance perpendicular to the line between the two modeled fingertip centers. Positive values mean the cube is to the left of the hand.

| Center run | Front red area | Wrist red area | Cube to left from initial front | Cube to left from wrist |
|---|---:|---:|---:|---:|
| Step 71, 2.99 s | 8 px | 1,992 px | 9.2 mm | 19.0 mm |
| Step 76, 3.21 s | 7 px | 2,147 px | 9.2 mm | 16.5 mm |
| Step 81, 3.42 s | 7 px | 2,354 px | 9.1 mm | 15.6 mm |
| Step 86, 3.64 s | 9 px | 2,374 px | 9.1 mm | 15.1 mm |

The early front region covered about 135 pixels in the 192 × 144 policy input. The tiny patches during the low pass could be unrelated red details. The wrist measurement stayed large. The camera estimates agree on the side of the miss, with uncertain magnitude. The median wrist estimate placed the cube 8.0 mm farther left than the front estimate in the middle run and 10.8 mm farther left in the upper-left run. This discrepancy can include camera calibration, joint reference, occlusion, cube orientation and exposure delay. It does not uniquely identify a pan correction.

## Separating visibility from alignment

I rendered synthetic views at the recorded poses and frame ages. The two virtual views used the observed difference between their inferred cube locations, approximated as 4 mm in depth and 9 mm laterally. The table shows the strongest close score in the first five actions of the plan starting at command 66. Positive scores request closure.

| [Center replay](../runs/console-v2/grasp-geometry-ExZYidWp/pose2.csv) | Recorded pose | Virtual hand about 7.5 mm farther left |
|---|---:|---:|
| Render both views | −0.53 | +0.40 |
| Hide cube in front frames with fewer than 25 logged red pixels | −0.29 | +0.48 |
| Keep the original synthetic front image while changing hand pose and wrist view | −0.53 | +0.22 |

This tests decisions at fixed histories. It cannot establish that the cube would be held or lifted. The actual score for this plan was −1.47. The synthetic and real views can differ. The [upper-left replay](../runs/console-v2/grasp-geometry-ExZYidWp/pose1.csv) never requested closure during the approach across the tested lateral changes. Both fingertips were below the top of the cube in just one usable wrist observation there.

## Separate Reset issue

An earlier Reset reported no acknowledgment for motor 2 while enabling torque. A subsequent Reset reported success, but the first run started at 96.13° elbow and 66.02° wrist bend in console units. The second started at 88.31° and 71.56°. The [TA controller](../guidance/track1_robot_console/scripts/robot_console.py) allows a stalled Reset to finish within a wider home tolerance. The log does not establish why the first pose differed. Its lowest modeled starting clearance was −0.35 mm, within calibration uncertainty of table contact. A final Reset finished, with no later encoder snapshot in the log.

The 15 December analysis used saved logs only. The stationary follow-up below checks the reference and communication at rest. The cause of the earlier Reset error remains open.

## Reproduce the estimates offline

```sh
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-_p1k3d58.jsonl --run-number 1 --alignment
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-_p1k3d58.jsonl --run-number 2 --alignment
```

The estimates use the original sensor log and current home calibration files. The [tests](../tests/test_mt01_grasp_study.py) include known simulated cube displacements and missing observations. The [pose comparison](../runs/console-v2/grasp-geometry-ExZYidWp/pose_scan.py) and CSV evidence are local experiment artifacts.

## Horizontal calibration on 16 December

The two cameras now agree to within 1 mm sideways at all three stationary cube positions. **This measures agreement between the camera estimates. The policy still missed the grasp in simulation.**

With the arm supported, [ten stationary reads](../runs/console-v2/horizontal-WJaqjbBZ/enc-1.json) returned identical positions and torque off on all six motors, including motor 2. Motor power was switched off after the first camera reading. The arm stayed in one pose. Only the cube moved. No motor writes were made and no camera images were saved.

### Measurements

The [numeric record](records/mt01-home-horizontal.json) contains the median center of the largest red region in each view for 53 usable pairs. One initial wrist frame had no red region. The iPhone view uses the plane halfway up the 29 mm cube. The wrist estimate uses the rectified camera and projected cube silhouette. Table coordinates measure depth away from the chair and distance to the left in mm.

| Placement | Right gap | Phone depth, left | Wrist minus phone, left before | Left after | Depth after |
|---|---:|---:|---:|---:|---:|
| [First](../runs/console-v2/horizontal-WJaqjbBZ/station-1.json) | ~67 | 248.0, +0.2 | +6.32 | −0.34 | +2.36 |
| [Right](../runs/console-v2/horizontal-WJaqjbBZ/station-2.json) | ~27 | 249.0, −37.7 | +6.14 | −0.59 | +3.05 |
| [Farther away, held out](../runs/console-v2/horizontal-WJaqjbBZ/station-3.json) | unmeasured | 283.1, −39.8 | +7.29 | −0.73 | +5.84 |

The right inside tape edge is at −81 mm. Adding the measured gap and half the cube width puts the first two centers at +0.5 and −39.5 mm. The phone agrees within 1.9 mm. The last placement checks agreement at a new depth. There is no independent ruler value for it. The remaining depth difference is unresolved.

The [offline fit](../scripts/mt01_horizontal_fit.py) minimizes squared lateral differences to both the ruler and phone at the first two positions, weighting them equally. It keeps the wrist mount fixed. The [result](../runs/console-v2/horizontal-WJaqjbBZ/fit-report.json) is +1.973°, rounded to +2° in the [home configuration](../configs/mt01_home_wrist.json). A single stationary arm pose cannot distinguish an error in the base orientation from an error in the wrist mount or joint reference.

```sh
.venv/bin/python -m scripts.mt01_horizontal_fit
```

### What changes in the console

Only the home `--ta --corrected` adapter uses +8.341° total pan. Standard `--ta` stays at +6.341°. The adapter adds the offset before inference and subtracts it from each decoded target. A policy requesting the same relative motion therefore sends the same physical target. The shelf projection, wrist projection, checkpoint, gripper decoder, timing and Reset are unchanged.

[Recalculating the two previous runs](../runs/console-v2/horizontal-WJaqjbBZ/archive.json) reduced the median sideways difference between views from 10.8 to 1.7 mm for upper left and from 8.0 to 0.8 mm for middle. At step 76 the corrected front and wrist estimates place the cube 16.2 and 16.5 mm left of the hand. This is a new estimate of the original miss. The arm did not repeat the motion.

### Did the policy respond?

With the same recorded joint histories and synthetic images, [changing the pan reference](../runs/console-v2/horizontal-WJaqjbBZ/fixed.log) changed the center pan targets by at most 0.185° over the first 115 commands. The strongest close score in commands 46–115 went from −0.534 to −0.519. A separate [top-view experiment](../runs/console-v2/horizontal-WJaqjbBZ/top.log) kept the original angles and rotated the rendered view around the base. It moved the apparent center cube 7.2 mm left and changed the score to −0.528. The threshold is zero.

The [paired SAPIEN trials](../runs/console-v2/horizontal-WJaqjbBZ/paired.log) used the same simulated starting pose, recorded center timing, frame ages, 110 mm wrist projection and 225-command budget. Each profile was tested at (261, −15), (248, 0), (283, −40) and (316, 33) mm. Neither profile issued a close. The [top-view-only alternative](../runs/console-v2/horizontal-WJaqjbBZ/alternative.log) also produced zero closes and was left out of the console. These simulated trajectories diverge from the physical ones, particularly in height. Physical grasp and clearance remain unverified.
