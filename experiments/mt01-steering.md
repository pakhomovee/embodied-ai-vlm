# Why the home Lift approach missed · 16 December 2026

**The hand was already too far right in the sent targets.** In the [center run](../runs/console-v2/steering-MRgboTEa/original-2.json), the arm largely stopped steering left at 1.91 s. The modeled line between the fingers was 15.9 mm right of the cube. The last target in that five-command block was also 15.6 mm right. The later rightward movement followed a change in the policy targets.

These are retrospective estimates using the [stationary calibration](mt01-grasp-alignment.md#horizontal-calibration-on-16-december). The cube was assumed stationary. Each row compares the pose measured at the start of a prediction with the last target actually sent from it. Positive distances put the cube to the left of the hand. The target column does not predict the entire trajectory of a faster motor.

| Center run | Top red area, px | Wrist red area, px | Measured miss, mm | Target miss, mm | Lowest finger, mm |
|---|---:|---:|---:|---:|---:|
| 1.69 s · 41–45 | 135 | 1,024 | 19.1 | 14.3 | 51.0 |
| 1.91 s · 46–50 | 107 | 1,256 | 15.9 | 15.6 | 43.2 |
| 2.13 s · 51–55 | 17 | 1,229 | 16.2 | 15.0 | 44.9 |
| 2.77 s · 66–70 | 11 | 1,624 | 16.2 | 16.4 | 15.0 |
| 3.21 s · 76–80 | 7 | 2,147 | 16.2 | 17.4 | 9.2 |
| 4.29 s · 101–105 | 23 | 2,088 | 18.3 | 23.6 | 24.5 |

The top red region shrank sharply just after the steering slowed. That loss could hamper recovery. Tiny regions may be unrelated to the cube. The pan encoder barely changed on the descent, but even the 0.31° left correction requested at step 55 only reduced the modeled miss by 1.2 mm. With the [upper-left placement](../runs/console-v2/steering-MRgboTEa/original-1.json), the policy reversed earlier. The measured miss was 11.3 mm at step 56 and the step 60 target was 19.0 mm right. Neither run sent a close. The console sent the requested targets without additional clipping.

## Which camera changed steering?

I evaluated the frozen policy with two views rendered at the logged poses. In one view at a time I moved the virtual cube from 15 mm right to 15 mm left of the original location. I held the other view and the joint history fixed. The table gives the median absolute change in the **fifth pan target**, in degrees, across predictions starting at steps 11–31 and 46–76. I used the logged receipt ages plus 120 ms as a sensitivity test. Using receipt ages alone gave the same early ranking.

| Placement | Early top | Early wrist | Later top | Later wrist |
|---|---:|---:|---:|---:|
| [Middle](../runs/console-v2/steering-MRgboTEa/scores2.csv) | 1.08° | 0.03° | 0.62° | 0.40° |
| [Upper left](../runs/console-v2/steering-MRgboTEa/scores1.csv) | 0.34° | 0.05° | 0.98° | 1.23° |

Next I isolated camera appearance using eight stationary pairs at each of two placements. I held the arm state fixed at the saved encoder reading and placed the simulated cube at the phone’s measured location. Near the [middle](../runs/console-v2/steering-MRgboTEa/middle.json), the real and rendered top red centers agreed within 0.1 policy pixel by design. The new placement was 7.8 mm farther away than the old run and 0.4 mm farther right. The [far-right comparison](../runs/console-v2/steering-MRgboTEa/far.json) used the earlier validation position.

| Stationary center comparison | Pan at step 5 | Pan at step 30 |
|---|---:|---:|
| Both real | −0.28° | −3.38° |
| Rendered top only | −0.19° | −4.88° |
| Rendered wrist only | −0.26° | −3.98° |
| Both rendered | −0.18° | −5.27° |
| Training color transform on real top only | −0.31° | −4.71° |

Negative pan means left relative to the starting pose. **Only the first five targets are used.** The 30th target measures the direction of a forecast. The real top view influenced the longer forecast at both positions, with little immediate change at rest.

In a second comparison I kept the stationary top image fixed and supplied the center run's changing joint history and rendered wrist views. Over steps 11–31 the mean fifth pan change was −1.75° with the real top and −2.02° with the render. Replacing just the small area around the cube with that from the render gave −2.02°. Applying the training color transform to the real top gave −1.96°. This isolates sensitivity to the cube and its surroundings. The original moving-camera pixels were never recorded, so the specific cause of the live reversal remains uncertain. No image substitution runs in the console.

## Camera delivery

The Mac timestamps frames after FFmpeg returns a complete image. A [controlled pipe test](../runs/console-v2/steering-MRgboTEa/pipe_hash.log) sent 32 distinct synthetic frames per format at 30 Hz through the local converter. One output thread reduced median conversion and delivery time from 34.0 to 1.0 ms for the USB format and 34.3 to 1.2 ms for the iPhone format. All 64 frame hashes matched the original outputs. These timings exclude the cameras and drivers. [Stationary delivery](../runs/console-v2/steering-MRgboTEa/check_video.log) with that setting averaged 29.8 and 30.2 fps on the phone and wrist respectively.

Only the optional Mac `--ta --corrected` mode selects the single output thread. The policy, input colors, joint references, five-step execution, command timing, controller limits and Reset are unchanged by this investigation. The stationary comparison used camera streams and saved joint numbers only. No robot connection was opened and no camera images were saved.

## Did this fix the grasp?

There is no verified grasp improvement. [Original color](../runs/console-v2/steering-MRgboTEa/loop.log) and [top color adjustment](../runs/console-v2/steering-MRgboTEa/color.log) each ran at four virtual placements for up to 175 commands using the second run's timing and start. The delays below are added to logged frame ages. They bracket sensitivity to image timing. The 120 and 87 ms cases differ by one video frame. Neither is a measured exposure delay.

| Timing | Original color lifts | Adjusted top lifts |
|---|---:|---:|
| Recorded commands, receipt ages only | 0/4 | 1/4 |
| Recorded commands, 120 ms extra | 0/4 | 0/4 |
| Recorded commands, 87 ms extra | 0/4 | 0/4 |
| Simulated average 30 Hz, receipt ages only | 0/4 | 1/4 |

The only recorded-timing lift was upper left. The center miss persisted. The simulated center arm also tracked the cube differently from the real arm. With 120 ms extra delay it was only 1.7 mm right at its lowest early pass, but 30 mm beyond the cube and still 28.7 mm high. The simulation cannot establish a physical fix. I left color, timing and motor commands alone. A useful next test would compare the real and rendered top and wrist views at a stationary approach pose, where the model first stops steering left. The prior Reset communication issue remains unresolved.

## Reproduce the steering measurements offline

The [analysis](../scripts/mt01_grasp_alignment.py) uses the current pan calibration once for both old and new home logs. It ends before a close block or after five seconds. The older `--alignment` option still reports the calibration logged during that run. Local [render](../runs/console-v2/steering-MRgboTEa/scenes.py), [sensitivity](../runs/console-v2/steering-MRgboTEa/score.py) and [frame timing](../runs/console-v2/steering-MRgboTEa/pipe_hash.py) scripts document the comparisons.

```sh
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-_p1k3d58.jsonl --run-number 1 --steering
.venv/bin/python -m scripts.mt01_grasp_study runs/console-v2/home-ta-_p1k3d58.jsonl --run-number 2 --steering
```
