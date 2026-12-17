# Sort ten-run evaluation

Run on 2026-12-17 with the policy in `final/`, default calibration, automatic grasp selection, and red assigned to the right zone. Sort used randomized seeds 0–9. Each trial ran in a fresh process with the preview disabled and a four-minute timeout.

The macOS terminal could not reach the Metal shader compiler. This run used Chrome’s bundled SwiftShader CPU Vulkan driver with a local compatibility shim for SAPIEN’s macOS portability-extension request. The policy still consumed rendered front and wrist images.

Lift smoke test, seed 2: **Pass** in 7.0 s. Simulator reported success. [Lift log](/private/tmp/final-sort-ten-5akfxpgo/lift-2.log)

**0 passed out of 5 completed trials** (5/10 recorded).

| Seed | Outcome | Seconds | Detail | Log |
| --- | --- | ---: | --- | --- |
| 0 | Error | 11.2 | RuntimeError: Placement stalled. waypoint 2 error [ 1.1 -2.4 -5.4  0.3  0.5] deg, tip [0.27  0.497 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-0.log) |
| 1 | Error | 10.8 | RuntimeError: Placement stalled. waypoint 2 error [ 1.  -2.4 -5.4  0.3  0.4] deg, tip [0.27  0.498 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-1.log) |
| 2 | Error | 10.9 | RuntimeError: Placement stalled. waypoint 2 error [ 1.2 -2.5 -5.4  0.6  0.5] deg, tip [0.269 0.497 0.097] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-2.log) |
| 3 | Error | 9.4 | RuntimeError: Placement stalled. waypoint 5 error [ 1.2  0.1 -1.9 -0.   0.7] deg, tip [0.266 0.497 0.033] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-3.log) |
| 4 | Error | 10.8 | RuntimeError: Placement stalled. waypoint 1 error [ 0.4  0.4 -0.5  1.9  1. ] deg, tip [0.254 0.49  0.077] m | [Log](/private/tmp/final-sort-ten-5akfxpgo/sort-4.log) |

## Rerun after the placement fix

A seed 0 replay recorded contact between the left arm's lower arm and shoulder links during the placement stall. The first fix released over the zone center at carry height. [Contact replay log](/private/tmp/final-sort-fix-7d7ifzos/sort-0.log)

Run from the repository root with the same local SwiftShader setup.

```sh
uv run --locked --project final python /private/tmp/final_sort_fix_eval.py
uv run --locked --project final python /private/tmp/final_sort_fix_reference.py
```

**9 of 10 Sort trials passed with zero placement stalls.** In seed 3, the front camera could not localize red in the middle zone on either attempt. The simulator scored green as placed and red as unplaced.

| Seed | Outcome | Stable ticks (120 required) | Log |
| --- | --- | ---: | --- |
| 0 | Pass | 344 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-0.log) |
| 1 | Pass | 347 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-1.log) |
| 2 | Pass | 355 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-2.log) |
| 3 | Fail | 0 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-3.log) |
| 4 | Pass | 350 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-4.log) |
| 5 | Pass | 354 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-5.log) |
| 6 | Pass | 358 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-6.log) |
| 7 | Pass | 344 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-7.log) |
| 8 | Pass | 679 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-8.log) |
| 9 | Pass | 346 | [Log](/private/tmp/final-sort-fix-ly8tpb4b/sort-9.log) |

The Lift reference (seed 2), Stack reference (seed 75), and both Sort mappings (seed 75) passed. In several passing Sort trials the front-camera check could not confirm a cube that the simulator scored as placed. [Reference logs](/private/tmp/final-sort-fix-9t60tuga)

## Shallow descent before release

Sort targets the zone center and lowers up to 15 mm in two 7.5 mm steps. The planner uses the longest feasible descent. If a step fails to settle, the arm returns to the last settled pose before opening the jaw. A failed recovery stops the motion routine. Stack uses its existing descent onto the base cube.

The simulator records the cube bottom height when the jaw starts opening and the minimum distance from the cube's footprint to the zone boundary over the remaining physics ticks. Release measurements include cubes the simulator still registered as grasped when the jaw started opening.

Reproduce from the repository root. The local harness uses the terminal renderer setup and compares against the carry-height policy from commit `1b2f8e2`.

```sh
git show 1b2f8e2:final/tasks.py > /private/tmp/sort_carry_height_baseline.py
uv run --locked --project final python /private/tmp/evaluate_sort_descent.py
```

| Policy and mapping (seeds 0–9) | Passed | Recorded releases | Median bottom height | Minimum zone margin |
| --- | ---: | ---: | ---: | ---: |
| Carry-height release, red right | 9/10 | 18 | 72.9 mm | 45.4 mm |
| Shallow descent, red right | 9/10 | 18 | 59.6 mm | 42.1 mm |
| Shallow descent, green right | 9/10 | 18 | 59.6 mm | 42.1 mm |

Median release height fell by 13.3 mm in the matched red-right runs. All tracked releases stayed inside their assigned zones in both versions. All 18 descent recoveries succeeded. In seed 3 the front camera could not locate the cube assigned to the right arm in either mapping. Both Sort reference mappings (seed 75), Lift (seed 2), and Stack (seed 75) passed.

[Shallow descent logs](/var/folders/4q/n0_fq7p9423fl72mrq4yt_tr0000gn/T/sort-descent-dyfpppoo) · [Carry-height baseline logs](/var/folders/4q/n0_fq7p9423fl72mrq4yt_tr0000gn/T/sort-descent-i2gk_rql) · [Lift and Stack logs](/var/folders/4q/n0_fq7p9423fl72mrq4yt_tr0000gn/T/sort-descent-regression-6w82z0vc)

Seed 3 passed for both color mappings after the [localization fix](SORT_SEED3_LOCALIZATION.md).
