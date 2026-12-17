# Angled grasp staging and regrasp

## Setup

The SO-101 can fold its lower arm into its shoulder when lowering a cube held at an angle close to the base. To measure the limit, the Sort simulator ran angled descents on both arms at bearings of ±35° from the table's forward axis. The sweep sampled horizontal base-to-cube radii from 0.14 to 0.34 m in 10 mm steps. Each descent used the closed gripper without a cube and required the joints to settle within 1.5° at each waypoint. Full task trials then exercised the loaded gripper with camera-based tracking.

## Measured range

| Angle from vertical | First settled radius, right | First settled radius, left | Staging minimum |
| --- | ---: | ---: | ---: |
| 45° | 0.21 m | 0.20 m | 0.22 m |
| 55° | 0.24 m | 0.22 m | 0.25 m |
| 65° | 0.26 m | 0.24 m | 0.27 m |

All sampled radii from these thresholds through 0.34 m settled in the unloaded sweep. The practical outer limit for staging is where the same arm can still complete a top-down pickup. The planner checks this for each candidate using the calibrated arm and the expected cube orientation.

The controller samples the middle zone and leaves 28 mm to its edges and 55 mm to other visible cubes. It checks the entire angled descent and the top-down transfer before picking. Where possible, it chooses a spot that is still reachable from above after 10 mm of outward slip. The arm opens at a planned cube clearance of 15 mm above the table, retreats, and confirms the staged cube with a fresh wrist scan before regrasping.

## Reproduce

Launch the app from the repository root.

```sh
uv run --project final python final/app.py
```

In the simulator, run Sort with seed 0 and Automatic grasp, then run seed 75 with Side grasp and each right-zone color. For Stack, run seeds 4 and 9 with Automatic grasp. A successful recovery logs a middle staging position, an angled approach, and a 0° approach before final placement.

## Task results

| Task | Grasp | Seeds | Simulator score |
| --- | --- | --- | --- |
| Sort | Automatic | 0–4 and 75 with red on right, plus 3 with green on right | 7/7 pass |
| Sort | Side | 75, both color assignments | 2/2 pass |
| Stack | Automatic | 4, 9, 75 | 3/3 pass |
| Lift | Side | 2 | Pass |

Stack seeds 4 and 9 recovered with a 55° grasp, a 0.254 m staging radius, and a top-down regrasp. Seed 75 used the direct top-down path. The forced-side Sort reference runs recovered on both arms.

In Sort seed 3, the right arm found a staging spot on the retry after the left arm cleared the other cube. The simulator passed both color assignments even though the front camera missed the final right-zone confirmation. These trials used the simulator only.
