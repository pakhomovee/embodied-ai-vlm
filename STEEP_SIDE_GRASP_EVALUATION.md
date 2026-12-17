# Steep side grasp with direct placement or regrasp

## Setup

Launch the app from the repository root.

```sh
uv run --project final python final/app.py
```

Select **Simulator**, **Steep side if needed** under **Grasp**, and **Random** under **Scene** to enter a seed. This option uses an overhead grasp when it can complete the transfer. It uses reachability to decide when a cube needs a side grasp.

## Policy

Side grasps are checked at 45°, 55°, and 65° from vertical, steepest first among the supported side-grasp angles. For each angle with a feasible pickup and lift, the controller first checks a direct placement through the release waypoint. For Sort, the angled release targets 15 mm of cube clearance above the table. For Stack, it targets the height of the base cube. Both use the measured minimum radii for angled descents.

If direct placement is out of reach, the controller looks for a middle-zone staging spot from which it can regrasp overhead and finish the transfer. It tries the next angle if neither route is feasible. The route is selected before closing the gripper.

## Results

| Simulator task | Seed | Score | Observed route |
| --- | ---: | --- | --- |
| Lift | 2 | Pass | Overhead lift |
| Sort | 0 | Pass | Direct placement after 45° side grasps for both cubes |
| Sort | 75 | Pass | Overhead transfers for both cubes |
| Stack | 4 | Pass | 45° side pickup, middle staging, and overhead regrasp |
| Stack | 9 | Pass | Direct placement after a 45° side grasp |

Planner checks covered direct placement, staging when direct placement was unavailable, and advancing to the next angle when neither route was feasible.
