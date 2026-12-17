# Lift and Stack ±2° and ±3° joint calibration evaluation

## Setup

The initial ±2° run used four trials per task. The follow-up used ten fresh
seeds per task at each of ±2° and ±3°. All runs used the default profile,
automatic grasp selection, and random scenes. Each of the right arm's five
position joints received a fixed offset sampled independently and uniformly
within the noise bound.

Run the batches from the repository root.

```sh
uv run --project final --locked python final/benchmark_joint_calibration/run_two_degree_trials.py
uv run --project final --locked python final/benchmark_joint_calibration/run_two_degree_extended_trials.py
uv run --project final --locked python final/benchmark_joint_calibration/run_three_degree_trials.py
```

## Replay in the viewer

```sh
uv run --project final --locked python final/app.py
```

Select **Simulator**, the task from the results table, **default** profile,
**Automatic** grasp, and **Random** scene. Enter the reported noise bound
for **Joint noise (±°)** and the trial's **Seed**, then select **Run simulation**. With noise enabled,
the seed reproduces both the joint offsets and the random scene. Leave the seed
blank to generate and display a new one. With **Reference** scene selected, the
seed controls the joint offsets while the reference scene stays fixed.

## Results

| Batch | Task | Seeds tested | Passes |
|---|---|---|---:|
| Initial ±2° | Lift | 1040–1043 | 4/4 |
| Initial ±2° | Stack | 1044–1047 | 3/4 |
| Follow-up ±2° | Lift | 1048–1057 | 9/10 |
| Follow-up ±2° | Stack | 1058–1067 | 7/10 |
| Follow-up ±3° | Lift | 1068–1077 | 10/10 |
| Follow-up ±3° | Stack | 1078–1087 | 4/10 |

Per-trial inputs and simulator logs are in [`two_degree_results.csv`](two_degree_results.csv), [`two_degree_extended_results.csv`](two_degree_extended_results.csv), [`three_degree_results.csv`](three_degree_results.csv). All 48 trials completed without simulator errors or timeouts.

## Failed configurations

Offsets are rounded to three decimals and listed in joint order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll. The viewer seed regenerates the full-precision values.

| Noise | Task | Viewer seed | Scene seed | Joint offsets (°) | Failure |
|---:|---|---:|---:|---|---|
| ±2° | Stack | 1047 | 978790308 | +0.967, -1.059, -0.146, -1.822, -0.791 | pregrasp motion did not settle |
| ±2° | Lift | 1051 | 179982036 | -1.408, -0.416, +1.833, -1.899, +0.731 | pregrasp motion did not settle |
| ±2° | Stack | 1059 | 3903861904 | +0.872, -0.172, -1.968, +0.420, -1.720 | Expected one red cube in right, found 0 |
| ±2° | Stack | 1061 | 1248874939 | +0.240, -0.551, -0.896, -1.692, -1.064 | pregrasp motion did not settle |
| ±2° | Stack | 1062 | 600543684 | -0.669, +1.607, +0.154, +1.427, -1.206 | Expected one green cube in right, found 0 |
| ±3° | Stack | 1079 | 733739749 | +0.693, +2.409, +2.911, +2.023, -2.427 | Wrist could not confirm green |
| ±3° | Stack | 1080 | 239963252 | -0.707, +2.110, -1.179, -2.786, -2.215 | pregrasp motion did not settle |
| ±3° | Stack | 1081 | 1395420313 | -2.045, +1.775, -1.690, -1.569, +1.340 | pregrasp motion did not settle |
| ±3° | Stack | 1083 | 4210232103 | +2.053, +0.468, -0.235, -2.561, +2.149 | Placement stalled |
| ±3° | Stack | 1085 | 4206251872 | -1.778, +2.434, +1.929, -1.223, -1.919 | Wrist could not confirm green |
| ±3° | Stack | 1087 | 4159832307 | -0.671, +1.483, +0.219, +2.908, +2.708 | Wrist could not confirm green |

### Seed 1047 replay

Two isolated headless SwiftShader reruns of seed 1047 failed at the same
pregrasp waypoint with a 1.8° wrist pitch error. The viewer log showed a
successful run with matching offsets on the reference Stack scene (seed 75).
The benchmark used Random scene seed 978790308. A headless run using the system
Vulkan driver stopped at camera capture.

## Recovery follow-up

Simulated Lift and Stack allow four task attempts in the same scene. When a
waypoint stalls, the arm can backtrack to the previous waypoint and retry at a
slower speed. The pregrasp and high placement waypoint accept 2.5° of tracking
error in simulation. The placement descent uses 1.5°. Between task attempts,
the arm opens the gripper, returns to its starting pose, and localizes the
cubes again. The next plan tries a different wrist orientation or approach
tilt first. If the front camera cannot fit a cube on a retry, a single color
contour can supply a starting estimate for wrist confirmation.

Wrist confirmation tries wider roll angles and additional camera distances.
Each viewpoint holds for 300 ms before the first image and can take two more
images 100 ms apart if the fit fails. Confirmation requires two accepted
wrist fits. The real robot uses a 300 ms wall-clock hold while continuing to
send its current joint targets.

Top-down pickup is also a backup for staging. For Stack, the planner can
skip up to two unreachable waypoints at the top of the placement descent,
lowering the starting waypoint by up to 14 mm.

During the recovery follow-up, previously failed seeds 1047, 1051, 1061,
1062, 1081, and 1087 passed. The passing controls 1040 and 1078 still passed.
Seeds 1080 and 1083 still stalled. Seed 1079 failed wrist confirmation with
an extended timeout, and seed 1085 exceeded the standard timeout.

Seed 1059 passed a separate replay after the lower placement waypoint was
added. The planner found two top-down pickups, but at the original first
placement waypoint both hit the +95° wrist-flex limit. The closer fit was
10.17° from the requested tilt, just above the 10° threshold. The lower
waypoint let the arm complete a top-down stack after relocalizing the red cube.
