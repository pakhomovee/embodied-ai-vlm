# TA follower and wrist calibration

**Select `setup=ta` to simulate the paired TA followers.** The profile changes the simulator's reset targets, jaw geometry and response, and both wrist cameras. The previous `track1` profile stays the default so old runs remain reproducible. The home runner, home calibration, real robot console, front camera, archived demonstrations and MT-06 release are unchanged by this work.

[Configuration](../../configs/setup/ta.yaml) · [Measured results](../../experiments/records/ta-simulation.json) · [Landmarks](../../experiments/records/ta-wrist-landmarks.csv) · [Local comparison gallery](../../runs/console-v2/ta-twin/wrist-comparison.html) · [Original audit](sim-real-audit.md)

## Run it

From the repository root in the project environment, use the same override for `lift_env`, `lift_hold_env`, `stack_env` and `sort_env`. The two independent wrist views are both present in Sort. Lift and Stack take the right wrist and front image as before.

```python
from so101.config import compose_run
from so101.simulator.sort_env import SortEnv

env = SortEnv(compose_run("sort_env", ["setup=ta"]))
try:
    observation, info = env.reset(seed=9000000)
    print(observation["state"], list(observation["images"]))
finally:
    env.close()
```

The following commands use the local Python environment. The last three need the original TA LeRobot archive, DuckDB and FFmpeg. Physics requires a working SAPIEN renderer. The last command also requires the pinned MT-06 files in `runs/mt06/42c43b25` and the policy dependencies.

```sh
export PYTHONPATH="$PWD/src:$PWD:$PWD/tests"
scripts/h0/.venv/bin/python -m unittest test_ta_calibration
scripts/h0/.venv/bin/python -m scripts.render_lift --output runs/ta-lift setup=ta
scripts/h0/.venv/bin/python -m scripts.verify_ta_sim
scripts/h0/.venv/bin/python -m scripts.verify_ta_sim --physics
scripts/h0/.venv/bin/python -m scripts.verify_ta_sim --policy
```

[Verification](../../scripts/verify_ta_sim.py) writes `runs/console-v2/ta-twin/results.json` by default. [Physics verification](../../scripts/ta_sim_physics.py) also regenerates the local gallery. The policy option includes physics. Pass `--output experiments/records/ta-simulation.json` to regenerate the published measurements. The gallery holds cropped TA frames locally. It shows static projections with independently spawned simulator objects, so compare the fingers and disregard the background.

## 1. Units and reset

I checked all **67,343 recorded time steps across 250 episodes**, including both followers in each Sort row. The encoder spans inferred from the recorded state channels reproduce every float32 observation exactly and match the [paired TA calibration files](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints). The standalone left calibration has different ranges.

| Follower | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll | Jaw |
|---|---:|---:|---:|---:|---:|---:|
| Right span in ticks | 2588 | 2392 | 2238 | 2394 | 3833 | 1829 |
| Left span in ticks | 2573 | 2382 | 2202 | 2380 | 3867 | 1773 |

Use [demo_degrees](../../src/so101/actuator/ta.py) once on raw TA state arrays. The five angle channels use `normalized × span × 360 / (200 × 4095)`. The sixth stays in percentage points. Six columns default to the right follower. Twelve columns are left then right. Recorded actions have a different quantization grid. Interpreting a normalized target with the receiver's span is an assumption. The policy and the simulator already exchange degrees and jaw percentages. Do not convert their outputs again.

The profile converts the historical rounded first-frame means. Before settling, each group's mean absolute error across the first five axes is below 0.004° against the archive mean. This checks unit conversion. The reset targets come from the archive itself, so this comparison is in-sample.

| Group | Corrected targets in degrees, pan through roll | Legacy settled error | TA settled error |
|---|---|---:|---:|
| Lift right | 9.28, −94.06, 87.04, 75.37, 13.44 | 3.27° | 2.42° |
| Stack right | 3.57, −98.70, 90.85, 75.10, 6.60 | 2.22° | 2.00° |
| Sort left | −4.91, −97.95, 88.74, 73.95, −3.71 | 1.89° | 1.40° |
| Sort right | 10.04, −91.92, 88.50, 73.99, 6.07 | 2.56° | 2.25° |

**Reset still has a physical discrepancy.** Both profiles report nonzero gripper housing to shoulder contact impulses after settling in all four cases. For instance, calibrated Lift settles at 10.36, −96.62, 83.14, 71.03, 13.20°. The contact stays enabled. A single pose also misses the spread of real starts. The encoder grid cannot establish absolute mechanical zero or mounting alignment.

## 2. Camera and aperture fit

The [wrist transform](../../src/so101/simulator/wrist.py) turns the URDF camera half a turn around gripper Z. The virtual center stays at (0, +38.3, −68) mm with a 50° vertical pinhole field. Each side has its own corrective rotation vector in optical right, down and forward axes. The renderer and [geometric labels](../../src/so101/data/supervision.py) use the same transforms. At reset, all calibrated camera-to-world matrices agree with forward kinematics to within 0.000001 per matrix entry.

| Follower | Optical rotation vector in degrees | Degrees per jaw point | Reachable jaw readings | Near blur σ at 480p |
|---|---|---:|---:|---:|
| Right | −1.511, 2.150, −3.262 | 1.608 | 18.40–86.81% | 6.625 px |
| Left | −5.546, 2.404, −2.241 | 1.559 | 14.27–84.84% | 7.25 px |

I fitted the right aim and jaw zero on 15 Lift frames from episodes 0, 2, 5 and 7. I used 13 left Sort frames from episodes 0, 1, 2, 4, 5 and 6 for the left aim. The left lower stop uses the median first reading of the non-test Sort episodes. A 12-step least-squares fit projects the distal mesh corners at the recorded jaw reading. The upper inner corner maximizes horizontal position toward the gap minus image row. Each fit uses a shared approximate fixed finger point per side and separate moving points. The yaw, pitch and roll components form a single rotation vector. The absolute camera translation, distortion and jaw zero cannot all be inferred from these landmarks.

For the blur estimate I fitted a softened step at the stationary finger edge, excluding low-contrast or complex patches. The median of 10 right and 9 left fit patches sets the near blur. Held-out edge estimates range from 6.75 to 7.88 px by group. The renderer uses internal depth below 65 mm and a feathered margin. Only RGB reaches the policy. This is an optical approximation. The simulated fingers are still brighter than in many TA frames, and lighting, background, lens distortion, frame timing and distant focus remain uncalibrated.

### Held-out reprojection error

Lift and Sort reserve episode numbers with remainder 3 when divided by 5. All Stack episodes were excluded from the camera, jaw-offset and damping fits. The original audit had already examined archive-wide statistics. For the image check I marked 56 visible pairs in separate recordings, dropping three left views whose edges were obscured or indistinct. Error is root mean squared Euclidean distance across both corners at native 640 × 480. The old projections can fall outside the image. No clipping precedes scoring.

| View | Test frames | Original track1 | Nominal MT-06 | New camera with old jaw | New camera and jaw |
|---|---:|---:|---:|---:|---:|
| Lift right | 18 | 391.4 px | 186.1 px | 171.2 px | **7.6 px** |
| Stack right | 18 | 378.6 px | 187.4 px | 172.3 px | **7.1 px** |
| Sort left | 13 | 347.8 px | 151.3 px | 135.2 px | **9.6 px** |
| Sort right | 7 | 294.5 px | 200.6 px | 186.6 px | **8.4 px** |

The nominal MT-06 column uses its [unrandomized training transform](../../scripts/mt06_wrist.py). The visible fingertip errors after calibration equal about 2–3 pixels at the policy resolution. Manual corners, especially blurred moving tips, are approximate. These frames emphasize the part of jaw travel where both corners are visible. The test does not establish accuracy on fully open jaws, the projected cube or the whole wrist image.

## 3. Gripper dynamics and contact

The [drive](../../src/so101/actuator/joints.py) and [scene builder](../../src/so101/simulator/station.py) use one affine travel map for initialization, target and readback. The encoder spans extend past the URDF's −10° to +100° interval. The simulator saturates at the mechanical limits. For example, the unmodified decoder can request 17% on the right, and the simulated drive applies 18.40%. The left follower can reach 17%. These are fitted limits, with some real readings beyond them. The mirrored carrier and fixed finger use separate hulls. Three local convex hulls follow the moving pad, recessed shaft and pivot.

### Response to recorded commands

Each isolated SAPIEN jaw starts at its measured position with zero velocity. Each recorded request runs for eight 240 Hz ticks, scored against the next 30 Hz reading. Opening covers up to eight frames before and twelve from the first request above 30%. Closing starts up to four frames before the first request below 35% after reaching 39%, ending as the measured jaw crosses 35%. This focuses on early travel. Contact is possible even in these windows. Episodes without a qualifying event are excluded from that column.

A grid search over 12 damping values minimized the equally weighted mean of opening and closing errors on non-test Lift right and Sort left. Damping changes from 0.08 to **0.42**, keeping stiffness 3 and force limit 0.35. This effective response includes recording lag. It does not identify a physical motor constant. The policy clock, chunk size and decoder stay unchanged.

| Held-out group | Opening / closing episodes | Opening MAE, old → new | Closing MAE, old → new |
|---|---:|---:|---:|
| Lift right | 10 / 9 | 2.79 → **0.50** | 4.15 → **0.51** |
| Stack right | 99 / 99 | 2.44 → **0.52** | 4.10 → **0.54** |
| Sort left | 20 / 11 | 3.02 → **0.76** | 4.49 → **0.90** |
| Sort right | 20 / 20 | 2.99 → **0.81** | 7.09 → **1.15** |

Errors are percentage points of reported travel. Multiple frames in an episode are correlated. These windows measure response to recorded requests with the jaw base fixed. They do not measure free-object slip or full-arm tracking.

### Contact with a 30 mm cube

The test fixes a 30 mm box in gripper coordinates at X = 7.3 mm, Y = 0 and sweeps Z from −105 to −75 mm. It closes from 46% for 1.5 s toward 20.5% right or 1.7% left. At Z = −90 mm the simulated reading changes from **22.81% to 32.76% right**, and **22.80% to 29.09% left**. Across the depth sweep the new readings span 31.67–35.25% and 27.96–31.66%. Empty closure reaches 20.60% and 14.34% after the same time.

For comparison I kept every fifth held-out TA frame with six requests at or below 21% and more than 5% red on the right or green on the left. Median readings were 31.16% for Lift, 31.16% for Stack, 27.69% for Sort left and 30.62% for Sort right. The ten held-out Lift final rows had a median of 31.25%. A color patch can coexist with a missed grasp. Actual contact depth, object orientation and force are unknown. The fixture still reads high at −90 mm and cannot verify holding strength.

## 4. Frozen policy check

The [pinned MT-06 release](../../scripts/mt06_course_policy.py) passed SHA-256 checks before and after the runs. I used its ensemble, history, five-action plans and binary decoder, with simulator observations and per-tick jaw feedback. This is a local evaluation at nominal gains with seed 9000000, using the course task termination rules. There is no teacher, recovery routine or extra hold step.

| Task | Result | Steps | Close requests | Steps with a simulated grasp |
|---|---|---:|---:|---:|
| Lift | Success | 63 | 17 | 10 |
| Stack | Timeout | 390 | 56 | 39 |
| Sort, left / right | Timeout | 360 | 243 / 79 | 0 / 55 |

A grasp counts the task's contact flag at the end of a control step. The right drive saturated the requested jaw opening on 1, 3 and 4 steps respectively. Sort left never saturated. A single seed per task checks compatibility and exposes failures. It provides no success-rate estimate or physical pickup guarantee. The next geometry to investigate is the folded housing-to-shoulder contact. The next camera check needs independent object landmarks at multiple wrist depths.
