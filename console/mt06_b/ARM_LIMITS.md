# SO-101 settings guide

Edit [arm_limits.toml](arm_limits.toml). The comments alongside each setting explain the units, comparison and affected operation. Restart the process after editing. The home tools load one immutable set at startup. The portable TA calibration loads the file shipped beside its own `calibrate.py`, so rebuild or update that copy when deploying changes.

## Check an edit offline

From the repository root, run these commands with the home environment installed.

```bash
scripts/h0/.venv/bin/python console/mt06_b/arm_limits.py
./console/mt06_b/calibrate_arm.sh --position-limits
./console/mt06_b/calibrate_arm.sh --simulate --fresh
```

The first command validates format version 1, names, number types, vector lengths, ranges and several relationships between settings. Missing or unknown fields fail loading. Warnings describe possible interactions and do not change the settings. The second checks the position window against the home and four TA travel profiles. The third rehearses the original start and twelve optical captures with ideal feedback. Omit `--fresh` to rehearse from a saved position. None of these commands opens hardware. Simulation cannot verify motor response, support, temperature or physical clearance.

New home position, manual arm and automatic scan sessions record the loaded values in `arm_limits.json`. This is a record for comparing runs. Editing that JSON has no effect on a future run. The scan log and motor readback are still needed to see the actual retained torque limits.

## Which setting applies?

| Section | What it controls |
|---|---|
| `drive` | Raw velocity and runtime torque register requests, voltage and temperature bands, and the bench gripper recheck. |
| `scan` | Home interpolation, loop frequency, lag and abort thresholds, capture dwell, feedback age and deadlines. Applies to the calibration controller's own trajectory. |
| `start` | Original start window, agreement with saved readings, readiness expiry, torque engagement and stationary drift. |
| `workspace` | Joint ranges, modeled fingertip volume, jaw clearance and path sampling. A valid endpoint alone does not establish a valid path. |
| `folded` | Special initial departure stages from a folded arm. Includes endpoint margins, passive motion, permissible drop and bridge tolerances. |
| `position` | Range for a new registration, preview timing, how steady the arm must be, synchronization and repeatability of two references. |
| `wrist` | Full-grid reprojection, agreement with forward kinematics, change since registration, and partial corner matching during fitting. |
| `front` | Print scale, tape and sheet alignment, camera pose plausibility, held-out error, preview feedback and comparison against a registered image. |
| `fit` | Home optical solve, required pose diversity, outlier weighting, conditioning, convergence and manual frame timing. |
| `ta_scan` | Portable and home `--ta-scan` nine-view trajectory, tracking and settling, minimum usable samples and registration consistency. |
| `lift` | Local Lift policy scheduling, encoder tracking, camera timing, proposal checks and controller deadlines. |
| `bench` | Local pulse, supported hold, trial, pause and joint-specific Reset thresholds. |
| `console` | Local wrappers around the course console. Includes camera timeouts, policy rate, course start, Reset and stall detection. |

## Reading the numbers

Six-channel arrays run in order from shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll to gripper. The five angles use native degrees. Jaw error is in percentage points. A tick is an encoder count. These values apply to measured or commanded joint coordinates, independently of the fitted angular corrections. Raw register values and controller speeds use different units.

**Position versus restart.** `position.center ± position.tolerance` describes where a new reference can be taken. The Aim overlay suggests one pose within that window. Once saved, `start.saved_native` compares the live reading with the second saved reference. Readiness also checks for changes before Run. Moving the registration window does not increase the allowed drift after saving. The 3° review warning and 4° wrist check compare camera and kinematic orientation, independently of joint error.

**Speed.** Each update limits the largest requested change to the smallest of remaining distance, `max_step_deg`, and `speed_deg_s × elapsed seconds`. Other moving joints share that interpolation fraction. With 10°/s at 30 Hz, a regular update requests at most about 0.333°. The 10° step cap is never reached within the current 0.20 s gap limit. Measured speed can be lower. The home scanner separately requests raw velocity 400. Legacy Lift and bench tools use 50, the value expected by their reviewed trial. A lower existing nonzero velocity blocks scanner engagement.

**Torque and telemetry.** Local mode requests raw torque limit 100. With `--ta-torque` the scanner preserves the six verified runtime limits, which can differ between sessions. The gripper maximum is a separate register. The home scan logs voltage and temperature violations under `scan_health.outside_limits` and continues on those readings alone. It still checks reported faults and torque state. Bench checks enforce the health bands. A command deadline or stop can leave torque enabled.

**Tracking.** Errors are measured against the most recent command. Advancement requires every error below `advance_native`. The timer runs per joint above `lag_native`. Error above `abort_native` stops immediately. At the current three equal thresholds of 5, exactly 5 pauses advancement without starting the lag timer. Above 5 the immediate stop wins. Changing `stall_s` alone therefore has no effect in this profile.

**Capture.** Once the command reaches its target, `settle_native` bounds remaining error, `still_native` limits movement during the dwell, and `capture_delay_s` excludes early images. A stationary elbow can pass a 1.5° probe under the current 4° settling tolerance. A captured frame alone cannot establish that the elbow moved. Compare measured angles and the optical fit across views.

## Scope

The settings file covers the local controllers and our portable calibration code. Launching the supplied TA application directly retains its own defaults. The firmware, driver register definitions, measured travel endpoints, camera intrinsics, fitted corrections, waypoint lists, trained policy bounds and fixed one-off test contracts remain separate. For example, the dedicated elbow bench test independently checks a reviewed lead of 8 ticks, torque 100 and velocity 50. A syntactically valid edit can still be rejected by that test or by path and hardware checks.
