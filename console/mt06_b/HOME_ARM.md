# Home arm calibration in the TA console

Numerical examples below describe the initial settings. See the [settings guide](ARM_LIMITS.md) and [annotated settings](arm_limits.toml) for current behavior.

Use the repository checkout on the home Mac. The launcher depends on the local home calibration files, the home camera drivers and the Track 1 console. This is separate from the portable TA policy package.

## Fixed 0.5× iPhone on the home rig

Set the regular iPhone Camera feed to 0.5× with Center Stage off and secure the phone. For a camera change with the same arm, run the camera-only workflow from the repository root:

```bash
./console/mt06_b/calibrate_arm.sh --home --wide-front --bar-mm 96
```

The first screen captures the empty taped opening. If you already have a native 1280 × 720 empty photo from this exact lens setting and mount, add `--empty-front PATH`. Hold the full checkerboard in different parts of the frame, tilt around both axes, and press Space at each pose. The fit uses at least 16 views and checks held-out reprojection errors. Click the four inside tape corners in the displayed order, reading near/far and left/right from behind the arm base. Confirm the labels, then lay the printed grid flat over the opening with the two black end squares nearest the base and capture it. Q cancels.

Results and overlays are saved under `runs/home-position/wide-*`. After successful registration, the default home MT-06 launcher pairs the camera with the existing selected joint fit. An explicit `--home-fit` uses that fit’s own recorded camera. With no selected arm fit, the camera session is saved for reuse. To continue directly from the 0.5× camera stage through positioning and the supervised nine-view arm scan, add `--pipeline --ta-torque`. To start that scan later with the accepted board still in place, use `--pipeline --reuse-sheet SESSION --ta-torque`.

## Guided calibration for MT-06 Lift

From the repository root run:

```bash
./console/mt06_b/calibrate_arm.sh --home --pipeline --bar-mm 96 --ta-torque
```

Use the positioning assistant to accept the empty-square and sheet overlays. Read the encoders and save two stationary references, then select **Continue to scan**. The scan console opens for that registration. Select **Check readiness**, then **Run scan**. After the return, support the arm and select **Release torque**. The final-photo dialog opens after release verification. Disconnect motor power and clear the board before accepting the photo. The result dialog reports held-out error and the saved session directory.

A passing pipeline run selects its four fitted offsets for the local MT-06 Lift launcher, including the Round 30 console. The selection is stored in `runs/home-arm/active-fit.json`. An explicit `--home-fit` on the Python runner takes priority. A cancelled or failed pipeline leaves the last accepted selection in place. The fit measures wrist-camera projection with the installed home encoder profile and camera mount. It provides no measurement of fingertip height or grasp accuracy.

### Record a home Lift run

```bash
"./MT-06 Round 76 TA Console.command" --until-stopped --save
```

With a selected pipeline fit the launcher uses its measured iPhone projection. Clear the tape rails and crossbars for startup verification. The preview becomes available after registration stays stable for 0.55 seconds. Each Run writes a separate MP4 next to its JSONL log under `runs/console-v2`. The left panel shows the front input, and the right panel shows the rectified wrist view mapped into the policy camera frame. The footer gives the control step and elapsed time. The log records the video path and any dropped observations. Stop finalizes the clip.

## Collect the nine TA views at home

Use the repository checkout. Register the current home setup with the measured print scale and save two stable references. If the registration is still current, reuse it. Keep the arm supported, both cameras and the paper fixed and the whole arm path clear. Close the positioning assistant before the other commands. Run each step separately.

```bash
./console/mt06_b/calibrate_arm.sh --home --position --bar-mm 96
./console/mt06_b/calibrate_arm.sh --home --simulate --ta-scan --bar-mm 96
./console/mt06_b/calibrate_arm.sh --home --auto --ta-scan --bar-mm 96
```

The first command is read-only. The second uses ideal feedback offline. The third opens the home TA console. Use Check readiness, review the data, then Run scan only when the supported start, physical clearance and stop procedure have been verified. Esc stops new commands. Torque may remain on. Follow the normal supported release and final unobstructed board check below.

The nine-view test uses the portable TA waypoints, command speed, step limit and dwell time. The camera and encoder transforms, saved home start, short departure and return, physical travel and clearance checks, motor health monitoring and `[drive]` settings remain specific to home_right. The lab's 12° elbow departure from the lab home pose cannot be assumed feasible at the saved home pose. Reset is disabled. The option excludes `--fresh`, `--from-folded` and `--five-seconds`. Home mode without `--ta-scan` keeps the original twelve views.

For a single nine-view session, `--ta-torque` can optionally accompany `--auto --ta-scan`. Readiness displays all six existing RAM limits. Confirm that they match the intended setup before Run. This option never writes a torque limit or restores a previous session. Changes after readiness block engagement. Home `--ta-scan` logs the elbow probe and advances through each view on the command schedule, including when a joint lags or stays still. Each capture records the encoder reading and commanded pose. Repeated measured poses can leave too little variation for a calibration fit.

After the final board check, `joint_study.json` compares manual and earlier eight-pose offsets with fitted models evaluated on held-out views. The four leave-one-joint-fixed variants keep the named joint at its manual value. The fifth-angle variant assumes a rigid, known wrist mount. It cannot distinguish roll from a mount error. Check `front-roll/roll.json` separately. The study is diagnostic and does not change policy parameters. Home export still requires a passing full comparison.

To study an interrupted session with at least seven usable views, run the following offline from the project root. Replace SESSION with the actual directory name. Missing front photos prevent the independent roll check.

```bash
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m console.mt06_b.home_joint_study runs/home-arm/SESSION
```

## Right-only station

Use the home start and scan steps below once. After a successful comparison and final board check, export the station offline from the checkout. Use a new output filename and substitute your session directory.

```bash
./console/mt06_b/calibrate_arm.sh --home --session runs/home-arm/SESSION --export-station home.npz
```

The corrected home launcher accepts `--home-fit home.npz` instead of the comparison path below. It reads the validated angles and retains its existing home camera preprocessing. The portable adapter can use the station for single-arm Lift and Stack with raw home camera frames resized by the console. It expects the same iPhone crop, USB wrist and home encoder profile. Do not feed prewarped frames into that adapter. The local home launcher is Lift-only. Physical Sort requires two followers and is rejected with a home profile.

Automated home scans retain both camera frames for each optical pose. The station export runs the offline jaw-outline diagnostic in `front-roll/` and excludes excessive frame skew. To examine earlier position references without a completed fit, use `python -m console.mt06_b.roll_fit runs/home-position/SESSION`. That diagnostic uses the manual angles if no accepted fit exists. Legacy scans containing only wrist frames cannot establish roll. No roll candidate is applied to the policy.

## Load a validated home fit for MT-06 Lift

The home setup uses only `home_right`. From the repository root in the home console Python environment, supply the completed session's `comparison.json` explicitly. Replace the example path with the actual file.

```bash
FIT="runs/home-arm/SESSION/comparison.json"
PYTHONPATH=src:. python -m scripts.mt01_home_ta --check --corrected --mt06 --home-fit "$FIT"
PYTHONPATH=src:. python -m scripts.mt01_home_ta --run --corrected --mt06 --home-fit "$FIT"
```

The check requires a passing comparison against the same manual baseline and sufficient pose coverage. Partial diagnostics and failed comparisons are rejected. The loader replaces the first four aligned angles for policy input and target decoding. The fitted pan already includes table yaw. Roll, jaw, home image processing and physical Reset targets stay unchanged. Without an explicit `--home-fit`, MT-06 loads the selected pipeline fit when available and otherwise uses the original home calibration. The TA NPZ profile and its left-arm settings are separate.

## Read-only position assistant

```bash
./console/mt06_b/calibrate_arm.sh --position-limits
./console/mt06_b/calibrate_arm.sh --position --bar-mm 96
```

The first command checks the complete target window offline. The second opens the home camera and encoder panel. It has no motor commands, Reset or Run operation. Use the actual measured bar length if the print changes.

| Native channel | Accepted interval |
|---|---:|
| Pan | −16° through −6° |
| Lift | −56° through −48° |
| Elbow | 36° through 46° |
| Wrist flex | 87° through 91° |
| Roll | 0° through 18° |
| Jaw | 18% through 26% |

After sheet registration, **Aim** suggests a pose inside the window that leaves room around the predicted grid above the fingers. It uses the registered sheet, saved wrist lens and manual joint corrections. The table turns green anywhere in **Range**. Prioritize a clear view of all 54 inner corners over matching the aim exactly. The scan starts from your actual saved measurement and still requires a close match to it.

These are follower readings before joint corrections. Startup checks the home snapshot, the observed home roll travel, both paired and both standalone TA profiles, the TA degree limits, the home Lift workspace at the window corners and the supplied URDF with the modeled joint offsets. These checks cover saved ranges. They cannot establish actual lab calibration, mechanical clearance, wrist visibility or a collision-free trajectory. Live sensing uses the home_right camera and motor configuration only.

1. Close other camera and console windows. Keep the arm independently supported. Disconnect motor power for physical adjustments. With the phone, tape and base fixed, select **Empty square**, inspect the four inner tape edges and accept. In the zoomed iPhone view, line up the outer edges of the printed checker pattern with the orange frame. Leave the white margins outside it. Match the two black end squares nearest the base to the two dots. Follow the arrow and pause for the placement check. When the frame turns green, secure the sheet, clear your hands and select **Capture sheet**. This rechecks a fresh photo. Check the visible crosses before accepting. A partial iPhone grid needs the full width, at least six inner rows and the far margin.
2. Use **Read encoders** for a stationary reading when the follower is available. The reader verifies the home snapshot and stops on enabled torque. **Stop reading** closes the serial reader only. Torque off is not electrical isolation. Make adjustments with power disconnected and recheck once independently supported.
3. Cyan marks the predicted inner grid at the suggested aim. Yellow marks detected corners and green identifies the first one. Detection uses the printed pattern and handedness. A full grid and the saved lens give a camera pose independently of joint feedback. The comparison uses the existing home corrections and wrist mount. Check any discrepancy larger than 10 mm or 3°. Those values are diagnostic flags and never authorize motion.
4. Confirm support and select **Save reference**. Capture requires the joint window, one second within three ticks, fresh feeds, the accepted sheet registration and all 54 wrist corners with reprojection RMS below 2 px. Save twice without repositioning, then repeat after independently returning to the same window. Compare the raw camera shift with the change in vision-minus-kinematics residual. The latter accounts for different encoder readings between attempts.

The accepted iPhone registration fixes the sheet coordinates for every wrist measurement. When the arm hides too much of the grid, **Saved sheet · front unverified** means the assistant assumes the sheet stayed fixed and records no live shift. When the grid is visible, a P95 shift above 2 px still blocks capture. A hidden shift can bias the wrist result. Restart registration if the sheet, iPhone, tape or base moves.

To reopen an unchanged setup, run `./console/mt06_b/calibrate_arm.sh --position --reuse-sheet runs/home-position/SESSION` with the original scale. This creates a fresh session linked to the accepted board folder. Keep the original folder.

Each session in `runs/home-position/` contains the registration, profile margins, per-reference images, pose matrices and joint readings, plus `repeatability.json`. A saved reference is a measurement only. It does not update offsets or change the powered scan start.

## TA console scan from two position references

Use this home_right mode only for the same fixed setup. Close the positioning assistant. Keep the original registration and both reference folders. The launcher uses the newest accepted position registration. A successful explicit setup with `--auto --from-position SESSION` remembers that selection until a newer registration is accepted. Simulation never changes the selection. Missing references or failed checks stop the scan. Use `--fresh` for the original setup.

```bash
./console/mt06_b/calibrate_arm.sh --simulate
```

This replays the saved images and checks the planned path with ideal feedback. It cannot verify tracking under load or physical clearance. The [bench notes](../../wiki/home_arm_params.md) record failed upward elbow tracking and a drop after torque release. Keep powered scanning paused until tracking under load and independent mechanical support throughout the sweep have been verified. Keep everyone outside the reach of the arm and the cutoff accessible. Never hand-support powered motion.

To open the TA console without starting movement, use

```bash
./console/mt06_b/calibrate_arm.sh --auto
```

1. **Check readiness** reads the live sensors. Reset is disabled. Start torque off with the arm independently supported. The live readings must be inside the position assistant window and within 0.5° per joint and 0.5 percentage points at the jaw of reference 02. If the rig moved, register again. If the arm moved, repeat the positioning assistant and save two new references.
2. Both references must agree within 0.3 native units, 2 mm translation and 1° rotation. Each wrist check requires 54 corners, RMS below 2 px and agreement with the manual model within 10 mm and 4°. The position assistant still flags rotation above 3° for review. The live translation residual must remain within 3 mm of the saved residual. At readiness and again before motion, the console tracks individual corners against the accepted overhead photo. Partial coverage is fine when at least 12 reliable matches span three or more rows and columns. A 95th percentile shift above 2 px or insufficient matches blocks the scan. Failed camera checks save both frames and the reason in `failed-check-*/` under the scan session. The final unobstructed check still requires all 54 corners.
3. **Run scan** is a separate powered operation requiring confirmation and a fresh readiness check within 60 seconds. It rechecks the pose, engages at the live reading and probes upward elbow tracking before 12 captures. The scan repeats the start and includes a 0°, −10°, +10°, 0° roll sequence. The jaw stays fixed. A successful scan returns to its measured start with torque on.
4. Esc stops new commands. Torque can remain on after a stop, fault or window close. No automatic recovery runs. Only use **Release torque** with independent mechanical support in place and everyone clear. Verify release and disconnect motor power. Close the console and follow the final unobstructed iPhone check. Inspect the overlays and comparison in the printed session folder. No offsets are applied.

### TA runtime torque limits

For saved-position scans, `--auto --ta-torque` keeps each motor's existing RAM `Torque_Limit` and can be combined with `--five-seconds`. The console displays the six raw limits during readiness and confirmation, checks them again before engagement and monitors them during the scan. A changed limit stops the attempt. The standard local scan still caps each motor at 100. Both modes retain the local speed limit and tracking stops.

The supplied TA console sets the gripper's separate `Max_Torque_Limit` to 1000. This option verifies that setting without writing EEPROM. It does not impose 1000 on the elbow or restore earlier RAM settings. A previous local limit can persist after torque release. The [bench notes](../../experiments/mt01-console-v2.md#home-test-settings-carried-into-the-ta-session) document values of both 100 and 1000. A raw limit is not a measurement of output torque. Review the actual readings before considering powered motion. The unresolved elbow tracking issue still applies.

### Timed diagnostic

The saved-position option `--auto --five-seconds` limits new scan commands to five seconds from the beginning of engagement. The console requires readiness and a separate confirmation. The existing tracking, health and stop checks can end the attempt earlier. A transaction already in progress may finish. Torque can remain on indefinitely. This is a command timer, not thermal protection. There is no automatic return, release or calibration fit. The printed TA JSONL file records `calibration_tracking` samples in joint order with the previous command, encoder reading, signed error and lag duration. A timer completion records `timed_scan_limit`. Check for `operation_error` if it stops earlier. Keep powered testing paused until the known elbow fault has been resolved.

## Separate automatic scan

```bash
./console/mt06_b/calibrate_arm.sh --simulate --fresh
./console/mt06_b/calibrate_arm.sh --auto --fresh --bar-mm 96
```

The first command rehearses the automatic targets with ideal encoder feedback and projects checker corners. It opens no devices. The second takes the front references and opens the TA console. **Reset** and **Run scan** are separate powered operations with confirmation prompts. The original launcher without flags still guides manual, torque-off captures.

## Checking the folded arm

Leave the arm resting with torque off. Close the other camera previews and console first. If the iPhone, base, tape and sheet have stayed fixed, reuse the saved reference by replacing SESSION with the actual directory name.

```bash
./console/mt06_b/calibrate_arm.sh --rest runs/home-arm/SESSION
```

This runs the TA console's read-only check. It cannot reset, release or move the arm. It saves fresh images and encoder readings in a new `rest-*/` directory. When the overhead view confirms the board and wrist corners match, it reports the table-plane error for the existing manual offsets. If the board is obscured or shifted, inspect the saved images before drawing conclusions. A single pose cannot separate the individual joint offsets.

In the updated GUI, **Check readiness** outside the scan start also saves a resting observation. This leaves **Run scan** disabled. Reset still requires a supported starting pose within the checked workspace.

## Before motion

The [home bench history](../../wiki/home_arm_params.md) records failed upward elbow tracking and a drop on torque loss. Leave powered scanning paused until tracking under load and independent mechanical support throughout the sweep have been verified. A simulated path does not detect obstacles, support interference, cable snags or real tracking faults. Keep the physical cutoff accessible and everyone outside the reach of the arm. Never hand-support a powered scan.

1. With motor power disconnected and the base fixed, remove the cube and paper. Follow the terminal prompts for the uncovered tape and then the secured checkerboard. Use 96 only for the measured home sheet. Inspect both overlays. Keep the board and phone fixed.
2. The scan requires one mechanically supported start, with the wrist camera seeing the grid. The native home_right readings in order are pan −4°, lift −78°, elbow +78°, wrist flex +63°, roll 0°, jaw 22%. Tolerances are ±3°, 2°, 1.3°, 2°, 5° and 4 percentage points, respectively. The scan can start directly here with torque off or after a calibration Reset. Check readiness verifies modeled jaw clearance, stability, torque state, camera freshness, wrist matches and the saved calibration. Never attempt to catch a drop by hand.
3. Use **Check readiness** with both feeds live and follower feedback available. If the measured pose differs from the scan start, this read-only check previews Reset eligibility. **Reset** keeps the jaw fixed (18–26%), checks the whole approach under both angle models and starts with a short upward elbow movement. It rejects folded poses, insufficient clearance and readings outside the Lift workspace before any motor writes. After successful Reset the arm holds with torque on. Stay clear and use **Check readiness** again, then **Run scan**. Do not release between Reset and the scan. A stopped powered Reset cannot resume. Correct support or setup issues with motor power disconnected.
4. **Run scan** rechecks the start, sets temporary RAM limits, holds the measured pose and checks a small upward elbow move before continuing. Twelve views include a 0°, −12°, +12°, 0° roll comparison and a repeat of the first pose. The gripper command stays fixed. A successful scan returns to its measured start. There is no automatic return on a fault.
5. **Esc** or **Emergency stop** blocks further commands. A transaction already in progress may complete. Torque can remain on after completion, a fault, Stop or closing the window. **Reset stop** clears the latch without resuming the sweep. Only use **Release torque** once independent mechanical support is in place and everyone is clear. Verify release and disconnect motor power. Temporary speed and torque limits can persist until power cycling.
6. Close the console after successful release. With power disconnected clear the board from view obstruction, then follow the terminal prompt for the final iPhone check. Results are in the printed `runs/home-arm/ta-*/` directory. Inspect the wrist overlays. At least nine usable views are required. The report compares manual and estimated optical corrections with leave-one-out validation. No offsets are applied.
