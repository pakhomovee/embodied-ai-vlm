# SO-101 checkerboard calibration at the TA station

Numerical examples below describe the initial settings. See the [settings guide](ARM_LIMITS.md) and [annotated settings](arm_limits.toml) for current behavior.

## One station for Lift, Stack and Sort

Use the paired TA followers in **Sort** for calibration, even if the first evaluation task is Lift. Register and scan each arm separately in degree mode. One complete nine-view sweep per arm is sufficient when both pass validation. An independent repeat is optional. Keep the bases, physical camera mounts, front view, encoder profiles and device assignments fixed across tasks. Changing one of these invalidates the station.

From the extracted `mt06_b` directory, activate the TA console's Python environment and run:

```bash
./calibrate_arm.sh --ta --pipeline
```

The visual workflow asks for the measured print scale and the station's camera paths and follower IDs. It shows the captured tape, checkerboard and wrist images for approval. Complete the right Sort scan first and close the stock scan console after its completed return and supported release. Repeat for the left arm. Each invocation has its own output directory under `SO101_CALIB_DIR` (default `runs/ta-arm`). After both fits and the shared registration pass, the launcher prints a ready-to-copy evaluation command for `dummy_eval.py`, the exported `station.npz` and the same devices in degree mode. Use that command for Lift, Stack or Sort on that station.

From the extracted `mt06_b` directory run these steps in order. Follow the prompts and the guided scan instructions below. Finish the right scan and close the console before preparing the left square.

```bash
export SO101_PYTHON="$(command -v python)"
export SO101_CALIB_DIR="$PWD/runs/ta-arm"
./calibrate_arm.sh --ta --position --task sort --side right
./calibrate_arm.sh --ta --auto --task sort --side right
./calibrate_arm.sh --ta --position --task sort --side left
./calibrate_arm.sh --ta --auto --task sort --side left
./calibrate_arm.sh --ta --export-station station.npz
```

Already have two passing guided Sort scans with `validated-run.txt`? Use only the export command in the same session directory. Export requires matching device assignments and checks that projected tape landmarks agree to within `front.shift_px` across the two registrations. It writes one new file. A mismatch warrants checking the tape registration and whether the camera moved.

Inspect `aligned.png`, both `wrist_preview.png` images and the `front-roll` diagnostics in the scan directories. With the robot stopped, remove the sheet, prepare the task and launch the stock console.

```bash
unset SO101_SCAN SO101_SQUARE SO101_SQUARE_REFERENCE SO101_CHECKER_MM SO101_ARM_BOARD SO101_ARM_TASK
SO101_ALIGNMENT="$PWD/station.npz" python ../robot_console/scripts/robot_console.py dummy_eval.py --normalized
```

Select any task, check the device paths and follower IDs, and check readiness before Run. Verify the printed offset rows. For Lift, set `MT06_LIFT_PROFILE` to the actual right follower JSON if its ranges differ from the paired TA reference. The console omits the scale callback for Lift.

The v3 profile stores one fitted arm model per physical side. Sort supplies the common base and optical priors. Those priors remain assumptions, especially for the base and wrist roll. The two front maps project the same measured camera to the single-arm and dual-arm reference views. At inference the destination wrist model follows the selected task at the corrected joint pose. Source projection uses the raw readings and measured camera model. Lift and Stack take the right row only. Sort takes left then right. Each task retains its console starting pose.

### Wrist roll experiment

`front-roll/roll.json` reports absolute roll candidates, excluded frames, edge matching costs and any multi-view estimate. Green and orange dots show the projected fixed and moving finger edges. The fit searches ±15° in 0.5° steps and allows a small common image translation. It needs both fingers visible enough, distinct edges, at least three usable frames spanning 8° of encoder roll, and a candidate spread of at most 4°. These are experimental quality checks. Occlusion, jaw opening, camera and base error can bias the answer. Roll stays diagnostic. The TA policy keeps its previous B roll correction and the home policy keeps zero. The optical model still uses its original roll and mount together.

## Guided TA arm and wrist scan

Use the lab Python 3.12 environment with the TA console dependencies, Tk and LeRobot. Extract `mt06_b/` beside `robot_console/` or pass `--console /path/to/robot_console.py` to both commands. Run both from the same directory. To select a Python executable set `SO101_PYTHON`.

```bash
./calibrate_arm.sh --ta --position
./calibrate_arm.sh --ta --auto
```

The default is Lift, right arm. For Stack add `--task stack` to both commands. For Sort add `--task sort --side right` or `--task sort --side left` to both. Sort requires both arms. Use the task starting pose from the lab console. Do not use the home positioning window.

1. Obtain recording permission and verify the starting pose with the TA. Position prompts for the printed scale, camera paths, serial paths and saved follower IDs. It runs two headless readiness checks through the console. Inspect the printed image paths for the uncovered square and then the checkerboard as described below. Keep the station fixed. The default session directory is `runs/ta-arm/`.
2. Auto opens the stock GUI with the saved devices. Select the same task and keep Normalized unchecked. Check readiness and inspect the new overlays. Only after verifying physical clearance and the stop procedure with the TA, use **Run policy**. The nine-view scan has only been tested offline. Esc stops new commands and torque can remain on.
3. Repeat readiness and Run for independent verification before closing the GUI. On exit the launcher fits the first complete scan and uses the second complete scan if available. An interrupted sweep without a completed return is excluded. Review `wrist_fit.json` and the validation results below. The fit estimates four joint corrections, wrist mount and focal length. No calibration is applied automatically.

The full home checkout supports `--home --position` and `--home --auto` with its separate home equipment and checks. The extracted TA bundle supports TA mode only.

The TA launcher runs the stock console in degree mode with the calibration policy. It never uses the home scanner's voltage, temperature or tracking checks. The calibration policy reduces each step as the requested position gets ahead of measured feedback. With the supplied settings it waits at 3° of lead and resumes when the arm catches up. The time budget continues during a wait. A continuous blocked wait over 2.5 seconds, excessive tracking error, insufficient modeled clearance or a timing failure still stops the sweep.

For a stop raised by the scan controller, check `scan_stop.json` in the printed calibration folder for the previous target, readings, error, stage and saved view count. Console-level failures are recorded separately by the console. Completed scans include the number of reduced or held updates in `scan_complete.json`. Saved pose folders survive an interruption. Only a completed return qualifies for automatic fitting.

## Optional task-specific export (v2)

Use the same working directory and `SO101_CALIB_DIR` throughout. For Sort, calibrate both followers at the same station. Keep the same device IDs, ports and camera paths. Scan one arm at a time. Leave the other at the Sort starting pose. After the right scan, close the console and confirm with the TA that it is safe to remove the board. Start the left registration with the left square uncovered. Move the board to that square when prompted. Keep the front camera fixed.

```bash
./calibrate_arm.sh --ta --position --task sort --side right
./calibrate_arm.sh --ta --auto --task sort --side right
./calibrate_arm.sh --ta --position --task sort --side left
./calibrate_arm.sh --ta --auto --task sort --side left
./calibrate_arm.sh --ta --export sort.npz --task sort
```

Export combines the latest passing run for each current registration. It uses the right scan for the shared front view. Inspect both wrist previews and the front preview. For earlier scans without a validated-run marker use the explicit paths in section 4. For Lift or Stack, run the two right-arm steps for that task and export with `./calibrate_arm.sh --ta --export lift.npz --task lift` or `./calibrate_arm.sh --ta --export stack.npz --task stack`. Each export requires a new output path.

For Sort evaluation, after clearing the workspace and scan flags as in section 5, run

```bash
SO101_ALIGNMENT="$PWD/sort.npz" python ../robot_console/scripts/robot_console.py dummy_eval.py --normalized
```

Select Sort, verify the same follower IDs and cameras, and check readiness. Confirm both printed offset rows before running. The TA console sends left then right, regardless of scan order. The single-arm tasks accept only their own right-arm profile.

## Stationary front camera only

Run one command from this directory. Use Python 3.11+ with NumPy and OpenCV, plus FFmpeg for the home iPhone. Set `SO101_PYTHON` to select a Python executable. Close other camera previews and leave the console closed.

```bash
# Home, using the sheet whose 100 mm bar measured 96 mm
./calibrate.sh --setup home --bar-mm 96

# TA, after verifying the front camera device and obtaining recording permission
./calibrate.sh --setup ta --device /dev/video4
```

For TA Sort add `--task sort --side right` or `--task sort --side left`. Enter the measured bar length for the actual print when prompted.

1. Keep the arm, base, camera and crop fixed. Clear the taped square. Press Enter and accept with `y` only if cyan lines follow the four inner tape edges.
2. Center the uncut checkerboard over the square with its long axis pointing away from the base. Put the short edge with black squares at both ends nearest the base. Leave the far white margin visible.
3. Press Enter. Check the red corner crosses and cyan tape overlay. Accept with `y` or press Enter to retry.
4. Choose `y` to repeat after sliding the sheet a few millimetres. Compare the projected corner shift to the first fit. Press Enter at the repeat prompt to finish, or type `q` at any prompt to quit.

The launcher estimates camera pose with fixed intrinsics. It saves images and results under `runs/stationary/` in the current directory unless overridden by `--out` or `SO101_CALIB_DIR`. Each accepted folder contains `home_calibration.json` with the comparison to the manual pose or `calibration.json` for TA. It leaves settings unchanged. Stop here for camera-only work.

## Separate TA console workflow

Use [calibrate.py](calibrate.py) for calibration and [dummy_eval.py](dummy_eval.py) for MT-06 evaluation. Select each as a policy in the unchanged TA v2 console. Neither writes motor calibration.

**Motion has only been tested in simulation.** Confirm recording permission, physical clearance and the stop procedure with the TA. The smallest modeled clearance was about 11 mm at the Sort left arm's starting pose. Actual clearance is unknown. Keep clear during motion. Press **Esc** for unexpected motion or tracking problems. Torque may remain on. Ask the TA before recovery.

## Prepare the sheet

Print the supplied [SO101-Checkerboard-A4.pdf](target.pdf) on flat A4 paper, preferably at actual size. Keep the white margins. The pattern has 10 × 7 squares and 9 × 6 inner corners. Measure the printed **100 mm bar** between its end ticks with a physical ruler. Use this length in millimetres, even when the printer scaled the page. For example, a 97.5 mm bar means each nominal 22 mm square measures 21.45 mm.

Uniform scaling is assumed. Check that the printed grid is about 2.20 times the measured bar length along its long axis and 1.54 times across. Reprint if these disagree or if the bar is outside 80–107 mm. Do not enter the size of one cell.

Use the lab's Python 3.12 environment with the [console and policy dependencies](README.md). Run the commands from `mt06_b/` with the TA v2 console in `../robot_console/`. Adjust the console path if needed. Keep the terminal visible for folder names.

## 1. Capture the uncovered square

Only the active square needs tape. Remove the sheet and objects. Keep the front camera fixed, including orientation, zoom, resolution and crop, from now through evaluation. Keep the robot bases fixed too.

```bash
unset SO101_SCAN SO101_SQUARE SO101_SQUARE_REFERENCE SO101_CHECKER_MM SO101_RIGHT_BOARD_MM
export SO101_CALIB_DIR="$HOME/ta-calibration"
SO101_SQUARE=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized
```

Select the task, cameras, serial ports and actual saved follower IDs. Leave **Normalized** unchecked. Verify the starting pose with the TA. Click **Check readiness only**. Inspect `square.png` in the printed folder. The four cyan segments should join the inside corners of the right square. The right arm should appear on the left in the front feed. Close the console.

This image anchors the standard 164 mm deep × 166 mm wide opening to the station. The program retains the original front frame. Short interruptions of the tape are fine if enough of each inside edge is visible. The other two zones may be missing.

## 2. Cover the square and check the cameras

With the robot stopped, center the **printed grid** over the same square. The long dimension runs away from the robot bases. The short edge with black squares at both ends faces the bases. The paper extends past the square and may hide all the tape. Leave the far white margin visible. Secure the sheet flat without obstructing movement.

Replace `BEFORE_FOLDER` with the path printed in step 1 and `97.5` with your ruler measurement. Keep these settings for the scan.

```bash
export SO101_SQUARE_REFERENCE="BEFORE_FOLDER"
export SO101_CHECKER_MM=97.5
python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized
```

Use the same task and devices. Click **Check readiness only** and check both overlays in the new folder.

- In `overlay.png`, red crosses should line up with visible checker intersections. Show the entire width and at least the six farthest inner rows. The gripper can obscure some near rows.
- In `square_overlay.png`, cyan should run down the tape centers on the uncovered image.

The software uses the checker to project the earlier tape image onto the table plane. It fits all four inside edges, then estimates the sheet's position and angle relative to the square. See `checker_fit` in `calibration.json` for the offset, yaw, scale and errors. Reposition the sheet if the estimated offset exceeds 20 mm on either axis. If the camera moved, **repeat both captures**. Camera movement between images can look like sheet movement.

For front-only alignment, use this second folder as `FRONT_FOLDER` in step 4. No motion is needed.

## 3. Optional supervised wrist scan

Close the console. Leave the sheet and camera fixed. Check clearances and cable routing with the TA. Relaunch with the same terminal settings.

```bash
SO101_SCAN=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized
```

1. Select the same task and devices. Check readiness and inspect the overlays before **Run policy**.
2. The active arm lifts, visits nine views and returns to the measured start target. The jaw target stays fixed. Wait until the console finishes.
3. Repeat Check readiness and Run policy for an independent scan. Use the two Run folders containing `pose-01` through `pose-09`.
4. For Sort left, repeat from step 1 with `SO101_SQUARE=left`, the left square and `SO101_SCAN=left`. Sort requires both followers. Lift and Stack use the right arm.

```bash
python calibrate.py compare RUN_FOLDER REPEAT_FOLDER
python calibrate.py fit-wrist RUN_FOLDER --verify REPEAT_FOLDER
```

The scan saved the ruler measurement. Omit `--verify REPEAT_FOLDER` if only one scan is available. The wrist sees a partial repeating grid. The software uses the measured joints and reference camera geometry to identify visible corners by position and checker polarity. Large mount changes can make corner identities ambiguous. Inspect the previews and keep the original settings if the fit fails.

The fit needs at least seven usable poses. Two complete poses are reserved for validation. The median and 95th-percentile table errors must improve over the reference, with the 95th percentile below 3 mm. The repeat must pass too when supplied. These checks measure camera-to-pattern agreement. They do not establish physical grasp accuracy.

## 4. Export a camera and joint profile for MT-06

Use a fresh front capture with the correct task and unchanged camera position. A scan folder also works for the front view. Inspect its overlay first. A wrist folder must contain a passing `wrist_fit.json` for the same task and arm. Prefer a verified repeat. Each command creates a new file. Pick the appropriate example and substitute the actual folder paths.

```bash
# Front only, no wrist scan needed
python calibrate.py export-policy FRONT_FOLDER --output front-only.npz

# Lift or Stack with its own right-arm fit
python calibrate.py export-policy FRONT_FOLDER --wrist RUN_FOLDER --output lift.npz

# Sort with both wrists
python calibrate.py export-policy SORT_FRONT --wrist RIGHT_RUN --wrist LEFT_RUN --output sort.npz
```

Inspect `aligned.png` in the front folder and `wrist_preview.png` in each scan folder. The latter shows the raw and aligned images side by side. The reference lens and mount definitions come from the calibration commit, which uses a different overhead lens fit from the original course example. A good fit to a flat sheet cannot guarantee better policy performance.

## 5. Switch to evaluation

Close the scan console. Remove the sheet with the robot stopped. Clear scan mode and launch the **evaluation** file. The following example loads the Lift profile. Match the task to the exported profile and check readiness before evaluating.

```bash
unset SO101_SCAN SO101_SQUARE SO101_SQUARE_REFERENCE SO101_CHECKER_MM SO101_RIGHT_BOARD_MM
SO101_ALIGNMENT="$PWD/lift.npz" python ../robot_console/scripts/robot_console.py dummy_eval.py
```

Omit `SO101_ALIGNMENT` for the original MT-06 B inputs. The adapter rejects a mismatched task or an active scan flag. It applies the front map and only the included wrist maps before resizing each new model input. The wrist transform uses the current follower degrees, the scan's fitted geometry and the reference geometry. Both projections assume a horizontal plane 15 mm above the table. Elevated objects, fingers and image edges can show parallax or stretching. Compare the preview against the raw frame before opting in.

**A wrist profile changes policy commands.** For shoulder pan, shoulder lift, elbow flex and wrist flex, the adapter uses the absolute fitted joint_delta_deg values instead of hypothesis B. It adds these angles to raw feedback in degrees and subtracts them from decoded targets before converting back to console units. Image projection receives the raw readings. Wrist roll retains its B correction because the solver fixes roll to the optical prior. Gripper opening stays in percent. No follower registers are changed by loading the profile.

Task-specific exports use profile version 2. The unified station uses version 3. A complete legacy v1 wrist profile also activates these corrections when loaded with this adapter, even if it previously affected only images. A front-only profile keeps B. A partial Sort wrist profile is rejected. Recheck after moving a camera, arm base or tape. Only the unified station profile can span tasks. Keep different physical stations separate.

## What to keep

Keep the uncovered reference, the covered check, both complete Run folders and the console logs.

| Output | What it contains |
| --- | --- |
| `capture.json`, camera PNGs, `pose-*/state.json` | Raw views, joint units, measured positions and settled pose requests |
| `overlay.png`, `calibration.json` | Checker and tape registration, front pose under the fixed TA lens model and approximate cube centers when visible |
| `wrist_fit.json` | Candidate joint and wrist geometry, focal length, per-pose errors and validation results |
| `aligned.png`, `front_map.npy` | Optional preview and OpenCV remap generated by `python calibrate.py export-map RUN_FOLDER` for a plane 15 mm above the table |

The [A/B/C calibration guide](https://github.com/pakhomovee/embodied-ai-vlm/blob/bcd319ca00b8a7da28c328432f7ba07c31ce5744/wiki/calibration_info.md) explains the three joint hypotheses. The script compares each complete five-angle vector with shared optics and again with refitted optics where feasible. Joint and camera errors can compensate for each other. An optical pass does not prove physical grasp accuracy. Review independent scans and keep the original LeRobot encoder calibration unchanged.

**Before evaluation**, remove the target with the robot stopped, load the evaluation policy and verify its expected units. The calibration script applies no corrections automatically.

## Other modes and rehearsal

Without board settings, Check readiness fits the complete course tape layout. The bundled recording has full tape and no target. Rehearse without devices in a fresh shell.

```bash
SO101_CALIB_DIR="$HOME/ta-rehearsal" python ../robot_console/scripts/robot_console.py calibrate.py \
    --simulate --headless --operation check --task lift --no-normalized
```

The legacy 36-marker ArUco workflow remains available via `python calibrate.py aruco-target FILE.pdf` with ReportLab installed. It uses a different print and two 140 mm rulers. With the legacy sheet, use full tape or set `SO101_RIGHT_BOARD_MM=136.5,137.5` for a precisely centered right-side sheet with ARM EDGE toward the bases. Supply the same measured lengths to `fit-wrist --horizontal-mm 136.5 --vertical-mm 137.5`. Never mix those measurements with the checkerboard settings.

## Test coverage

Offline tests cover the supplied PDF, a shifted and rotated checkerboard, a partially hidden grid, wrist fitting, validation and MT-06 image alignment. Recorded video checks exercise the console interface. Hardware movement and policy success after alignment remain unverified.
