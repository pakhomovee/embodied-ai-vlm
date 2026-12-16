# SO-101 checkerboard calibration at the TA station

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

## 4. Export an optional image alignment for MT-06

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

The fitted angles are used only to project image pixels. The policy still sees hypothesis B and the same inverse command correction. The A/B/C optical comparison never selects a new command offset. Recheck after moving a camera, arm base or tape. Keep profiles separate by task and station.

## What to keep

Keep the uncovered reference, the covered check, both complete Run folders and the console logs.

| Output | What it contains |
| --- | --- |
| `capture.json`, camera PNGs, `pose-*/state.json` | Raw views, joint units, measured positions and settled pose requests |
| `overlay.png`, `calibration.json` | Checker and tape registration, front pose under the fixed TA lens model and approximate cube centers when visible |
| `wrist_fit.json` | Candidate joint and wrist geometry, focal length, per-pose errors and validation results |
| `aligned.png`, `front_map.npy` | Optional preview and OpenCV remap generated by `python calibrate.py export-map RUN_FOLDER` for a plane 15 mm above the table |

The [A/B/C calibration guide](https://github.com/pakhomovee/embodied-ai-vlm/blob/bcd319ca00b8a7da28c328432f7ba07c31ce5744/wiki/calibration_info.md) explains the three joint hypotheses. The script compares each complete five-angle vector with shared optics and again with refitted optics where feasible. Joint and camera errors can compensate for each other. Treat the fitted parameters as simulator candidates. Never write them to a follower profile or infer a policy correction from pixel error alone.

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
