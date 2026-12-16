# SO-101 calibration at the TA station

The [calibration policy](calibrate.py) and [MT-06 evaluation policy](dummy_eval.py) are separate submissions. Select the appropriate file in the unchanged TA v2 console. This integrates [Stanley's paper calibration](https://github.com/pakhomovee/embodied-ai-vlm/commit/76546f6df0ebfb5325fc95c7a53785713cfe4c35) with an optional image alignment step. Neither policy writes motor calibration.

**The motion scan has been tested in simulation only.** Confirm recording permission, physical clearance and the stop procedure with the TA. The smallest modeled clearance was about 11 mm at the Sort left arm's starting pose. Actual clearance is unknown. Keep clear during motion. Press **Esc** for unexpected motion or tracking problems. The arm may still hold torque. Ask the TA before recovery.

## Before the lab

Put the extracted `mt06_b/` next to `robot_console/`. Run the following commands from `mt06_b/` with the console's Python 3.12 environment. Install the [dependencies](README.md) including OpenCV 4.8 or later with ArUco support.

Use the included [A4 target](target.pdf). To regenerate it, install ReportLab and run the following.

```bash
python -m pip install reportlab
python calibrate.py target "$HOME/SO101-target.pdf"
```

Print one A4 copy on flat white paper. **Before cutting**, measure the distance between the 0 and 140 end ticks on each printed ruler with a physical ruler. Record horizontal and vertical lengths separately in millimetres. The fit compensates for scaling on each axis. If either length is outside 112–149.8 mm, reprint closer to actual size. Cut along the dashed square and keep the white border.

Rehearse a stationary check using the bundled Lift recording and virtual followers. This recording has no printed target.

```bash
SO101_CALIB_DIR="$HOME/ta-rehearsal" python ../robot_console/scripts/robot_console.py calibrate.py \
    --simulate --headless --operation check --task lift --no-normalized
```

## At the station

Use the lab's LeRobot environment. Keep the working directory at `mt06_b/`. Keep the terminal visible for output paths.

### 1. Check the front camera without motion

```bash
export SO101_CALIB_DIR="$HOME/ta-calibration"
python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized
```

Select the task, cameras, serial ports and each actual follower's saved calibration ID. Leave **Normalized** unchecked. Verify the starting pose with the TA, then select **Check readiness** only. This reads one observation without sending a target. The stationary check needs no printed sheet.

Open `overlay.png` in the folder printed by the terminal. Cyan lines should follow the tape centers, including the visible outer rails. The right arm should appear on the left of the front image. Check the wrist feeds too. A mirrored view can still fit the symmetric tape grid. Resolve any mismatch before proceeding. Close the console.

### 2. Scan one wrist at a time

With the robot stopped, clear cubes, loose objects and cables from the movement area. Center the sheet inside the active arm's taped square with **ARM EDGE** facing the robot bases. Keep the tape visible and the sheet flat and still.

```bash
SO101_SCAN=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized
```

1. Select Lift, Stack or Sort and recheck the device settings. Confirm the starting pose and fingertip clearance with the TA.
2. Select **Check readiness**. Inspect the overlay and verify the target is in the correct zone. The scan requires degree mode and at least six visible front markers.
3. Select **Run policy** only in scan mode. The active arm should lift, visit nine poses and return to its measured starting target. The gripper target stays fixed. Wait for the console to finish, up to 45 seconds.
4. Repeat **Check readiness** and **Run policy** with the same task, arm and sheet for an independent check. Keep both **Run** folders. Each contains `pose-01` through `pose-09`. Readiness folders contain only a snapshot.

For Sort, repeat for the left arm. Stop and close the console, move the sheet to the left zone and relaunch with `SO101_SCAN=left`. Sort needs both followers configured. Lift and Stack use the right arm only.

### 3. Fit and verify offline

Replace `RUN_FOLDER` and `REPEAT_FOLDER` with the two run paths. Replace **136.5** and **137.5** with your horizontal and vertical measurements.

```bash
python calibrate.py compare RUN_FOLDER REPEAT_FOLDER
python calibrate.py fit-wrist RUN_FOLDER \
    --horizontal-mm 136.5 --vertical-mm 137.5 --verify REPEAT_FOLDER
```

The comparison reports the maximum tape-grid shift in pixels. Inspect the overlays if the grid moved. The wrist fit needs at least seven usable poses and reserves two whole poses for validation. If there is only one scan, omit `--verify REPEAT_FOLDER` to run just the held-out check.

Accept a candidate only if the command passes. The median and 95th-percentile table errors must improve over the calibration commit’s reference, with the 95th percentile below 3 mm. With `--verify`, the repeat scan must pass too. These errors measure camera alignment to the target. They do not establish fingertip or grasp accuracy.

### 4. Export an optional image alignment for MT-06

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

### 5. Switch to evaluation

Close the scan console. Remove the sheet with the robot stopped. Clear scan mode and launch the **evaluation** file. The following example loads the Lift profile. Match the task to the exported profile and check readiness before evaluating.

```bash
unset SO101_SCAN
SO101_ALIGNMENT="$PWD/lift.npz" python ../robot_console/scripts/robot_console.py dummy_eval.py
```

Omit `SO101_ALIGNMENT` for the original MT-06 B inputs. The adapter rejects a mismatched task or an active scan flag. It applies the front map and only the included wrist maps before resizing each new model input. The wrist transform uses the current follower degrees, the scan's fitted geometry and the reference geometry. Both projections assume a horizontal plane 15 mm above the table. Elevated objects, fingers and image edges can show parallax or stretching. Compare the preview against the raw frame before opting in.

The fitted angles are used only to project image pixels. The policy still sees hypothesis B and the same inverse command correction. The A/B/C optical comparison never selects a new command offset. Recheck after moving a camera, arm base or tape. Keep profiles separate by task and station.

## What to keep

Save both complete Run folders and the console logs.

| Output | What it contains |
| --- | --- |
| `capture.json`, camera PNGs, `pose-*/state.json` | Raw views, joint units, measured positions and settled pose requests |
| `overlay.png`, `calibration.json` | Tape alignment, front pose under the calibration commit’s fixed lens model and approximate cube centers when visible |
| `wrist_fit.json` | Candidate joint and wrist geometry, focal length, per-pose errors and validation results |
| `aligned.png`, `front_map.npy` | Optional preview and OpenCV remap generated by `python calibrate.py export-map RUN_FOLDER` for a plane 15 mm above the table |

The [A/B/C calibration guide](https://github.com/pakhomovee/embodied-ai-vlm/blob/bcd319ca00b8a7da28c328432f7ba07c31ce5744/wiki/calibration_info.md) explains the three joint hypotheses. The script compares each complete five-angle vector with shared optics and again with refitted optics where feasible. Joint and camera errors can compensate for each other. Treat the fitted parameters as simulator candidates. Never write them to a follower profile or infer a policy correction from pixel error alone.

**Before evaluation**, remove the target with the robot stopped, load the evaluation policy and verify its expected units. The calibration script applies no corrections automatically.

## Test coverage

Recorded feeds exercised the unmodified v2 console. Synthetic targets exercised all four task and arm combinations, separate horizontal and vertical print scales, nine-pose scans, held-out and repeat validation, and image alignment. The PDF contains 36 ArUco markers. Physical calibration and closed-loop success with aligned images remain unverified.
