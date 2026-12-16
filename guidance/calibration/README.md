# SO-101 calibration at the TA station

Use [dummy_eval.py](../robot_console/dummy_eval.py) with the [TA console](../robot_console/README.md). It is the only file to replace in the console. It records calibration data and leaves the saved follower profiles unchanged. Switch back to the evaluation policy before a trial.

**The motion scan has been tested in simulation only.** Confirm recording permission, physical clearance and the stop procedure with the TA. The smallest modeled clearance was about 11 mm at the Sort left arm's starting pose. Actual clearance is unknown. Keep clear during motion. Press **Esc** for unexpected motion or tracking problems. The arm may still hold torque. Ask the TA before recovery.

## Before the lab

From the repository root, enter the console directory. Run all subsequent commands there. Use Python 3.12 with the [console dependencies](../robot_console/requirements.txt) and OpenCV 4.8 or later with `cv2.aruco`. Only PDF generation needs ReportLab, so prepare the target on your own computer.

```bash
cd guidance/robot_console
python -m pip install reportlab
python dummy_eval.py target "$HOME/SO101-target.pdf"
```

Print one A4 copy on flat white paper. **Before cutting**, measure the distance between the 0 and 140 end ticks on each printed ruler with a physical ruler. Record horizontal and vertical lengths separately in millimetres. The fit compensates for scaling on each axis. If either length is outside 112–149.8 mm, reprint closer to actual size. Cut along the dashed square and keep the white border.

Rehearse a stationary check using the bundled Lift recording and virtual followers. This recording has no printed target.

```bash
SO101_CALIB_DIR="$HOME/ta-rehearsal" python scripts/robot_console.py dummy_eval.py \
    --simulate --headless --operation check --task lift --no-normalized
```

## At the station

Use the lab's LeRobot environment in `guidance/robot_console`. Keep the terminal visible for output paths.

### 1. Check the front camera without motion

```bash
export SO101_CALIB_DIR="$HOME/ta-calibration"
python scripts/robot_console.py dummy_eval.py --no-normalized
```

Select the task, cameras, serial ports and each actual follower's saved calibration ID. Leave **Normalized** unchecked. Verify the starting pose with the TA, then select **Check readiness** only. This reads one observation without sending a target. The stationary check needs no printed sheet.

Open `overlay.png` in the folder printed by the terminal. Cyan lines should follow the tape centers, including the visible outer rails. The right arm should appear on the left of the front image. Check the wrist feeds too. A mirrored view can still fit the symmetric tape grid. Resolve any mismatch before proceeding. Close the console.

### 2. Scan one wrist at a time

With the robot stopped, clear cubes, loose objects and cables from the movement area. Center the sheet inside the active arm's taped square with **ARM EDGE** facing the robot bases. Keep the tape visible and the sheet flat and still.

```bash
SO101_SCAN=right python scripts/robot_console.py dummy_eval.py --no-normalized
```

1. Select Lift, Stack or Sort and recheck the device settings. Confirm the starting pose and fingertip clearance with the TA.
2. Select **Check readiness**. Inspect the overlay and verify the target is in the correct zone. The scan requires degree mode and at least six visible front markers.
3. Select **Run policy** only in scan mode. The active arm should lift, visit nine poses and return to its measured starting target. The gripper target stays fixed. Wait for the console to finish, up to 45 seconds.
4. Repeat **Check readiness** and **Run policy** with the same task, arm and sheet for an independent check. Keep both **Run** folders. Each contains `pose-01` through `pose-09`. Readiness folders contain only a snapshot.

For Sort, repeat for the left arm. Stop and close the console, move the sheet to the left zone and relaunch with `SO101_SCAN=left`. Sort needs both followers configured. Lift and Stack use the right arm only.

### 3. Fit and verify offline

Replace `RUN_FOLDER` and `REPEAT_FOLDER` with the two run paths. Replace **136.5** and **137.5** with your horizontal and vertical measurements.

```bash
python dummy_eval.py compare RUN_FOLDER REPEAT_FOLDER
python dummy_eval.py fit-wrist RUN_FOLDER \
    --horizontal-mm 136.5 --vertical-mm 137.5 --verify REPEAT_FOLDER
```

The comparison reports the maximum tape-grid shift in pixels. Inspect the overlays if the grid moved. The wrist fit needs at least seven usable poses and reserves two whole poses for validation. If there is only one scan, omit `--verify REPEAT_FOLDER` to run just the held-out check.

Accept a candidate only if the command passes. The median and 95th-percentile table errors must improve over the `ta_refined` reference, with the 95th percentile below 3 mm. With `--verify`, the repeat scan must pass too. These errors measure camera alignment to the target. They do not establish fingertip or grasp accuracy.

## What to keep

Save both complete Run folders and the console logs.

| Output | What it contains |
| --- | --- |
| `capture.json`, camera PNGs, `pose-*/state.json` | Raw views, joint units, measured positions and settled pose requests |
| `overlay.png`, `calibration.json` | Tape alignment, front pose under the fixed `ta_refined` lens model and approximate cube centers when visible |
| `wrist_fit.json` | Candidate joint and wrist geometry, focal length, per-pose errors and validation results |
| `aligned.png`, `front_map.npy` | Optional preview and OpenCV remap generated by `python dummy_eval.py export-map RUN_FOLDER` for a plane 15 mm above the table |

The [A/B/C calibration guide](https://github.com/pakhomovee/embodied-ai-vlm/blob/bcd319ca00b8a7da28c328432f7ba07c31ce5744/wiki/calibration_info.md) explains the three joint hypotheses. The script compares each complete five-angle vector with shared optics and again with refitted optics where feasible. Joint and camera errors can compensate for each other. Treat the fitted parameters as simulator candidates. Never write them to a follower profile or infer a policy correction from pixel error alone.

**Before evaluation**, remove the target with the robot stopped, load the evaluation policy and verify its expected units. The calibration script applies no corrections automatically.

## Test coverage

The TA console passed stationary checks for Lift, Stack and Sort in both unit modes using recorded feeds. Synthetic scans covered all four task/arm combinations, print scaling, repeat validation and return to the starting target. Checks also exercised missing markers, incorrect units, low estimated clearance, excessive tracking error and timing gaps. Physical testing is still required.
