# Home SO-101 hardware console

From the repository root, open **Home Arm TA.command** or run `./"Home Arm TA.command"`. This copy runs the physical right follower through the TA console's LeRobot backend. It imports the original console, kinematics and shared policy helpers from the sibling simulator-ta-interface directory. Keep both directories together.

## Physical Wall

Open [Home Luca Wall.command](../Home%20Luca%20Wall.command) for the dedicated Wall task. It uses the 0.5× phone setup, native camera resolutions, degree commands and a separate [station calibration](configs/wall.json). Wall runs without an elapsed-time limit. Read the [setup, repair thresholds and supervised run procedure](../wiki/home-wall-ta.md) before moving the arm.

## Running

- **Lift** expects one red 29 mm cube. **Stack** expects one red and one green cube and places red on green. Keep the 1× phone in the fitted pose. The policy uses the home supply area, with the copy position at (235, 0) mm. There is no dual-arm Sort task.
- Launch opens the feeds only. **Check readiness** reads the follower and evaluates the first policy action. **Reset** physically moves the arm to the selected TA starting pose. **Run policy** drives the real arm. The TA console's own controls and checks are unchanged. Esc stops commands and does not release torque.
- The default file is scripted_policy/scripted_policy_eval.py. To use another TA policy, select its file and apply it, or pass `--policy /absolute/path/eval.py`. Normalized units use home_right encoder spans. For a degrees policy pass `--degrees`. Joint order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. The gripper is in percent.
- The iPhone front feed is resized from 1280 × 720 to 640 × 480. The wrist feed is unmirrored 640 × 480. Both are RGB in policy observations. The bundled policy uses the measured wrist mount, joint offsets and phone projection. Third-party policies receive the original TA observation format and need their own geometry if applicable.

## Luca’s controller

Run `./"Home Arm TA.command" --luca` for Lift, Stack or [Tower](../wiki/home-copy-robust.md). Add `--home-copy` to preselect Tower. Launching without the flag still selects Jonas. The physical entry is [home_luca/luca_policy_eval.py](home_luca/luca_policy_eval.py). Use this file for the home follower because the simulator entry assumes the TA station’s camera and bases.

For Lift and Stack, Luca’s controller uses the registered iPhone view and joint readings. It shares Jonas’s 29 mm cube silhouette fitting, home arm geometry and 8° tracking limit. The wrist feed remains available for monitoring. Luca plans the grasp from the phone alone, so check that the camera still matches the saved layout. Use one red cube for Lift, plus one green for Stack. The measured gripper opening is used to infer a grasp. The offline tests use an ideal follower and synthetic images. Physical pickup and placement need supervised validation.

**Check readiness** verifies the starting pose before running detection. **Reset** and **Run policy** can move the real arm. Keep clear of the motion area. Esc stops new commands and can leave torque on.

## Presentation recordings

Open [Record Presentation.command](../Record%20Presentation.command) to use Luca with recording enabled for Lift, Stack and Tower. Run `./"Record Presentation.command" --home-copy` to open directly on Tower. For Jonas, run `./"Home Arm TA.command" --record`. The console opens in preview mode. Each **Run policy** records a new take under `runs/presentation/<task>-<timestamp>/`. **Reset** and **Check readiness** do not record. Stopping a run also saves its clip. The video status below the arm details updates as files finish.

Each take contains silent 30 fps H.264 files. The original framing is preserved in `top.mp4` (1280 × 720) and `wrist.mp4` (640 × 480). Use `side-by-side.mp4` for the presentation, with overhead on the left. Both views sample the latest available frames on the same host clock. Camera exposure times can differ. The accompanying `timing.csv` lists receipt times, and `take.json` reports frame counts and encoding errors.

## Local setup

The launcher uses the local Tk-enabled Python 3.12 in runs/home-arm-python, the pilot environment at scripts/h0/.venv, runs/team-console-deps, and FFmpeg with AVFoundation. Hardware defaults are `--port /dev/cu.usbmodem5B901009721 --id home_right --phone "iPhone Camera" --wrist "USB HD Camera"`. LeRobot reads its existing calibration in ~/.cache/huggingface/lerobot/calibration/robots/so_follower/. Run logs go to arm-ta-interface/outputs.

With the GUI closed, use `./"Home Arm TA.command" --probe` for read-only motor status or `./"Home Arm TA.command" --cameras` for a feed check.

The current calibration uses arm-ta-interface/configs/phone_layout.json. Its effective phone intrinsics assume unchanged shelf height and a centered zoom change since the reference capture. A layout without phone_K uses the original 1× intrinsics. The policy loads geometry at each new run.

```sh
PYTHONPATH=runs/team-console-deps .venv/bin/python arm-ta-interface/fit_home.py arm-ta-interface/configs/phone_layout.json
runs/home-arm-python/cpython-3.12-macos-aarch64-none/bin/python3 arm-ta-interface/test_interface.py
```

## Wrist alignment

The current hardware mounting is registered to the table by configs/wrist_registration.json. The two wrist views use the same fixed lens and gripper mount. Their tape endpoints and a black square determine a planar rotation and translation applied to the nominal arm root in both tasks. This affects wrist localization and inverse kinematics together. The phone fitting script preserves this registration. Recheck it if the arm base or wrist mount moves. The check cube was excluded from the fit and agreed within 1.5 mm across six frames at one placement.

Lift tries a vertical grasp first. If that fails, automatic mode tries direct angled grasps at 45°, 55° and 65° from vertical, preferring to recenter a distant cube during the lift. It can lift in place if recentering is infeasible. Stack can still stage and regrasp. Its home staging area spans x = 180–280 mm and y = −160–160 mm before the planner's edge margin.
