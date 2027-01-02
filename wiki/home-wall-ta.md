# Wall on the physical SO-101

[Home Luca Wall.command](../Home%20Luca%20Wall.command) opens a dedicated Wall task in the home TA console. The [adapter](../arm-ta-interface/home_wall.py) runs [Luca’s scripted controller](../src/so101/policy/scripted/home_wall.py) from camera images and joint readings. It needs no learned checkpoint. The [simulator benchmark](home-wall.md) keeps its original repair settings.

## Set up the table

Use the [Mac hardware environment](../arm-ta-interface/README.md#local-setup), the calibrated right follower, the 0.5× iPhone on its fixed mount and the USB wrist camera. The saved geometry belongs to this station. Recheck it if the phone, zoom, arm base or wrist mount moves. Keep the full sideways arm sweep and cable path clear.

Use 29 mm cubes. Coordinates below are in millimetres from the middle of the clamped table edge. Positive x points away from the arm. Columns run from positive to negative y, chair-left to chair-right.

| Area | Centre or grid | Placement |
|---|---|---|
| Reference | (370, 0) | Touching columns with square faces. One to four columns, one to four levels each, up to eight cubes total. |
| Copy | (235, 0) | Start empty. The controller builds from the bottom up. |
| Loose supply | x = 185 or 255, y = ±95 or ±155 | For a full layout, place two each of red, green, blue and yellow. Supply enough of each colour to match the reference. |

For a small first trial, put red at (370, 14.5) and green at (370, −14.5). Place a loose red at (255, 95) and a loose green at (255, −95).

## Run and stop

From the repository root, use `"./Home Luca Wall.command"`. The launcher enables degree mode and recording. It forwards the usual console options, including `--port`, `--id`, `--phone`, `--wrist`, `--probe` and `--cameras`.

1. Check both previews. **Reset** moves the arm to the Home Copy start pose. Keep hands clear.
2. **Check readiness** verifies camera freshness, follower calibration, the starting pose and the first action. The wrist inspects the reference during Run.
3. **Run policy** starts physical motion. Supervise continuously with Esc or Emergency Stop in reach. The arm folds, scans the wall, swings aside for an overhead image and checks the copy after each placement.
4. **Wall has no elapsed-time cutoff.** The controller can finish with `built`, stop on an unreadable reference or end after planning failures. Stop and camera-fault handling stay active. Esc stops commands and can leave torque enabled. Wait for the arm to stop before reaching in. Each new run starts with empty copy memory.

The TA loop targets 30 Hz. The five arm values are degrees and the gripper value is a percentage. Existing TA joint limits apply. Lift, Stack and Tower retain their own time limits. The console records both views under `runs/presentation/wall-<timestamp>/` and logs commands under `arm-ta-interface/outputs/`. Launch from a terminal to see the decoded columns, placement decisions and repair messages.

## Calibration and reference reading

The [Wall profile](../arm-ta-interface/configs/wall.json) packages the station geometry independently of local recordings. The base and table transforms use metres, joint limits and offsets use degrees, and the wrist mount translation uses millimetres.

- **Phone.** Keep the native 1280 × 720 RGB image. Fit the five black square centres to the PILOT view, then check the two tape strips independently. The stored affine transform had a maximum mark error of 2.7 pixels on this setup. Blue saturation is multiplied by 2.2 for OpenCV hues 98–128. The reference region is masked so the planner sees loose cubes and the copy.
- **Wrist.** Rectify 640 × 480 RGB using the PILOT lens and the measured mount correction at 130 mm depth. Multiply saturation by 1.35 to recover faint yellow faces. The reference reader shifts its projected pixel centre down 24 pixels. These corrections apply only to Wall inputs. The recorded clips and preview retain the raw views.
- **Arm.** Apply the table registration to the nominal base before solving kinematics. This includes the fitted 3.64° yaw. Do not apply a second pan correction. The profile does not write motor calibration.

If the console reports `could not read the reference`, inspect the wrist clip for cut-off columns and washed-out colours. The reader accepts two confident matching views or three identical nonempty estimates. A single uncertain view is normal. After changing controller code or calibration, close the idle console and relaunch it to reload all imports.

## Physical repair settings

The policy checks the top cube at each occupied position before adding another cube. The physical overrides live on `PhysicalWallPolicy`. A value at the threshold is accepted. A gap can trigger a repair even if the logged position and angle are small.

| Repair trigger | Simulator default | Physical Wall |
|---|---:|---:|
| Distance from the intended slot | 3.5 mm | 6 mm |
| Absolute rotation | 6° | 12° |
| Gap between adjacent cubes | 3.5 mm at standard pitch, 5.5 mm at tall pitch | 6 mm |
| Straightening attempts per column and level per run | 4 | 1 |

The attempt budget is per position. Adding a replacement for a fallen cube and moving an obstruction are separate actions. The physical thresholds trade alignment precision for fewer repeated grasps. They do not change simulator scoring or the reference confidence checks.

## Validation

The original two-cube hardware copy took about 40 seconds. On a larger layout the previous settings led to nine straightening attempts after just three additions. With the new settings the controller reported `built` in a 250-second hardware recording of a seven-cube reference. The columns, bottom first, were blue | red–blue | green | yellow–red–yellow. This was a single observed completion without independent simulator scoring.

The corrected reader recovered the expected columns on recorded views from the two-cube run and three seven-cube attempts. These were calibration replays. The recordings are local and are excluded from the repository.

Run the hardware-free console tests with the configured TA Python environment. Run the simulator tests separately with Vulkan available.

```sh
(cd arm-ta-interface && python -m unittest test_wall test_home_copy test_interface)
uv run --locked python -m unittest discover -s tests -p test_home_wall_policy.py
```
