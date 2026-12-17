# Track 1 handoff

The standalone desktop app lives in `final/`. Copy that folder with its assets, configs and lockfile. Recreate the ignored `.venv` on the destination machine. No parent project, datasets or trained weights are required.

## Start here

Use a desktop with uv, Python 3.12 with Tk support, and a Vulkan driver for SAPIEN. On macOS install MoltenVK once with `brew install molten-vk`. The physical console targets Linux with V4L2 cameras and Feetech serial access.

Run from the repository root, or the directory containing the copied `final/` folder.

```sh
uv sync --locked --project final
uv run --locked --project final python final/app.py
```

Choose **Simulator → Lift → default → Automatic → Reference**, then **Run simulation**. The front and active wrist cameras appear side by side above a full-width robot overview. The overview marks the active arm’s root and shows its world XYZ coordinates in millimeters. Esc stops the run. The launcher reports the outcome and the terminal shows the measurements. Close the active session before changing settings.

| Operation | Setup and behavior |
| --- | --- |
| Manual calibration | Select the backend, arm and profile. Use **Save as…** before experimenting to preserve the baseline. Joint offset and base edits save automatically. Select the saved profile in the launcher for the next task. In simulation use J/K/L for free, front and wrist views. |
| Lift | The right arm lifts one red 30 mm cube in the right zone at least 50 mm. |
| Stack | Put red and green in the right zone. The right arm scans the green base, picks red, lowers it onto green and retreats. |
| Sort | Put both cubes in the middle. Choose the right zone color. The other color goes left. Each arm can lower up to 15 mm before releasing over the zone center. Confirm the mapping with the TAs because Figure 6 and its legend disagree. |

**Automatic** selects overhead or side pickup by reach. Forced approaches can fail. Reference scenes use fixed seeds with standard red and green specimens. Changing the Sort mapping also swaps their starting colors in the reference scene. Random scenes vary placement and orientation.

To replay a random scene, select **Random** and enter its non-negative integer in **Random seed**. Leave the field empty to generate a seed; it appears in the field for reuse. Use the same task, right-zone color, profile, and grasp mode to reproduce a rollout. The viewer runs the simulation live; it does not save a recording.

The `default` simulation profile compensates for the injected right-arm encoder bias. The `aligned` profile contains zero offsets, which leave that bias uncompensated. Profiles `error_a` and `error_b` add up to 1° of joint-offset error and shift the front/top camera pose used for image interpretation by `[30, 20, 0]` and `[-30, 20, 10]` mm respectively, in world coordinates. The manual calibration panel edits arm offsets and base positions.

## Real robot

No physical robot was connected or tested. Use the lab's existing LeRobot motor calibration IDs. The app's offsets are an additional correction. The real default uses estimates from recorded demonstrations. Verify the joint offsets, base locations, cameras and jaw travel at the station before running tasks. The manual panel adjusts joints and base translation only.

1. Select **Real robot** and the operation, then **Open robot console**. Opening the console does not start motion.
2. Check camera feeds and set device ports and follower IDs. Apply ports. Lift, Stack and right calibration use the right follower. Sort and left calibration use both followers and all three cameras. Left calibration holds the right arm at its initial command.
3. Clear the workspace. **Reset** moves the arms. Use it if needed to reach the starting pose. Choose **Check readiness**, then **Run policy**. For calibration this opens the adjustment panel. Pose and offset buttons can move the arm.
4. Esc in the console stops new commands. A transaction can still finish and torque can remain enabled. Support the arms before releasing torque. The bundled console uses a 120-second limit for scanning and execution. Check the outcome visually. Motion completion alone does not establish task success.

## Verification

Run from the repository root with the original default profiles.

```sh
uv run --locked --project final python final/verify.py
uv run --locked --project final python final/verify_interface.py
```

Measured on macOS with Apple M1 Pro and MoltenVK. The first check runs the physics scorer with automatic grasp selection. All four reference cases passed.

| Task | Seed | Result |
| --- | --- | --- |
| Lift | 2 | Grasped with cube bottom 72.8 mm above table |
| Stack | 75 | Stable, released, centers 1.48 mm apart |
| Sort, red right | 75 | Both cubes stable in the assigned zones |
| Sort, green right | 75 | Both cubes stable in the assigned zones |

The second check exercises the real policy with rendered RGB, ideal joint tracking and no hardware. Lift, Stack and Sort completed in 275, 439 and 663 control cycles respectively. This checks command generation and ordering. It does not model grasp physics, camera lag or motor errors. The launcher also completed a visible Lift run. The calibration panel and console were smoke-tested without devices.

## Code map

All paths below are relative to `final/`.

- `app.py` launches one session at a time. It passes the dropdown settings through the child process environment.
- `tasks.py` sequences the three tasks. `vision.py` and `grasp.py` adapt the RGB fitting, wrist refinement, IK and pickup primitives from the LeRobot cube localization experiment.
- `backend.py` loads the selected profile. `simulation.py` and `real.py` implement feedback, views and targets for the same controller. `station.py`, `src/so101/`, `configs/`, `assets/` and `guidance/` contain the SAPIEN setup and SO-101 model.
- `real.py` exposes the policy for the bundled `console/`. It yields one absolute command per observation, five angles in degrees and gripper percentage per arm, left first for Sort. Use the launcher to supply its settings.
- `calibration/` holds the manual controls and separate `profiles/sim/` and `profiles/real/` JSON files. Each stores both arms' offsets and world-frame base shifts in mm. Measured degrees plus offset give model degrees. The simulator injects a known right-arm bias and the supplied sim profile compensates for it.
- `geometry.json` stores camera matrices, mounts, arm roots, limits, jaw ranges and zones exported from the refined TA scenes. Recheck these values if the station or simulator geometry changes.

## Next work

1. Validate the lab setup with supervised calibration, then a single Lift. Check front distortion and wrist registration against known cube positions. The controller lacks full collision checking and physical grasp verification.
2. Measure success over random placements. The four cases above are regression tests. Far placements can be unreachable, and a stalled waypoint aborts the attempt.
3. Measure Sort bounce and placement margins at the real station. If a descent waypoint fails to settle, the controller returns to the last settled height before release.
