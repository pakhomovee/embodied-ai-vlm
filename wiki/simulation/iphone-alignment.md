# Live iPhone alignment for the one-arm table

Use the [Mac launcher](../../Align%20iPhone.command) or run the [Python guide](../../scripts/align_iphone.py) from the project root. It opens a local, video-only window on this Mac. Live mode has no recording, audio, upload or robot connection. Quit with **Q**, **Esc** or the window close button.

```sh
.venv/bin/python scripts/align_iphone.py
```

The script uses the project's NumPy and OpenCV, plus FFmpeg with AVFoundation. It selects the regular **iPhone Camera** by name. Close QuickTime's camera preview if it holds the stream. If the device name differs, use `--list` and pass the exact name with `--device`. See [Apple's Continuity Camera instructions](https://support.apple.com/en-us/102546) if it is missing. Keep Desk View, automatic reframing, mirroring and video effects off. Use the same fixed phone and 1280 × 720 landscape feed, with the chair edge on the left in the original image.

## Set up the table

1. **Leave the checkerboard off the table.** The script includes the calibration from the multi-pose recording. Keep the paper for later. The guide rotates and rectifies the view so the chair edge is at the bottom, as if you were standing behind the base.
2. **Press 3 for tape.** Cut 20 mm wide black tape into A (352 mm), B (204 mm) and C and D (166 mm each). Lay the sides first, with A on your left reaching the chair edge. Fit C and D between them. Position the tape inside the orange outlines and take your hands away. Each visible strip turns green independently. Verify the clear opening with a ruler, 166 mm across × 164 mm deep. See the [blueprint](../../output/pdf/so101-tape-layout.pdf).
3. **Press 1 for Lift or 2 for Stack.** Place plain 29 mm cubes with their edges parallel to the tape. Lift uses one red cube centered 250 mm from the chair edge and 2 mm left of the base centerline. Stack uses both cubes at 250 mm, red 45 mm left and green 45 mm right. This is one repeatable start, not a requirement for every episode. Align the top faces to the target squares. Cyan outlines track detected cubes. Read corrections from the chair side. CW means clockwise, CCW means counterclockwise. Rotations differing by 90° are equivalent for these unmarked cubes.
4. **Align the base** with the polygon on the chair edge and face the arrow into the table. Click the two actual rear corners where the base foot meets the tabletop, in either order. The hollow circles show the targets. If the corners are hidden, make two small removable marks directly beside the rear corners or use a ruler. Space toggles guides for a clearer view. B clears the two clicks. Recheck after moving the arm. Green for the base means the two clicked marks fit the reference. The program cannot verify the clamp, a rotated wrist or an entire arm pose.
5. **Press H for the gripper reference.** Keep the existing SO-101 follower gripper and wrist bracket. In the illustrated pose the board is to your **left** as you look from behind the base toward the tape. Wrist roll changes where the board appears. Use the fixed finger to check the feed as described below.

![Home mount and jaw orientation](../../output/so101-arm-reference.png)

## After putting the phone back

When the tape and base are still fixed, put the same rear lens over the same shelf edge. Leave the checkerboard and cubes off the table for the first check. Use [Check iPhone Position.command](../../Check%20iPhone%20Position.command) with the follower off. It opens only the phone camera and prints numerical results. If the check passes, enter **y** to open the Lift guide. This repeats the fit on the new stream.

The [fixed-tape fit](../../scripts/phone_reseat.py) measures changes in image rotation, scale and position using both long table edges and both 20 mm tape rails. At least one crossbar must also agree. For each of at least three visible strips, the center error must have a median within 3 mm and a 90th percentile absolute error within 5 mm. These are local alignment thresholds. The fit assumes that the tape is already in the right place. Use the original guide when laying new tape.

The correction is computed in memory. It leaves the original camera calibration unchanged. A change of lens, perspective or shelf height may need a fresh calibration. If this check fails, keep the existing tape in place and check the reported cause. Keep the 96% checkerboard for a separate scale check if needed. Its square pitch is 21.12 mm.

## Check the wrist camera

The fixed finger extends from the gripper housing. The moving jaw has a round pivot with four screws. With the arm stationary and unpowered, place a red cube just beyond the fixed fingertip. In the raw USB wrist view, both fingers enter from below and the cube should appear over the **left** tip. The pivoting jaw appears on the **right**. The H screen is an illustration. The table guide opens only the iPhone.

On 15 December, the home camera passed this side check. The iPhone showed the board to the left of the extended arm. In the [course Lift video](../../guidance/track1_robot_console/data/eai/lift/videos/observation.images.wrist/chunk-000/file-000.mp4), compare 2.00 s and 2.60 s as the jaw opens. The [course hardware photo](figures/camera-reference.jpg) also shows the board to the left in the pictured pose. The name “right wrist” identifies the arm used for Lift and Stack.

The earlier diagram followed the [simulation model](../../guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf), which puts the bracket on the other side. The current drawing models the observed side and uses approximate dimensions. The home fingertips extend farther into the image than in the recordings. Leave the wrist feed unflipped. Check framing and cube scale at matched poses before using MT-01. See the [Stack wrist tests](../../experiments/mt01-home-to-ta.md#wrist-camera-check).

## Wrist lens calibration

The [December 15 calibration and training results](../../experiments/mt01-wrist.md) use the 640 × 480 USB feed. Moving the arm as a unit or moving the printed board leaves the lens calibration intact. Moving the bracket relative to the gripper requires a new mount estimate. The iPhone and wrist camera have separate calibration files.

To repeat the USB lens fit, use [Calibrate Wrist.command](../../Calibrate%20Wrist.command) and show the flat sheet at several angles, distances and positions above the fingertips. Keep all 10 × 7 squares visible. Pause briefly at each position. The preview saves numeric corner coordinates in a new folder under `runs/mt01-wrist/`. It verifies at least 16 views before closing. U removes the last accepted view and Q closes the window. A warning at the top explains any fit problem. The bottom line describes the current view.

## How to read the checks

![Synthetic Stack example](../../output/so101-alignment-example.png)

**Read the tape count first.** A green **4/4 aligned** confirms that all four strips currently pass. Base clicks and cube checks are independent. Orange marks a target. Pink marks a section the guide cannot verify. A cable touching black tape can make the tape look wider. A white gripper crossing tape can look like a gap. Clear the view and wait for the table edges to register before changing any tape. If a pink mark persists in an unobstructed view, check that spot with a ruler.

Green requires a stable table view and about 0.4 seconds of agreement. A hidden or shadowed strip can lose its green check while you work. The guide looks for contrasting edges, approximately 20 mm width and full-length coverage. Most sampled edges need to be within about 3 mm. Cube tolerances are 5 mm in center position and 7° in rotation. The base check assumes about 85 mm between the two rear foot corners and checks a center offset within 4 mm and an angle within 3°. These are setup tolerances chosen for this guide. Green does not establish robot precision or task success.

The camera check looks for the two long table edges and adjusts for small startup zoom changes. Keep both edges visible. This cannot detect every displacement, especially a shift parallel to those edges. If the phone, lens, resolution, crop or shelf position changes, verify the physical distances and recalibrate. A persistent warning or a disagreement with a ruler means the overlay should not be used. The `--calibration` option can load the same JSON schema for this shelf geometry. The edge positions in the script are specific to this station.

## Checks without a robot

```sh
.venv/bin/python scripts/align_iphone.py --list
.venv/bin/python scripts/align_iphone.py --check-live
.venv/bin/python scripts/align_iphone.py --image /path/to/1280x720.png --out /tmp/checked.png
.venv/bin/python -m unittest discover -s tests -p test_align_iphone.py -v
```

Only `--check-live` in this block opens the camera. The still-image mode writes a labeled preview to the specified output and cannot assess stability over time. The tests use synthetic scenes and no camera.
