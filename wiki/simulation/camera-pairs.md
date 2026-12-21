# Camera replay comparison

[Player](../../runs/console-v2/camera-pairs/index.html) · [Download all ten videos and the player](../../runs/console-v2/camera-pairs/camera-comparisons.zip) · [Measurements](../../experiments/records/camera-pairs.json)

Unzip the folder and open `index.html`. The two TA modes share the recorded timeline. Use the same timestamp to compare them. All footage stays local. The videos use saved data with no hardware access or changes to the policy.

## Where to look

| Recording | Current simulator | Direct joint poses and trial top fit | Moment |
|---|---|---|---|
| TA package Lift | [Drive replay](../../runs/console-v2/camera-pairs/lift-0-drives.mp4) | [Pose match](../../runs/console-v2/camera-pairs/lift-0-pose.mp4) | 3.67 s, frame 110. Compare cube visibility in the wrist. |
| Stack 13 | [Drive replay](../../runs/console-v2/camera-pairs/stack-13-drives.mp4) | [Pose match](../../runs/console-v2/camera-pairs/stack-13-pose.mp4) | 2.47 s, frame 74. Watch the top and wrist just before closing. |
| Sort 43 | [Drive replay](../../runs/console-v2/camera-pairs/sort-43-drives.mp4) | [Pose match](../../runs/console-v2/camera-pairs/sort-43-pose.mp4) | 2.30 s and 5.27 s. Right then left approaches. |
| Sort 68 | [Drive replay](../../runs/console-v2/camera-pairs/sort-68-drives.mp4) | [Pose match](../../runs/console-v2/camera-pairs/sort-68-pose.mp4) | 3.33 s and 7.07 s. Check the later overhead framing and both wrists. |

The Lift package files match archived episode 0. The archive supplies synchronized follower readings and jaw requests. Stack and Sort use the original LeRobot videos and their per-camera shard offsets. All 2,790 output frames decoded. I compared each filmed panel in the eight task videos to its corresponding source. Maximum per-frame mean absolute error after MP4 encoding stayed below 3.2 on an 8-bit scale.

**Drive replay** initializes the simulated joints from the first measurement. At 240 Hz the finite-force drives track linearly interpolated arm positions and finite differences of the measured angles. The jaw follows the recorded request each 30 Hz tick. The cubes start at positions estimated from their top-view silhouettes at 15 mm center height. Gravity and collisions determine subsequent motion. No cube bottom cleared the table by 1 mm in these four replays. In Lift, the simulated red center moved about 40 mm sideways. Tracking error, jaw calibration, contact and estimated starting positions all contribute. This experiment supplies motion independently of MT-06, so it cannot estimate policy performance.

**Pose match** bypasses drive tracking, sets converted follower readings directly and uses the [trial overhead fit](ta-front-comparison.md). Both modes use the [calibrated wrist models](ta-calibration.md). Each virtual cube stays at its estimated starting point until its first possible pickup, then disappears. The real 3D trajectory was unavailable. The virtual red cube disappears at frame 133 in Lift and 81 in Stack. Sort red and green disappear at 74 and 175 for episode 43, and 108 and 242 for episode 68. The camera fit and joint tracking differ between modes. The difference between the two panels cannot be attributed to one parameter alone.

## Home and TA wrist comparison

[One TA motion with three virtual camera views](../../runs/console-v2/camera-pairs/wrist-comparison.mp4) · [Reconstruction of the first home pickup attempt](../../runs/console-v2/camera-pairs/home-reconstruction.mp4)

The camera swap holds the TA pose and scene fixed. Only the upper left panel is a recording. The auxiliary camera plate is hidden in this comparison to keep the farther-back virtual lens clear. At frame 110, **before** the simulated cube is hidden, the largest red region at 192 × 144 covers 27.94% in the recording, 0% in the direct TA pose render, 8.55% with the home USB calibration and 8.46% after the home MT-06 projection. The TA drive replay shows about 20% at this instant because the simulated arm follows a different path. Red area depends on occlusion, lighting, pose, cube placement and the threshold. Matching the fingertips alone did not validate the rest of the wrist view.

The [home lens calibration](../../output/mt01-wrist/wrist.json) implies a 54.75° rectified vertical field. The TA specification gives 50°. Compared with the [home mount estimate](../../configs/mt01_home_wrist.json), fitted TA viewing directions differ by about 1.7° for the right wrist and 5.3° for the left. The nominal MT-06 training direction differs by 20.2°. The home runner remaps the rectified camera toward that training view on a plane 110 mm along the gripper's negative Z axis.

The TA fit assumes a virtual center from the mirrored URDF camera. Its distance from the home estimate is 66 mm **in the models**. An ideal 30 mm segment along gripper X at Y = 0 and Z = −105 mm spans about 119 px with the home model and 305 px with the TA right model. This illustrates their sensitivity to viewpoint. The TA footage does not establish a physical 66 mm mounting difference, the exact USB camera model, or a recommendation to move a camera.

The home video uses the first 17.5 seconds of the [saved 12:36 Lift session](../../runs/console-v2/home-ta-yr9rwbsg.jsonl). No synchronized RGB pair was saved. All six images are renders of the same single-arm scene. The center column applies the runner's mappings. Rings are the last logged red-region centers in the policy inputs, held between predictions. At 14.7 seconds the middle wrist panel's ring comes from the 14.613-second observation. Occlusion, frame age and motion affect the mismatch. The video uses corrected encoder angles, the older home approximation for jaw percentage, a 29 mm cube estimated at (267, 22) mm, and the 16 December phone calibration. From 15.1 seconds the virtual cube is omitted. This cannot verify physical grip or slip.

## Reproduce

Run from the repository root with the archived videos, home logs and calibrations, FFmpeg, Pillow and the project environment. The full command needs SAPIEN graphics. The verification command checks existing files, regenerates measurements and packages the local player.

```sh
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.camera_pairs
scripts/h0/.venv/bin/python -m scripts.camera_pairs --verify-only
```

[Renderer and validation](../../scripts/camera_pairs.py) · [Player template](../../scripts/camera_pairs.html)
