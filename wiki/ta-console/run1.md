# Home SO-101 · TA console run 1

27 December 2026 · Single right follower · Lift a red 29 mm cube

The home policy reached a 45° pickup, closed the gripper and raised the hand toward the copy position. The logs support a likely grasp. They do not measure cube height or establish repeatability. Stack was tested offline only.

## Setup and evidence

The local `arm-ta-interface` copy used the TA hardware controller, LeRobot's saved `home_right` calibration and normalized actions. The scripted policy converted observations to degrees using the follower's encoder spans. The 1280 × 720 iPhone feed was resized to 640 × 480. The unmirrored USB wrist feed was already 640 × 480. Both policy inputs were RGB.

The session IDs below are the start times in local `arm-ta-interface/outputs/console-20261227-HHMMSS.jsonl` filenames. Each file can contain multiple attempts. The console records joint readings, targets, camera ages and operation results. The policy printed scan coordinates and grasp choices separately. This report records the local hardware configuration. It does not include the interface, recordings or raw logs.

| Session | Observation | Diagnosis and response |
|---|---|---|
| 205434 | Initial readiness checks failed on elbow or gripper position. | Matching the starting pose resolved these checks. Readiness evaluates the initial hold, so it can pass before cube detection runs. |
| 205806 | Two Lift attempts reported zero red cubes. Each sent only the initial hold. | The red contour was visible. The phone image scale was about 70% of the saved reference. The expected 29 mm silhouette was too large. Refit the phone projection against all five black markers. |
| 205806 | Motion advanced in jumps and then held one position. | At 3× speed the largest joint steps were about 4.3–4.5°. The policy repeated targets while waiting for the next waypoint to fall within its 8° tracking window. The console sent about 26 commands/s, but targets often changed only about 9 times/s. At 1× the moving steps fell to about 1.48° and targets usually changed every cycle. |
| 205806 | Smoother motion still stalled before wrist inspection. | The elbow settled 2.1–2.4° off target across four attempts. The 0.8° scan tolerance caused retries. With 3° the recorded slow run reached wrist observation in offline replay. The next physical run confirmed this. |
| 211627 | Wrist and phone locations differed by 61–85 mm across placements. | Fixed tape landmarks showed a frame alignment error. See the calibration notes below. |
| 211627 | Readiness reported `No fresh frame from wrist`. | macOS listed the USB camera, but its FFmpeg reader had stalled. Restarting that reader restored fresh frames. The cause of the stall remains unknown. |
| 211627 | Five wrist views agreed, then planning failed with `No reachable staging and regrasp route for placement`. | After vertical planning failed, automatic Lift tried staging in the TA middle zone, outside the home work area. The planner spent about 11 seconds searching after the final command. Direct 45°, 55° and 65° angled lifts were feasible offline for this position. |
| 213217 | The policy selected a direct 45° lift, then reported `pregrasp motion did not settle`. | The elbow remained 2.36° off target. The policy sent the same target 61 times over 2.32 seconds. The 1.5° pregrasp check was separate from the scan check. Raising only pregrasp to 4.5° let the next attempt proceed. |

## Camera and robot alignment

The five black squares register the phone to the tabletop. Lift detects a colored cube silhouette inside a configured area. It does not look for the original TA black target square. After the phone moved again, a fresh fit using the existing intrinsics gave a maximum marker reprojection error of 1.86 raw pixels. All eight test frames yielded a red cube detection.

The original wrist discrepancy was consistent with about 16° of planar rotation in the old setup. **Do not reuse that correction.** The hardware was repositioned before the final calibration. Two new wrist views about 94° apart provided tape endpoints and a black marker. Fitting those landmarks gave a 3.27° planar rotation and a translation of (+3.14, −4.55) mm applied together to the nominal arm root. The lens and wrist mount parameters stayed fixed. Motion planning and wrist projection use the same corrected root.

At one independent cube placement, disagreement fell from about 15 mm to 1.46–1.50 mm over six frames. This measures agreement at one point. During a later scan the cameras differed by about 11 mm even though the wrist views agreed closely with each other. Check several positions before assuming millimeter accuracy across the table.

## Settings at the end of the session

| Local file under `arm-ta-interface/` | Setting |
|---|---|
| `configs/phone_layout.json`, `configs/wrist_registration.json`, `fit_home.py` | Saved phone pose inputs and robot-to-table registration. Refit the phone after it moves. Recheck wrist alignment after moving the base or camera mount. |
| `scripted_policy/motion.json` | Speed multiplier 1.0. |
| `scripted_policy/grasp.py` | Scan 3°, pregrasp 4.5°, approach 2.5°. Lift retains its plan-specific tolerance. |
| `scripted_policy/tasks.py` | Automatic Lift tries vertical first, then direct angled pickup with recentering when feasible, then an in-place angled lift. |
| `scripted_policy/geometry.json` | Home staging bounds are x = 180–280 mm and y = −160–160 mm before edge margins. Stack can still stage and regrasp. The copy center is (235, 0) mm. |

## Physical result after the pregrasp change

In session 213451 the first attempt sent 744 commands over 29.1 seconds. The wrist locked near (327.5, 72.7) mm. The gripper opened to about 35%, then measured about 13.4% under a 0% close command. Forward kinematics from the measured joints placed the nominal pinch point near (235, 9, 92) mm at the end. The console recorded `operation_stopped` followed by torque release. That event is distinct from a policy exception. The scripted policy can keep returning the last target after its motion routine finishes.

A second attempt in the same session locked near (344, −6) mm from three valid wrist views out of five. It sent 769 commands over 30.9 seconds. The final pinch point was approximately (237, 5, 93) mm with a 13.3% gripper reading. It also ended with `operation_stopped` and torque release.

## What to check next

- Record synchronized video for each attempt and label pickup, retention and final cube height separately. Joint logs alone cannot distinguish a held cube from other contact.
- Compare the phone and wrist estimates at near, far and lateral placements. Keep the hardware fixed between calibration and evaluation.
- Investigate the repeatable elbow error under different loads before changing contact tolerances. Test physical Stack separately. Its home staging route has only been checked offline.

Related background includes the [home simulator](../home-copy-simulator.md) and [teleoperation pilot](../home-pilot.md).
