# MT-06 Round 30 · Grasp and lift

[Watch the 16:49 replay](../runs/mt06/grasp-lift-ocgvw4ev/comparison.mp4) · [Controller](../scripts/mt06_grasp_lift.py) · [Offline scorer](../scripts/mt06_grasp_sim.py) · [Failure analysis](mt06-round30-diagnosis.md)

**Automatic grip decision.** Open the idle console with `./"MT-06 Round 30 TA Console.command" --grasp-and-lift`. The console reports an estimated tight grip as yes or no. There is no confirmation button or manual override. This opt-in controller handles one red cube on home_right. Score it separately from the unassisted MT-06 policy. The weights, calibration, torque limits and default mode are unchanged.

## Wrist-triggered closure after the two 18:16 timeouts

Both [physical attempts](../runs/console-v2/home-ta-3ohkkc8x.jsonl) exhausted the six-second approach window with the jaws open. In assisted mode the first eligible policy CLOSE still works. If MT-06 keeps the jaws open, two consecutive aligned wrist views now trigger the same decoder. The phase log records `close_source` as `wrist` or `policy`.

The fallback is fitted to one red cube and the corrected home_right camera. At each five-command replan, require a measured opening of 42–51%, estimated fingertip clearance of 1–15 mm and a red region of 5,500–10,000 pixels centered inside x = 110–150 and y = 60–96 in the 192 × 144 view. Allow up to 8 pixels of motion and 10% area change. A missed view resets the pair. Closure alone cannot authorize ascent. The original resistance, wrist and tracking checks still apply.

Replaying the logged measurements and red regions changed the first jaw command at step 61 in both attempts, from 46% to 43%. Subsequent hardware response is unknown. Both [standard simulations](../runs/mt06/grasp-lift-zfy_qwb3/results.jsonl) completed via policy CLOSE. To isolate the wrist trigger, run the following offline test with policy CLOSE disabled.

```sh
MT06_ROUND=30 PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.mt06_grasp_sim --suppress-close --logs 7agb_99m i62x6pld 3ohkkc8x
```

The [wrist-only simulations](../runs/mt06/grasp-lift-seum2iv8/results.jsonl) completed the first hold and ran out of recorded time on the other two. [Extended trials](../runs/mt06/grasp-lift-seum2iv8/extended.jsonl) used up to 300 commands, repeating the last 30 timing intervals and camera ages for short runs. They used fresh model arm predictions and rendered images. The 16:47 case held for 3.58 s. The first 18:16 start lifted 57.2 mm and held for 3.60 s. The second lifted 59.2 mm but stopped after 1.43 s of stable hold when the red patch shifted. This remains an experimental trigger.

## Why the 18:07 lift stopped low

The [18:07 trial](../runs/console-v2/home-ta-m54zkw7m.jsonl#L636) passed the grip check at command 116. The initial 10 mm rise target was reached at command 122. The [measured joint trace](../runs/mt06/lift-1807/measure.log) shows only 0.35° of shoulder lift and 0.26° of elbow movement while wrist flex changed by 3.52°. Forward kinematics put the lowest fingertip at 3.91 mm initially and 5.73 mm at the end. That 1.82 mm rise was below the required 5 mm. The controller repeated the target until its [three-second timeout](../runs/console-v2/home-ta-m54zkw7m.jsonl#L976). The trace cannot establish cube height or the mechanical cause of the tracking error.

The updated controller keeps the 70 mm ascent and the original gripper. During the initial check it can advance 4 mm along the precomputed path when both loaded joints have moved up and the fingers have made measurable progress. Each additional step requires new progress. The limit before verifying 5 mm of fingertip rise is 18 mm. See the exact conditions below. The console logs `rise_mm` for the target, `measured_rise_mm` for the estimate from joint angles and `probe_limit_mm` for the active limit. A timeout reports both target and measured rise.

### Offline checks for the 18:07 change

- The [sensor replay](../runs/mt06/lift-1807/replay.jsonl) reached the first extra step at command 126, with 1.76 mm of measured rise. After that point the physical response is unknown. A synthetic continuation with the same joint tracking error reached 5.71 mm at command 131, then about 63 mm at hold. Frozen readings stayed at the 14 mm target, zero initial motion stayed at 10 mm and simulated grip loss stopped new commands.
- In the [closed-loop simulations](../runs/mt06/lift-1807/results.jsonl), both fresh policy trials and one of two recorded approaches completed the hold. One recorded approach stopped on wrist drift. Four additional trials with logged jaw feedback and simulated images stopped before ascent, so they could not test the new motion. The two [standard launcher cases](../runs/mt06/grasp-lift-yiqdt8km/results.jsonl) passed.
- [Four fixed-command physics replays](../runs/mt06/lift-1807/open_loop.jsonl) used the proposed continuation with and without added joint tracking error, each in both finger models. Peak cube clearance ranged from 59.74 to 69.17 mm. All four held above 50 mm for at least 3.36 s without jaw–table contact. The fixed command list ended at its time budget. These trials test the motion independently of grip detection. Physical performance remains unverified.

## Why the 17:55 run stayed on the table

The [17:55 run](../runs/console-v2/home-ta-2ouzk9_c.jsonl#L675) sent CLOSE at step 98, then cancelled the lift at 122. The jaw settled at 17.72% against a 17% target. The previous test required 18.5% opening and 1.4 points of resistance. The operator reported a secure grip. The 17:44 slip differed by only one encoder tick. Comparing the remapped 192 × 144 wrist views gave more information.

| Run | Settled red area | Approximate center | Updated decision on logged inputs |
|---|---:|---|---|
| [17:55](../runs/mt06/visual-grip/2ouzk9_c.json) | 9,160 pixels | (80, 81) | Begin the lift at 116, first upward target at 117 |
| [17:44](../runs/mt06/visual-grip/kf6ecvgk.json) | 5,800 pixels | (81, 105) | Stop at 97 without lifting |

These are [offline replays](../runs/mt06/visual-grip/check.py) of recorded numeric observations through the first different command. No physical ascent was observed in the 17:55 recording.

The [six SAPIEN trials](../runs/mt06/visual-grip/results.jsonl) used the same estimated initial placement. Two used recorded approach targets, two used fresh predictions and two used the recorded approach with logged jaw feedback from step 98 followed by an assumed 17.72% plateau. Each pair used the default model and a second model with actuator lag and a separate fixed finger collider. All four trials with simulated jaw feedback passed. With the recorded jaw feedback, the default model stopped before lifting. The second model lifted 68.48 mm and held for 3.56 s. These trials reuse one starting pose. They do not measure a hardware success rate.

## Why the 17:44 lift left the cube on the table

The [17:44 log](../runs/console-v2/home-ta-kf6ecvgk.jsonl) records CLOSE at command 74. The earlier operator override allowed ascent at 106, even though the measured opening was only 17.65% against the 17% target. The wrist image later showed the red patch shifting and the controller stopped after 120 sends. The operator saw the cube on the table. The two [17:34 attempts](../runs/console-v2/home-ta-4488cjpe.jsonl) stopped earlier during closure.

The released [Round 30 decoder](../runs/mt06/dcf21e07/gripper.py) and the BinaryGripper class in the training branch at `888a77f7` have identical source. The [command audit](../runs/mt06/binary-lift/verify.json) reproduced all 120 gripper targets from the measured openings, command clock, previous targets and applied CLOSE bit. The 17% target is already the minimum. The earlier [12:36 pickup](../wiki/simulation/sim-real-audit.md#4-gripper-travel-contact-and-the-home-drop) also read 17.65% during transport. Jaw position alone cannot distinguish the two outcomes. The red wrist area in the [traces](../runs/mt06/binary-lift/inspect.log) differed substantially, but occlusion and pose affect it.

## Binary decision and limits

- **CLOSE** is the MT-06 command bit. After the first eligible CLOSE it stays true through closing, lift and hold. Every jaw target comes directly from the released decoder. It seats at 17% and regulates within 17–24% every third command.
- **`gripping_tight`** starts false. After seating, allow at least 0.20 s for lag. If neither condition below passes within 1.2 s of the first close request, cancel the lift. The wrist check runs every five commands.
- **Clear resistance** requires 18.5–34% opening, at least 1.4 percentage points above the last command, a steady arm and jaw for at least 0.12 s, and a fresh red wrist patch. During ascent and hold require 18.5–35% opening, a gap of at least one point and red patch drift within 12 pixels and 20% of its initial area.
- **Smaller gap with visual evidence** requires a 17% target, a gap of at least 0.5 points and opening below 18.5%. The red patch must have moved left by at least 10% of image width since the close request. Require at least 25% image coverage, center within x = 64–104 and y = 36–96, two fresh views agreeing within 4 pixels and 10% of area, and a steady arm and jaw for 0.18 s. These thresholds are experimental and specific to the fitted wrist camera.
- **Initial lift check** applies only to the smaller gap. Start with a 10 mm target. At the current limit, require a fresh wrist check and 5 mm of estimated fingertip rise before continuing to the full lift. If rise is still below 5 mm, allow a 4 mm increase only after at least 1.5 mm of new fingertip rise and at least 0.15° of upward movement in each of the shoulder and elbow since the last increase. Stop increasing at 18 mm until the 5 mm check passes. The three-second deadline covers the entire ascent. Throughout ascent and hold require the small gap to persist, jaw drift within 0.5 percentage points, and patch drift within 8 pixels and 15% of area. The phase log records `visual_grip` and `probing`. There is no automatic release or retry. Torque may remain on.
- These limits can reject a real grip and miss an obstruction. The estimate does not measure force. Distinguishing weak and strong grasps at the same opening requires independent evidence, such as calibrated motor load or paired physical observations of jaw gap under load.

## Earlier verification before the wrist check for small gaps

The [sensor replay](../runs/mt06/binary-lift/verify_trace.py) used the recorded times, joint readings, arm targets, CLOSE logits and stored red regions. It matched the first 96 sends within numerical precision. At step 97, the 0.65-point jaw gap left the flag false and cancelled ascent. No new physical trial was performed.

Both [standard closed-loop simulations](../runs/mt06/grasp-lift-31htiqo5/results.jsonl) passed with stable holds of 3.60 s and 3.47 s. A separate [physics replay](../runs/mt06/binary-lift/sim.jsonl) used each recent recorded approach with simulated jaw feedback, continuing the last 30 command intervals after short logs ended. Three of six held for three seconds. The 17:44 approach passed with the default finger model and stopped before lifting with lag and split finger geometry. The default simulation estimated 25.69% opening at pickup, far above the actual 17.65%. These results cannot establish physical grip strength.

## Run the two standard starts offline

```sh
cd ~/projects/embodied-ai-vlm
./"MT-06 Round 30 TA Console.command" --grasp-and-lift --simulate
```

This command uses SAPIEN and local session logs. It requires the Mac graphics runtime, local Round 30 files and the two saved logs. It opens no live camera, serial port or TA window. The terminal prints PASS or REVIEW for each case and the location of a new `results.jsonl` file under `runs/mt06/`. Omitting `--grasp-and-lift` while keeping `--simulate` selects the original decoder. Use `--finish-close --simulate` for the previous ramp.

## What changes during Lift

1. **Approach.** MT-06 selects a member every five commands. The controller checks the proposed finger sweep and adjusts low goals toward a modeled 7 mm clearance. It preserves the joint and per-command limits. A low initial pose, an unverified phone registration or stale camera data can prevent the attempt.
2. **Close.** On a policy or wrist CLOSE request near the table, require an open jaw and a large red patch in the remapped wrist image. Fix the arm target and use the release decoder to close toward 17% of calibrated travel. Later OPEN predictions remain in the log while the controller maintains CLOSE. The next model input contains the applied intent.
3. **Check for capture.** Automatic lift requires sustained separation between the measured and commanded opening, a stable arm and jaw, and continued red visibility. The controller has no contact sensor. It can mistake an obstruction for an object, or reject a real grip.
4. **Lift.** Precompute the 70 mm ascent in 2 mm increments. The model of the pinch point follows a vertical path. The wrist can change pitch within 10° near its flex limit. The released feedback regulator remains active. Tracking errors, loss of grip evidence, long feedback intervals and phase deadlines end the attempt.
5. **Hold.** After settling, monitor the arm pose for 3.25 seconds. The console reports an arm hold, which still needs visual confirmation of the cube. There is no automatic release, reset or retry. Stopping commands can leave the follower holding its last targets with torque on.

## Earlier simulation results before the binary decision · 16 December 2026

Each row uses the first 210 commands at most, the recorded timing and image ages, an upright 29 mm cube at its inferred initial location and the fitted joint offsets. The simulator scores opposing contact and at least 50 mm clearance beneath the cube for three continuous seconds within 3 mm translation and 3° rotation of a candidate start. PASS also requires no simulated jaw–table contact and completion of the assisted sequence. The controller never receives simulator contact, object pose or scoring information.

| Case | 16:49 | 16:47 | 16:38 | 16:41 |
|---|---|---|---|---|
| [New MT-06 predictions](../runs/mt06/grasp-lift-ll73l6co/results.jsonl) | Pass, 3.55 s | Pass, 3.48 s | — | — |
| [Recorded approach with Finish Close](../runs/mt06/grasp-lift-ocgvw4ev/results.jsonl) | 0 s | 0 s | 0 s | 0 s |
| [Recorded approach with Grasp and lift](../runs/mt06/grasp-lift-ocgvw4ev/results.jsonl) | Pass, 3.64 s | Pass, 3.58 s | 2.12 s | Low start |
| [Recorded approach with lag and split finger](../runs/mt06/grasp-lift-yh30lf6p/results.jsonl) | Pass, 3.63 s | Pass, 3.58 s | Pass, 3.60 s | Low start |
| [New predictions with lag and split finger](../runs/mt06/grasp-lift-my48ku_2/results.jsonl) | Pass, 3.67 s | Empty grip stop | Pass, 3.57 s | Low start |

The two nominal closed-loop lifts peaked at 66.6 and 67.9 mm. In the recorded cases the policy inputs to the controller are saved arm targets and CLOSE logits. Clearance correction, grip regulation and post-close motion can change the trajectory. The comparison video shows these simulated outcomes at half speed. The stress cases add three physics ticks of shoulder delay and seven of elbow delay and separate the fixed finger collider from its carrier. The 16:41 starting pose was rejected before sending a target. The 16:38 recorded case demonstrates why arm stability alone cannot certify cube stability. The cases reuse four starts and do not estimate a physical success rate.

Run the same cases with the current controller from the project root. Replace the last line's options with `--lag --split` for fresh predictions under delay or `--recorded --lag --split` to repeat the recorded stress case.

```sh
MT06_ROUND=30 PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.mt06_grasp_sim \
  --logs 7agb_99m i62x6pld ykn0cwnh 23eikdnn \
  --recorded --modes assist finish
```

## TA console controls

The launcher with `--grasp-and-lift --check` uses real cameras and follower readback for a stationary first prediction. With `--grasp-and-lift` alone it opens the idle live console. The title identifies the mode. Only Lift, the fitted home_right arm, degree units and Round 30 are supported. The console shows the current phase and logs `mt06_grasp_phase` events. Esc and the TA Stop gate remain active. The guard checks modeled clearance, which still needs independent validation on the physical setup. The earlier USB wrist dropouts and the gap between loaded and empty jaw readings remain open hardware issues.
