# MT-01 Lift on the home SO-101 and the TA robot

**15–16 December 2026 · Right arm · [30-minute TA plan](#our-30-minutes-at-the-ta-station)**

MT-01 ran through the course console on our SO-101 and sometimes lowered the fingers alongside the red cube. **We never got a physical grasp or lift.** The policy kept commanding the jaws to stay open. We have no physical result on the TA robot yet.

## Why the gripper stayed open

[MT-01](../scripts/mt01_course_policy.py) predicts 30 actions, executes the first five and replaces the rest with a new prediction. The decoder starts closing only when an executed action has a positive close score. In the [23:01 center run](../experiments/mt01-grasp-study.md), the earliest predicted close was **step 15**. The target stayed at 46% after opening and the measured opening settled near 45.5%.

| Physical Lift attempts on 15 December | Commands sent | Plans predicting a close anywhere | Close commands sent |
|---|---:|---:|---:|
| 23:01 · center, standard TA timing | 292 | 54 / 59 | 0 |
| [23:35 · center and upper left, faster loop](../experiments/mt01-grasp-study.md#physical-feedback-at-2335) | 1,294 | 246 / 260 | 0 |
| [23:46–47 · upper left and center, TA timing restored](../experiments/mt01-grasp-alignment.md) | 791 | 147 / 159 | 0 |
| **Five attempts** | **2,377** | **447 / 478** | **0** |

We counted plans with at least one command sent during Run. The decoded, console-limited and sent targets agreed throughout. **Why MT-01 kept deferring the grasp remains unresolved.** These trials tell us little about the gripper's ability to hold a cube once commanded to close.

## What we changed and what could recur

| Problem | What we did at home | What to expect at the TA station |
|---|---|---|
| Console and units | [Mac `--run --ta`](../experiments/mt01-console-v2.md#use-the-ta-console-on-the-home-mac) kept the course readiness checks and skipped our separate bench tests. Returning one absolute target per call gave the decoder fresh jaw feedback. | v2 defaults to normalized joints. MT-01 needs **Normalized unchecked**, five angles in degrees and jaw opening in percent. |
| Slow motion | [Home test speed and torque limits](../experiments/mt01-console-v2.md#home-test-settings-carried-into-the-ta-session) persisted on all six motors. The elbow moved only 0.88° in 45 s. We verified the limits cleared after a supported power cycle. | Our temporary limits are unlikely to recur. Compare sent and measured positions to distinguish slow tracking from slow inference. |
| Reset | One [Reset missed a motor acknowledgment](../experiments/mt01-grasp-alignment.md#separate-reset-issue). Two later starting elbow angles differed by 8°. Stationary reads recovered, but the cause is open. | A successful Reset can leave a different start pose. Compare actual joints with the [Lift home pose](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_robot_console/scripts/robot_console.py) each time. |
| Front view | The hand could hide the cube from the centered phone. We [moved the iPhone about 24 cm left](../experiments/mt01-console-v2.md#top-camera-on-the-home-shelf), rotated it, aligned the view to the tape, compensated for zoom and replaced black borders. The jerky retreat improved. | The course camera is already offset and has significant lens distortion. Start with its native feed. A tabletop remap cannot recover hidden pixels or align an elevated hand at every height. |
| Wrist view | We calibrated the USB lens and trained a [wrist feature adapter](../experiments/mt01-wrist.md) on simulated image pairs. The base MT-01 weights and jaw decoder stayed frozen. Home `--corrected` also remapped the view at a 110 mm plane. | **The lab ZIP includes the learned adapter.** Check the mount against course video. Look for the fixed finger on the left and moving finger on the right. A horizontal flip failed in simulation. |
| Joint references | We [fitted angles from six photos and encoder readings](../experiments/mt01-console-v2.md#side-photos-at-home-and-above-the-square) and reversed the offsets on output. Estimated fingertip height changed from 36.8 to 52.6 mm, close to the 52–53 mm photo estimate. | The [reference JSONs](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_details/track1_reference_scripts/README.md) are examples. The follower's calibration defines motor coordinates and travel. Check fingertip clearance and physical jaw opening separately. |
| Timing | At 21.63 Hz the four observations spanned 0.70 s versus 0.50 s in training. At 29.3 Hz we read joints just 1.2 ms after the fifth command. In the center approach the lowest estimated fingertip height was 51 mm above the table. The cube was 29 mm tall. | We restored the [TA Lift loop](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_robot_console/scripts/lift_loop.py). It waits 33.3 ms **after** each send, in addition to sensing, inference and communication time. The [lab loader](../scripts/check_mt01_stack_inputs.py) uses CPU even on a GPU host. |

### Where the last center attempt missed

With TA timing restored and repeated image features cached, the fingers descended to an estimated 8.7 mm above the table. The hand stopped moving left while the front camera could still see the cube. Later the hand obscured most of the cube in that view, while a large red patch remained visible at the wrist.

A subsequent [home-only +2° pan adjustment](../experiments/mt01-grasp-alignment.md#horizontal-calibration-on-16-december) brought the cameras' lateral estimates within 1 mm at three stationary placements. Reanalysis put the hand about **16 mm right of the cube** during the low pass. Neither calibration produced a close in four paired simulations. We haven't repeated the physical trial with that adjustment.

## Before the slot

1. **Train for the final approach.** Check close timing in the [50 real Lift recordings](data/real-bc.md). Include centered grasps, off-center recoveries and examples where the hand should stay open. Separate commanded and measured opening. Score closes in steps 1–5, premature closes, pickup and retention on held-out starts.
2. **Test both cameras together.** Compare the base policy and wrist adapter on matched starts. Vary mount pose, joint zeros, lighting, printed cube faces, depth and occlusion. In offline replays, moving the rendered cube in the front view affected early steering most. The wrist view gained influence during descent. Test both phases separately.
3. **Replay realistic delays in closed loop.** Vary frame lag, read timing, arm tracking and jaw response. Compare the home traces with 30 Hz. A remap and faster timing lifted [5/5 central placements in simulation](../experiments/mt01-grasp-study.md#what-changed-the-outcome-in-simulation). The faster hardware trials missed both grasps.
4. **Rehearse the [lab package](../experiments/mt01-ta-console.md).** Extract `runs/mt01-ta-console.zip` with its weights. Run `sh "MT-01 TA Console.command" --check` inside the extracted folder. It checks inference on recorded inputs with virtual followers. Prepare any alternate adapter or additional logging before arrival.

## Our 30 minutes at the TA station

Suggested schedule for [Track 1 Lift](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_details/track1_realworld_details.pdf), with up to 45 seconds per v2 Run. **Use the lab launcher with native camera feeds and the lab follower's calibration. Leave the iPhone and wrist remaps and all `home_right` angle offsets off.**

Follow the [course stop procedure](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_robot_console/README.md). Esc stops new commands. The arm may still hold torque. Stop on a communication error, unexpected motion, poor tracking or doubtful table clearance and involve the TA before retrying.

| Minutes | What to do |
|---|---|
| 0–5 | Confirm the console version, stop procedure and recording permissions with the TA. Open `sh "MT-01 TA Console.command"`. Select **Lift**, the right follower's port and saved calibration ID. Verify **Normalized** is off. |
| 5–10 | Check live 640 × 480 RGB **Front** and **Right wrist** against course frames. Right wrist means the camera on the right arm, even if mounted on its left. Leave Left wrist unused. Check tape, red color, jaw tips, orientation and freshness. |
| 10–15 | With the TA, use **Reset** if needed, verify the measured pose and clearances, then **Check readiness**. Run one supervised center trial if ready. Check lateral aim before the hand blocks the front view, then watch the cube between the fingers in the wrist view. |
| 15–25 | Use the diagnosis below. Repeat the same start after changing one verified input or selecting a pretested variant. If pickup works, try left, right and deeper starts. Record each attempt against the course goal of lifting the red cube at least 5 cm. Track our [three-second hold](evaluation/README.md) separately. |
| 25–30 | Save permitted logs and video, cube starts, model/adapter version and outcomes, including failed attempts. Record actual send rate, median and p95 intervals and camera ages. Finish with the TA's shutdown procedure. |

### If the first grasp fails

In the lab JSONL under `runs/console-v2/`, compare `policy_targets` (raw and limited), `command_sent` and the next `measured` reading. The last element is opening in percent. The [home logger](../scripts/mt01_home_ta.py) also recorded all 30 close scores. Those scores and RGB frames are absent from the standard lab log. Camera age starts at frame receipt and misses earlier capture delays.

- **Target stays at 46%.** For an early miss, check front framing against the tape. For a late miss, check wrist framing, occlusion and feedback timing. If the hand appears aligned, save synchronized views and joint readings if permitted. Avoid forcing closure from a discarded prediction.
- **Target falls but the jaws stay open.** From 46%, the first close target is 43%. Check whether the change reached the sent command and whether later readings followed it. Stop and ask the TA to check the follower if tracking fails.
- **Jaws close but miss or slip.** Record the side and depth of the miss, whether the cube moved and when it slipped. Use that evidence to separate alignment and close timing from aperture and retention in the next training comparison.
