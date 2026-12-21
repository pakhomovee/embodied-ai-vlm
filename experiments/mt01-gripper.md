# MT-01 Lift at home · 15 December 2026

## What changed before this run

- The home Mac uses the [TA controller and MT-01 adapter](mt01-console-v2.md#use-the-ta-console-on-the-home-mac). The right arm's left-mounted USB camera supplies its wrist view. The lab launcher retains the lab robot's calibration.
- An earlier local test left speed and torque limits in RAM. The [power-cycle readback](mt01-console-v2.md#home-test-settings-carried-into-the-ta-session) showed speed restored to 0 and the torque limit to 1000.
- The iPhone moved roughly 24 cm left and rotated at the same shelf height. The [updated projection](../configs/mt01_home_front.json) maps the workspace to the training view. It passed registration in this session.
- [Six photos in two poses](mt01-console-v2.md#side-photos-at-home-and-above-the-square) changed the home policy offsets to +6.341°, −4.3°, −5.1° and −0.8° for pan, shoulder lift, elbow and wrist bend. The extended pose gave about 52–53 mm of clearance in the photos and 52.6 mm from the new geometry. Roll, jaw calibration, Reset and motor settings stayed unchanged.

## What the real arm did

**The policy never requested closure.** In the [22:51 session](../runs/console-v2/home-ta-ye77qpuu.jsonl), one start ended on a position-read error before a policy command went out. The next attempt ran for 15.6 seconds with the revised offsets. Each of the 340 decoded targets matched the TA-limited and sent target. The requested jaw opening rose from 32.8% to 42.8% to 46% and stayed there. After opening, the sensor read 45.2–45.5%.

The [motion trace](../runs/console-v2/grip-diagnosis-FWYyGeIr/approach.csv) puts the lowest finger about 7.7 mm above the table at command 81, 3.64 seconds in. The other was about 11.1 mm up. Both estimates depend on jaw geometry and the wrist reference. The operator reported good placement near the middle of the square. The recorded data cannot confirm that the cube lay fully between the contact surfaces.

## Why the timing of the decision matters

[MT-01](../scripts/mt01_course_policy.py) predicts 30 steps at once. A positive close score in one of the first five steps requests closure. The controller replaces the other 25 steps at the next prediction. From 46% open, the [decoder](../runs/iphone-sample/calibrated/mt01/gripper.py) would first request 43% on a close. No such target occurred.

The earlier real log contains neither images nor close scores. We rendered both cameras along the recorded joint path with a stationary 29 mm cube at the nominal center. The estimates below describe **simulated views**. The first positive step counts from 1 within each plan.

| Path and command | Highest close score in steps 1–5 | First positive step in 30 |
|---|---:|---:|
| Real path, 66 | −1.55 | 26 |
| Real path, 76 | −1.43 | 21 |
| Real path, 81 | −1.82 | 21 |
| Real path, 86 | −2.01 | 19 |
| Successful simulation, 201 | −1.37 | 7 |
| Successful simulation, 206 | +1.54 | 4 |

In the [centered replay](../runs/console-v2/grip-diagnosis-FWYyGeIr/replay.csv), all 13 predictions from commands 51 through 111 placed closure outside the first five steps. The [successful simulation](../runs/console-v2/ta-analysis-aRh2nQ/fitted/result.json) used its original geometry and views. Its reconstructed plan first closed on command 209, matching the saved targets of 43% and 40%. The same successful path also predicted closure with the new virtual cameras.

## What changed the decision

At command 66 we held the recorded joint history fixed and varied the cube's appearance in [one camera at a time](../runs/console-v2/grip-diagnosis-FWYyGeIr/swap.csv). The alternate virtual position was 15 mm farther from the chair and 18 mm to the right of center. The single-camera swaps deliberately give inconsistent inputs to isolate sensitivity.

| Virtual cube position shown to MT-01 | Highest score in steps 1–5 | Close requested |
|---|---:|---|
| Center in both views | −1.55 | No |
| Alternate in top view only | −0.77 | No |
| Alternate in wrist view only | +0.51 | Yes |
| Alternate in both views | +1.19 | Yes |

The wrist view had the larger effect in this test. The result supports sensitivity to the cube's position relative to the fingers. It does not identify a physical camera fault, establish the real cube coordinates or justify a fixed pixel shift. At the lowest point, swapping just the wrist view for the successful approach also failed to trigger a close. Swapping both the wrist view and joint history did trigger one.

The actual loop averaged 21.7 commands per second. We also [resampled the same path](../runs/console-v2/grip-diagnosis-FWYyGeIr/timing.csv) with 30 Hz training intervals. None of the eight near-grasp windows closed under either history spacing. This comparison cannot test how a different loop rate would change the physical trajectory.

## What the next log can establish

The [Mac adapter](../scripts/mt01_home_ta.py) now records one `mt01_grip_plan` event per model prediction. `first_step` is one-based within the operation. `close_logits` lists all 30 scores. Compare the first `stride` entries with the subsequent sent targets, then check whether a positive score remains farther out. A readiness check can predict a plan without sending it. The normalized `red_xy_front` and `red_xy_wrist` values are the model's estimates, not measured object locations. No camera images are saved.

This observer leaves the policy, threshold, timing rules, joint limits and gripper decoder unchanged. The [tests](../tests/test_mt01_home_ta.py) verified identical outputs with and without tracing over two consecutive plans. The real close scores from 22:51 cannot be recovered from that session.

The [23:01 follow-up](mt01-grasp-study.md) captured all 59 real plans and compared wrist alignment and timing in simulation. The earliest predicted close was at step 15, well beyond the five executed steps.
