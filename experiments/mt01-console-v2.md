# MT-01 Lift on the home SO-101 · 16 December 2026

## Use the TA console on the home Mac

The [home launcher](../MT-01%20Home%20Lift.command) accepts `--ta` for one invocation.
The first command runs the TA readiness check on the live inputs and exits. The second
opens the TA desktop window with Lift selected. Opening the window starts camera previews only.

```sh
./"MT-01 Home Lift.command" --check --ta
./"MT-01 Home Lift.command" --run --ta
```

The [Mac adapter](../scripts/mt01_home_ta.py) supplies the shelf iPhone and USB wrist
frames to the [TA controller](../guidance/track1_robot_console/scripts/robot_console.py).
It uses the side-mounted iPhone projection, wrist lens correction and original frame timestamps.
The right follower uses `home_right` and the [packaged policy](../scripts/mt01_course_policy.py)
in degrees. The left wrist is unused. The home runner's motor tests, cube checks and
hold-to-run loop are absent. Omit `--ta` to return to the original home runner.
The launcher uses the local Tk-enabled Python and home dependencies. Set `MT01_PYTHON`
to select another Python 3.12 environment with Tk, LeRobot, the project and policy dependencies.

The TA window requires **Check readiness** in the same session before **Run policy**.
Reset is a separate operation. Run continues for up to 45 seconds. Esc stops new commands.
The arm may still hold torque after Stop or closing the window. Support the arm before
**Release torque**.

### Calibrated Lift Reset on the home Mac

The MT-01 home TA window uses the [calibrated starting pose](mt01-sim-gap.md#calibrated-reset-in-the-home-runner)
for Lift with `home_right`. Reopen the window to load the change. The recommended
five-action mode is `./"MT-01 Home Lift.command" --run --ta --corrected`.
Opening the window leaves motion idle. **Reset** is a separate supervised action
before **Check readiness**. Readiness alone can accept the previous pose.
Physical clearance remains unverified, particularly between the gripper and shoulder
in the old folded pose.

Reset subtracts the active fitted offsets from the starting angles. The displayed
pan target is 0.38° with `--corrected` and 2.38° without it. Both correspond to
8.72° at the policy input. The window logs `mt01_reset_target` and
`mt01_reset_result` with console and policy coordinates.

For extended returns, Reset moves the shoulder ahead of the elbow in stages
using the TA control loop, step limits and stop gate. Reset aims for 3° per
joint and three percentage points of gripper opening. As in the TA console,
if the arm return or final settling stalls, Reset uses the same per-joint
tolerances as Check readiness around the calibrated target. For the elbow
that allows up to 12° of error after a stall. The initial gripper opening
keeps its three-point tolerance. The lab launcher and course task definitions
are unchanged.

### Optional home grasp correction

The [home adapter](../scripts/mt01_home_ta.py) has an experimental Lift mode for
the calibrated `home_right` arm, USB wrist and shelf iPhone. The first command
checks the policy on live inputs without sending targets. The second opens the
window with the same correction selected. It starts with motion idle.

```sh
./"MT-01 Home Lift.command" --check --ta --corrected
./"MT-01 Home Lift.command" --run --ta --corrected
```

**Table clearance remains unverified.** Check readiness can verify the input
and prediction path. It cannot verify the approach. One simulated approach
reached the tabletop. Confirm the wrist geometry and available clearance
before a powered trial. Omitting `--corrected` removes the extra pan adjustment,
wrist projection and image feature cache. Both modes use standard TA timing.

The wrist preview shows the lens-corrected camera. Only the policy input gets
the extra [110 mm projection](../configs/mt01_home_wrist.json). The shelf view
stays the same. The [16 December calibration](mt01-grasp-alignment.md#horizontal-calibration-on-16-december)
adds 2° to the home pan reference. It improved agreement between the cameras.
The policy still kept the fingers open at all four simulated placements.
By default the image encoder reuses three previous
frame pairs when their pixels match. MT-01 still predicts 30 actions every five
commands, and the jaw decoder receives the latest measured opening on each step.

To use the [MT-06 ensemble](mt06-home.md) for one session, add `--mt06` after
`--ta --corrected`. It keeps the calibrated Reset and uses its own wrist
projection and five-command selector. MT-01 remains the default.

For the [21-action trial on 16 December](mt01-chunk-study.md#hardware-trial-and-dagger-recovery-on-16-december),
the home launcher also accepts these session-specific commands.

```sh
./"MT-01 Home Lift.command" --check --ta --corrected --chunk-21
./"MT-01 Home Lift.command" --run --ta --corrected --chunk-21
```

In this mode the [Lift adapter](../scripts/mt01_action_chunks.py) uses 21 of each
30 predicted actions. It still samples the four image and state pairs five commands
apart. For example, the prediction at command 22 uses observations 7, 12, 17 and
22. It computes all four image features afresh. The first hardware trial took
about 0.86 seconds between predictions and missed the cube. Omit `--chunk-21`
to restore five actions per prediction. The lab launcher is unchanged.

Both launch modes call the [TA Lift loop](../guidance/track1_robot_console/scripts/lift_loop.py).
It waits 33.3 ms after each send before reading the next observation. The
[image cache](../scripts/mt01_lift_timing.py) reduces repeated inference work.
The [23:35 runs](mt01-grasp-study.md#physical-feedback-at-2335) revealed that the
earlier faster schedule read the arm before it had responded to the fifth target.
That schedule has been removed. The 45-second limit, stop gate, camera freshness
checks and target limits are unchanged. Both modes use the calibrated home Reset.

The session log records `mt01_home_correction` with `timing=ta_post_send_wait`
and `pan_delta_deg=2.0` on corrected Check and Run. With `--corrected`,
both camera streams use one FFmpeg output thread (`video_output_threads=1`).
This removed one frame of buffering in a [video conversion test](mt01-steering.md#camera-delivery).
The receipt timestamps still exclude time spent in the cameras and their drivers.
After two or
more sends, `mt01_lift_timing` records the achieved rate and shortest interval,
including on Stop. Each logged plan also includes the center and area of the
largest red patch in each policy image, when present. These diagnostic values
never drive the controller. No camera images are written.
The lab launcher and a TA console loading just the policy file retain their own clocks.

### Top camera on the home shelf

The [side-view calibration](../configs/mt01_home_front.json) is for the regular
1280 × 720 iPhone feed with the phone flat, shifted left, at the same shelf height.
The active profile `home-side-20261216` uses the four tape strips measured after
the phone moved. The [15 December profile](../configs/mt01_home_front_20261215.json)
is a backup for the previous location. The lens settings, wrist projection and
arm calibration stayed the same. Reopen the console to load the new profile.

The [verification results](../runs/console-v2/phone-verify-N5fRw3hT/README.md)
cover two new iPhone connections and offline simulations. After activation,
the home TA front camera registered in 0.58 seconds with a maximum absolute
tape center error of 1 mm and delivered 50 distinct 640 × 480 frames.
This phone-only check did not test the physical arm or wrist camera.

The taped square appears diagonal in the raw feed. Keep the phone and tape in
their calibrated positions. The projection maps the plane 14.5 mm above the
table into course camera coordinates. Uncovered pixels use the simulated table
color. Moving the phone changes what the gripper can hide from the lens.

The Mac console estimates the small startup zoom from the separation of the two
tape rails. It checks the apparent strip locations, then freezes the projection
for that camera connection. The session log records the profile, zoom and
verification result under `front_projection`. If registration cannot stabilize
in the two-second startup window, the console logs a warning and keeps the best
available projection. This warning does not prevent motor commands.
In that case, keep Run idle and check the phone position.

[Check iPhone Position.command](../Check%20iPhone%20Position.command) checks
the camera without opening the arm. [Align iPhone.command](../Align%20iPhone.command)
shows the registered table and the Lift cube. Close the guide before opening the
TA console. These checks do not measure grasp success. The historical simulation
presets and original centered phone calibration remain available for comparison.

### Fitted Lift angles in the Mac TA console

Check and Run apply the [home fit](../configs/mt01_home_angles.json) automatically
for MT-01 Lift with the matching `home_right` profile. Standard `--ta` uses +6.341°
for shoulder pan. With `--ta --corrected`, the total pan offset is +8.341°.
Both use −4.3°, −5.1° and −0.8° for shoulder lift, elbow and wrist flex
respectively. Each decoded target is converted back before the TA console limits
and logs it. Roll, jaw opening, Reset, readiness pose checks and the installed calibration
stay in their original units. The Linux lab launcher and other profiles use native angles.
The terminal shows the active offsets and the session log records `policy_angle_offset`.

#### Side photos at home and above the square

The shoulder correction changed by −7.2°. Four side views at home (IMG_0174–0177)
and two above the square (IMG_0178–0179) give similar offsets. The fit uses the
course arm geometry, hinge centers, housing holes, jaw landmarks and camera tilt
from the photos. Encoder readings matched before and after the home photos.
The extended pose was photographed with motor power off. The operator reported
the same pose on restart. Two successive readings matched and showed torque off.
The observations are recorded in the profile. They are never used as motion targets.

| Offset from console angles | Home | Extended | Applied |
|---|---:|---:|---:|
| Shoulder lift | −4.43° | −4.20° | −4.3° |
| Elbow | −5.14° | −5.03° | −5.1° |
| Wrist bend | −0.92° | −0.73° | −0.8° |

We weighted the poses equally and rounded to 0.1°. Both had similar wrist bend
and opening, so accuracy across wrist travel remains uncertain. The side photos
did not establish pan and constrain wrist roll poorly.

For a [separate height estimate](../runs/console-v2/pose-calibration-3jZMeXBN/validation.json),
we fitted each view using only arm landmarks, then projected the fixed fingertip
pixel to the arm's vertical midplane. This uses the same photos and assumes a
119 mm shoulder height. The extended views gave 52–53 mm above the table.
Varying fingertip depth by ±10 mm gave 51–54 mm. Forward kinematics changed from
36.8 to 52.6 mm at that pose and from 18.0 to 19.9 mm at home. Refitting the wrist
camera offline gave 12.40 px held-out checkerboard RMS error, close to the previous
12.34 px. No live camera parameters changed.

Recomputing the lowest jaw height after the first 30 commands in each [saved run](../runs/console-v2/home-ta-rct69b12.jsonl)
gave [4.4 mm at 4.27 s](../runs/console-v2/pose-calibration-3jZMeXBN/222825-review.csv)
and [49.3 mm at 5.60 s](../runs/console-v2/pose-calibration-3jZMeXBN/222915-review.csv).
These estimates describe the old movements. They cannot establish contact or
predict the motion of the policy with the new offsets.

In [paired simulation](../runs/console-v2/pose-calibration-3jZMeXBN/paired-results.csv),
five example cube placements used the recorded command timing and recalibrated virtual arm.
Both sets of policy offsets yielded zero close commands in the first 225 steps
with raw RGB and in the first 152 steps with the simulator's color adjustment.
The new fit reduced approach depth at the near-right placement and increased it
at some others. The [subsequent physical attempt](mt01-gripper.md) used the
new offsets and got close to the table. The policy held the jaws open.

#### Earlier tests with the original wrist board fit

These results used the former +6.341°, +2.902°, −6.848°, −3.372° offsets.
The [live fitted readiness check](../runs/console-v2/home-ta-5k9cxdcn.jsonl) produced one
prediction and sent zero commands. On [225 matched offline inputs](../runs/console-v2/ta-fit-validation-2kdolxnw/matched-inputs.json),
the new wrapper agreed with the simulation adapter to within 0.000004°. A [closed-loop simulation](../runs/console-v2/ta-fit-validation-2kdolxnw/comparison.json)
initialized from the 21:19:39 start lifted the cube 50.83 mm. The first close was at step
220, compared with 209 in the [earlier fitted replay](../runs/console-v2/ta-analysis-aRh2nQ/fitted/result.json).
The [other starting pose](../runs/console-v2/ta-analysis-aRh2nQ/earlier/fitted/result.json)
timed out even with fitted angles. These simulations used the previous wrist board fit.

### Home test settings carried into the TA session

The [local powered test](../scripts/try_home_lift.py) writes a speed of 50 and a torque
limit of 100 to servo RAM. Releasing torque leaves both values in place. Switching to
`--run --ta` leaves those settings alone. The [21:11 and 21:13 TA Lift runs](../runs/console-v2/home-ta-2onftzd0.jsonl)
sent 900 and 948 commands respectively, but the elbow moved through only 0.88° in the
second run. The [21:15 readback](../runs/console-v2/home-settings-n5jswonf.json)
confirmed 50 and 100 on all six motors.

After a supported motor power cycle, the [21:17 readback](../runs/console-v2/home-settings-r795sz_j.json)
matched the [prior startup values](../output/mt01-wrist/manual-check/elbow-readback-01.json)
on all six motors across three samples. Speed was 0, the torque limit was 1000 and
torque was off. The goal registers also reset to zero, distinct from every measured
position. No motor writes or motion tests were performed during this investigation.
The effect on elbow tracking remains unverified.

## Reproduce the original course targets

The [shared policy adapter](../scripts/lift_handoff.py) checks each complete Lift target against the inclusive bounds in [home_right](../output/mt01-wrist/manual-check/installed-home-right.json) in degrees and jaw percent. The check runs after converting from the fitted policy frame and before encoder rounding. A rejected target stops the virtual run before any part of that vector is sent. Valid targets reach the v2 simulated follower unchanged. The wrist roll entry uses the full encoder interval because the [calibration procedure](../scripts/follower_ranges.py#L42) excludes that joint from the endpoint sweep.

All 155 [virtual Lift targets](../runs/console-v2/course-lift-fvgs3rw2/comparison.json) passed. Their smallest margin was 99 ticks at the elbow. All 371 [saved stationary predictions](../runs/console-v2/course-lift-fvgs3rw2/stationary-limits.json) from real inputs also passed. The separate bench command from 2,782 to 2,774 ticks was within the elbow range of 772 to 2,969, yet the elbow stayed at 2,782. The comparison covers requested positions only. It leaves the powered controller and its fault handling unchanged.

The [simulation entry point](../scripts/reproduce_course_lift.py) runs the full v2 Reset and MT-01 Lift using the original virtual starting and settling poses. It uses the fitted angle transform and home wrist adapter, with the checkpoint's own action handling. The local one- and two-tick ramp and optional joint clipping are absent from this path. This command uses SAPIEN only.

```sh
cd /Users/pakhomovee/projects/embodied-ai-vlm
PYTHONPATH="$PWD/src:$PWD" scripts/h0/.venv/bin/python -m scripts.reproduce_course_lift
```

The [comparison](../runs/console-v2/course-lift-xlu1rkm4/comparison.json) matched the [original fingerprints](../runs/console-v2/course-targets-baseline.json) for all 62 Reset and 155 Lift vectors, including jaw opening. The [video](../runs/console-v2/course-lift-xlu1rkm4/simulation/lift-250.mp4) shows a 50.75 mm lift. Fingerprints cover unrounded little-endian float64 targets in order. A different physics or inference backend can change the result. The command writes a fresh directory per run and exits with an error on a mismatch.

The optional [post-run comparison](../scripts/lift_handoff.py) with the local controller rounds simulated targets and positions to the nearest encoder tick. Of 155 Lift targets, 151 exceeded the local eight-tick distance from feedback on at least one joint. In 143 of the 154 subsequent observations the previous target differed from feedback by more than ten ticks. The first proposed elbow, wrist bend and jaw targets differed by −26, +23 and +134 ticks respectively. The shoulder target crossed the local angle limit at step 29. These diagnostics are available through the simulator’s `--compare-path` option and do not filter policy targets.

The [stationary monitor](../scripts/live_lift_readonly.py) also uses the shared calculation with `--fitted`. It reads both cameras and encoders only. It requires a stationary pose inside strict Reset and verifies torque off. It cannot reset or move the arm. Since the arm remains stationary, later targets are responses to different observations than the moving simulation receives. Neither command changes the installed calibration, powered runner or emergency handling.

## 19:59 operator-run elbow tracking stop

The [19:58 attempt](../output/mt01-wrist/manual-check/tracking-check-pt3he40p.json) ended during startup with a missing ID 4 status packet. It recorded no elbow travel samples. On the [19:59 attempt](../output/mt01-wrist/manual-check/tracking-check-whgl543z.json), all 37 startup readings agreed. The ID 3 goal changed from 2,782 to 2,774 ticks. Both encoder reads in each of 22 samples stayed at 2,782. The other five joints also held steady. Elbow voltage was 11.9 V, temperature 30 °C and status zero. Raw load peaked at 76 and settled at 72. These readings do not establish why the elbow failed to move.

The [offline replay](../runs/console-v2/elbow-tracking-review-1959.json) reproduced the tracking stop on sample 22 at 0.3836 s. The first observation was at 0.0178 s, so the no-progress interval was 0.3658 s against the local 0.35 s limit. The earlier two tests moved two ticks and left six ticks of error. This test left eight ticks. Fault shutdown bypassed the normal countdown, verified all torque flags off and recorded 100 unchanged positions after release.

The [20:01 read-only check](../runs/console-v2/post-tracking-reads-200108.json) received 720 feedback packets with unchanged positions and torque off. The elbow still stored 2,774 as its goal with the encoder at 2,782. Avoid enabling torque against this stale goal. Keep powered Lift paused pending diagnosis of upward tracking. No controller settings or calibration changed during this review.

## 19:43 input check

**No powered Reset or physical Lift ran in this follow-up.** The [19:43 hardware input test](../runs/console-v2/lift-full-inputs-194311.json) read 2217, 1196, 2782, 2803, 2139, 2380 ticks before and after the test. All six torque flags were off. The left wrist and overhead camera checks passed on five of five pairs. The local MT-01 model produced five finite six-axis predictions in 53.2 ms. The test had no motor output interface.

## Can target clipping preserve the lift?

**The clipped policy missed the cube.** The paired SAPIEN runs used the course v2 runner, the same left wrist adapter, fitted angle correction, cube position and simulated follower. The recorded Reset statistics, settled pose and first policy delta matched. The comparison clipped the six Lift outputs to the [local limits](../scripts/lift_episode.py) after the policy calculated each command. Reset stayed unchanged. Both runs kept the virtual hold through the handoff and issued zero physical commands.

| Course replay | First close | Lift | Outcome |
|---|---:|---:|---|
| [Original](../runs/console-v2/handoff-command-audit-current/result.json) · [video](../runs/console-v2/handoff-command-audit-current/lift-250.mp4) | 139 | 50.75 mm | Success at step 155 |
| [Clipped](../runs/console-v2/lift-clip-course-paired/result.json) · [video](../runs/console-v2/lift-clip-course-paired/lift-250.mp4) | Never | 0 mm | No jaw contact in 390 steps |

Clipping affected 362 shoulder targets starting at step 29 and 361 elbow targets. It never affected the wrist on this trajectory. The successful run requested shoulder lift up to −2.90° and elbow flex down to 20.93°. The local caps are −27° and 32° respectively. Even with the shoulder target capped at −27°, simulated feedback reached −26.989° at step 38. The simulated course runner recorded that crossing and continued. The hardware controller would treat that measured position as a fault.

The [feedback replay](../scripts/replay_lift_control.py) separately used the planned Reset endpoint below and the local one- and two-tick increments. With the installed angle convention, the first rejected wrist step was 214. [Clipping the step](../runs/console-v2/lift-clip-margins.jsonl) to 3,085 ticks kept the goal at 91.956° while simulated feedback reached 3,086 ticks (92.044°) after 220 steps. [Clipping the policy target before rate limiting](../runs/console-v2/lift-clip-policy.jsonl) delayed the same crossing until after 274 steps. Inward margins of two or eight ticks allowed all 390 steps without a close request. With two ticks of margin the policy asked for extra wrist bend 179 times.

With the [45-second simulated budget](../runs/console-v2/lift-clip-course.jsonl), two ticks of margin eventually produced a shoulder feedback violation in both angle conventions. Eight ticks ran the full 1,350 steps in both, without touching or lifting the cube. This test changed the simulation time budget only.

The [supervised Lift loop](../scripts/lift_episode.py) now cancels the entire coordinated step if a proposed arm command alone would exceed a local joint bound. It logs the request, clipped alternative and last sent goals. The caller routes this stop through the [monitored hold](../scripts/lift_pause.py), which independently verifies all six drives before freezing the measured pose. It never sends the clipped alternative or continues on the remaining axes. Measured violations, loss of tracking, drive faults and emergency stops can still release torque immediately. [Mock bus tests](../tests/test_course_lift_reset.py) cover this transition and a voltage fault during the hold. The change has no powered validation.

Reproduce the two comparisons from the project root using fresh output paths.

```sh
export PYTHONPATH="$PWD/src:$PWD"
py=scripts/h0/.venv/bin/python
"$py" -m scripts.auto_lift_sim --ticks 2217 1196 2782 2803 2139 2380 \
    --settle-ticks 2215 1015 2892 2825 2139 2380 --fitted --compare-path --clip-lift \
    --out runs/console-v2/paired-clip-repeat
"$py" -m scripts.replay_lift_control --reset-ticks 2235 1048 2843 2835 2138 2365 \
    --compare-clipping --clip-policy --clip-margin 2 8 --course-duration \
    --out runs/console-v2/feedback-clip-repeat.jsonl
```

## Course Reset and supervised Lift in one session

The [local full controller](../scripts/try_home_lift.py) now derives its nominal start from the [v2 Lift pose](../guidance/track1_robot_console/scripts/robot_console.py#L83) and the existing [home_right calibration](../output/mt01-wrist/manual-check/installed-home-right.json). The nominal ticks are 2244, 1048, 2876, 2853, 2138, 2357. The local and installed calibration files matched byte for byte before and after testing. The single-target bench diagnostic retains its separate fixture.

The [local approach planner](../scripts/course_lift_reset.py) aims at this nominal pose and stops at the first pose within all six strict course tolerances. It uses one-tick coordinated increments and omits the stock separate gripper-opening stroke. The [live preflight](../runs/console-v2/lift-course-session-194004.json) rejected the direct path because one model put a jaw 0.75 mm below the table. Moving the shoulder toward its course angle first produced a 209-step plan ending at 2235, 1048, 2843, 2835, 2138, 2365 ticks. The two minimum modeled jaw heights were 6.78 and 30.05 mm. These describe commanded poses, not measured clearance or a completed physical Reset.

The operator-held controller seeds hold goals from the measured encoders. It stays in the same session through Reset, settling and fresh inference. It checks all six enabled flags, settings and the measured Reset pose again before the first policy write. It never calls the stock follower configuration routine during the handoff. A normal stop still requires confirmation of existing mechanical support. Faults can cut torque immediately.

The [mock bus tests](../tests/test_course_lift_reset.py) exercised the whole planned approach, transition into policy control, release during Reset, elbow stall, loss of torque and drift during inference. The [guarded policy replay](../runs/console-v2/lift-home-feedback-194004.json) started at the new endpoint with the installed angle convention and no fitted bias applied to policy inputs. After 213 steps the local controller rejected a 92.044° wrist target against its 92° limit before closure. The independent catch was still absent at the last setup report. Powered tracking and a controlled physical shutdown remain unverified.

## Earlier start conflict

The [19:26 preflight](../runs/console-v2/lift-full-preflight-192655.json) reported a changed resting pose even though all readings matched the [19:24 handoff check](../runs/console-v2/lift-handoff-read-192428.json). The [local full controller](../scripts/try_home_lift.py) now distinguishes motion during the check from a mismatch with its older reference. The latter has no common starting position with course Reset at the base, shoulder lift and wrist bend. The hardware retest confirmed the corrected diagnostic. The five-tick start tolerance, two-tick drift check and all motion settings remain unchanged.

## Handoff inside an existing session

The [shared Lift loop](../scripts/lift_handoff.py) now runs in the simulator and the stationary live-input checker. It accepts a reader and an output callback, refuses controllers with registered hardware ports and never opens, configures or closes a follower. It reads the pose again after inference before delivering a target. The first target requires strict Reset at both readings. The live checker only logs predictions. The [simulation result](../runs/console-v2/handoff-session-check/result.json) matched the earlier 50.75 mm replay byte for byte. The live check stopped before inference. This verifies neither a powered transition nor elbow tracking.

The operator reported being behind a shield with no independent support under the arm. The [existing test's normal shutdown](../scripts/lift_pause.py) asks the operator to confirm mechanical support before releasing torque. Shielding does not establish that condition. No powered launcher, fault response or vendor code changed.

## What the successful Lift requested

| Source | Meaning |
|---|---|
| [Course v2 Reset](../guidance/track1_robot_console/scripts/robot_console.py#L431) | Up to 1.5° per arm joint and four percentage points of opening per update, relative to the measured pose for the active joints. |
| [MT-01 checkpoint](../runs/iphone-sample/calibrated/mt01/config.json) and [policy wrapper](../scripts/mt01_course_policy.py) | Up to 3°, 4°, 4°, 3°, 3° and ten jaw percentage points relative to the preceding policy target. The first target uses the measured pose. |
| [Local Lift controller](../scripts/lift_episode.py) | The alternating one- and two-tick increments, eight-tick lead, ten-tick tracking check, 0.35 s progress check and joint corridor were local engineering choices. The course and the servo calibration do not prescribe them. |

The [instrumented simulation](../scripts/auto_lift_sim.py) reproduced every previously reported field of the [50.98 mm replay](../runs/console-v2/handoff-command-audit/result.json). From the [latest encoder input](../runs/console-v2/handoff-command-audit-current/result.json), the same fitted policy lifted **50.75 mm** after 62 virtual Reset and settling commands and 155 Lift commands. The [video](../runs/console-v2/handoff-command-audit-current/lift-250.mp4) shows a continuous simulated hold. Both runs used the left wrist adapter and an additional simulation-only joint correction. No correction was written to the follower.

In both runs the first Lift elbow goal changed by −22 ticks relative to the last settling goal. It was −26 ticks relative to the simulated encoder. The largest shoulder, elbow and wrist bend goal changes were 36, 28 and 34 ticks. Peak distances from the new goals to the pre-command shoulder and elbow readings were 114 and 85 ticks. These quantities use nearest-tick rounding in simulation. They describe requests, not measured physical movement.

All sampled targets in the latest replay were inside the saved encoder ranges. Applying the existing local Lift bounds offline would reject the shoulder goal at step 29. The two angle models estimate minimum jaw heights of −8.51 and +10.77 mm along the simulated Reset positions, and −6.62 and +3.19 mm during Lift. These estimates interpolate between pre-command positions and cannot establish actual clearance. The physical elbow reached only 10 of 24 requested ticks in the [18:04 trial](../output/mt01-wrist/manual-check/mt01-v2-2p25533g.json), then fell 84 ticks on release. The [stock Lift entry](../guidance/track1_robot_console/scripts/robot_console.py#L473) calls [LeRobot configuration](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/robots/so_follower/so_follower.py#L144-L146), which cycles torque. No physical movement limits or fault handling changed.

Reproduce the latest comparison without connecting any device.

```sh
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.auto_lift_sim --ticks 2217 1196 2782 2803 2139 2380 \
    --settle-ticks 2215 1015 2892 2825 2139 2380 --fitted --compare-path
```

## Physical preflight and feedback replay · 19:04–19:10

The [first reading](../runs/console-v2/lift-preflight-190426.json) matched the book-supported position. After removal, 156 consecutive samples were stable. The [live policy check](../runs/console-v2/lift-clearance-policy-check-190617.txt) saw the red cube in 5/5 pairs with the calibrated left-mounted wrist input, with 9.8 ms maximum skew. It computed one proposal with zero motor writes. An independent catch was no longer visible. The arm previously dropped after a fault and stopped against itself.

The [physical controller checks](../runs/console-v2/lift-controller-check-190642.json) rejected the shoulder-only Reset, the single-step test and the older full controller at this pose. The broad course start check passed. The older full controller's five-tick start tolerance and [strict course Reset intervals](../runs/console-v2/lift-start-compatibility.json) are disjoint at base rotation, shoulder lift and wrist bend. Manual adjustment cannot make both checks pass. No hardware start limits were changed.

The [offline controller comparison](../scripts/replay_lift_control.py) now accepts a strict course Reset reference separately from the older physical start. With the local tracking controller, [the previous 17:57 reference](../runs/console-v2/feedback-1757-limits.jsonl) and [four more starting poses](../runs/console-v2/feedback-reference-comparison.jsonl) all hit the same wrist bound before jaw closure. Both the fitted and course angle conventions were tested at each pose. In all ten cases, the last wrist goal was 91.956° and the controller rejected the proposed 92.044° step. Peak tracking lag in simulation was seven ticks. The controller now reports the affected joint and threshold on rejection.

In the comparison without the local step limiter, the fitted replay of the 17:57 pose lifted 50.62 mm and peaked at 84.477° wrist bend. Its largest single shoulder, elbow and wrist command changes were 36, 28 and 34 ticks. The local controller permits at most two ticks per update. This difference changes the closed-loop trajectory. The successful replay does not validate the physical controller.

A [simulation-only timing comparison](../runs/console-v2/feedback-cadence-comparison.jsonl) varied the number of control updates between policy predictions at the same 17:57 reference. Predicting every one or two steps triggered tracking stops on the wrist or shoulder. Every ten or fifteen steps produced a rejected target. None of the four variants grasped the cube. The physical prediction interval and all movement limits remain unchanged.

## Continuous Reset to Lift · 18:56–19:02

The [read-only physical check](../runs/console-v2/handoff-start-185631.json) showed 157 identical samples. All stored goals matched the encoders. The gripper and wrist stayed over the book and the operator confirmed contact under the forearm. The [live course input check](../runs/console-v2/handoff-policy-check-185648.txt) located the cube in both views in 5/5 pairs, with maximum receipt skew 32.4 ms. It evaluated the first target without issuing it. The left-mounted camera used its lens calibration and the home wrist adapter, with no horizontal flip.

The [forearm height calculation](../runs/console-v2/handoff-forearm-descent.json) checked all 4,692 shoulder and elbow tick pairs within strict Reset. The other four joints do not change the hinge heights. Both kinematic models place the nominal elbow about 24 mm lower and the wrist hinge about 14 mm lower. Even the smallest modeled drops are 18.0 mm and 5.82 mm respectively. These are hinge displacements, not measurements of the book or of required clearance at the contact point. The current supported rest conflicts with the downward reset path. The earlier tests established elbow response over two ticks, without establishing tracking over the full motion.

The [v2 controller](../guidance/track1_robot_console/scripts/robot_console.py) calls the follower's `configure()` on entry to Lift. The installed LeRobot follower disables torque inside that call. The [simulator](../scripts/auto_lift_sim.py) now keeps one simulated follower open from `Controller.home` through the course `lift_loop.run_lift`. It verifies strict Reset, checks the hold before dispatch, and closes the virtual bus at the end. No stock package files or physical configuration were changed. This continuous handoff is simulation-only.

All four replays began at the 18:56 encoder readings and used a virtual table **without the book**. Both angle conventions used the same calibrated wrist view and learned adapter. The fitted case applies a separate geometric correction to observed and commanded angles inside the simulation.

| Simulated transition | Course angles | Fitted angles |
|---|---|---|
| 43 Reset steps, then immediate handoff | [Timeout, no grasp](../runs/console-v2/handoff-1856-native/result.json) | [Timeout, no grasp](../runs/console-v2/handoff-1856-fitted/result.json) |
| Reset and settle to the recorded 17:57 reference, 61 steps total | [Timeout, no grasp](../runs/console-v2/handoff-1856-native-settle-1757/result.json) | [50.98 mm lift at step 153](../runs/console-v2/handoff-1856-settle-1757/result.json) · [video](../runs/console-v2/handoff-1856-settle-1757/lift-250.mp4) |

The simulator verified six strict Reset matches and continuous simulated hold in every replay. The successful result depends on the selected reference and fitted angles in these trials. It does not validate physical tracking, clearance or recovery on loss of torque.

## Physical stationary hold and elbow response · 18:41–18:53

The book became visible under the arm after the first camera check. The new [10-second readback](../runs/console-v2/supported-184104.json) showed 157 identical readings. The first [stationary test](../runs/console-v2/supported-hold-184129.txt) stopped on an invalid gripper status packet. All [7,200 subsequent torque-off reads](../runs/console-v2/supported-feedback-184212.json) succeeded. The [next hold](../runs/console-v2/supported-hold-184246.txt) stopped on a 10.7 V gripper reading after 6.49 s. The [instrumented hold](../runs/console-v2/supported-hold-184606.txt) completed after 11.13 s with zero displacement across all axes and [709 feedback packets per motor](../output/mt01-wrist/manual-check/hold-feedback-j8z__e05.json).

The [operator-held elbow diagnostic](../scripts/bench_lift_tracking.py) used a fixed eight-tick upward step, the maximum lead used by the local Lift controller. The other five targets held their measured positions. Speed 50 and RAM effort cap 100 were unchanged.

| Test | Elbow start → target → observed, ticks | Result |
|---|---|---|
| [18:48 first step](../output/mt01-wrist/manual-check/tracking-check-0yll2oaa.json) | 2783 → 2775 → 2781 | Reached the final measured position at 0.157 s. A gripper reading of 10.8 V ended the subsequent hold after 4.43 s. |
| [18:53 repeat](../output/mt01-wrist/manual-check/tracking-check-kkrdyiyt.json) | 2781 → 2773 → 2779 | Reached the final measured position at 0.206 s. The operator ended the hold after 12.63 s. Three one-sample gripper dips to 10.7, 10.7 and 10.8 V each recovered to 12.0 V on the next sample, 16.5–16.7 ms later. |

[Both traces](../runs/console-v2/supported-tracking-comparison.json) showed two ticks of upward motion (0.18°) and six ticks of residual error (0.53°). None of the other five joints moved. The elbow raw load settled at 56. This missed the two-tick residual tolerance chosen for this diagnostic. The local continuous controller's feedback check accepted the observed lag in offline replay, but neither trial established the ten ticks of upward movement used to confirm startup. The final pose is four ticks from the original hold at the elbow, outside this one-pose diagnostic's two-tick entry tolerance.

### Voltage handling

The 11.0–12.8 V test window comes from local code. The six [programmed voltage limits](../runs/console-v2/tracking-registers-185013.json) read 4.0–14.0 V. Those register values do not identify the acceptable supply range for this installation. The [torque-off series](../runs/console-v2/gripper-supply-184423.csv) showed brief variations at both the wrist and gripper. The source of the fluctuations is unconfirmed.

Only the verified stationary phase of this elbow test permits isolated gripper readings of 10.7–10.9 V lasting under one second. A larger deviation, sustained dip, movement during the dip, temperature error, servo fault or failed packet still stops the test. The normal voltage checks apply throughout startup and motion. The separate stationary launcher, policy and firmware limits are unchanged. A 7 V stop was tested on a simulated bus only.

## Unfolded arm · 18:34–18:38

The [10-second physical readback](../runs/console-v2/unfolded-183434.csv) showed 157 identical samples at 2217, 1195, 2787, 2803, 2139, 2380 ticks. All [drive status flags](../runs/console-v2/unfolded-183434.json) were clear. The stored shoulder goal differed by −180 ticks and the elbow goal by +81. Do not enable the retained goals. A subsequent read after the reported supply disconnect still measured 11.9–12.1 V on all six drives. Neither robot camera showed the support surface under the forearm. A fault during the previous upward test caused immediate torque release, so a catch must already be in place before a powered check.

The [live v2 Lift check](../runs/console-v2/unfolded-policy-check-183639.txt) passed. The red cube was on target and visible at the left wrist in 5/5 pairs, with 31 ms maximum skew. All six joints passed course Start. The shoulder, elbow and wrist bend missed strict Reset. The first proposed elbow change was −2.32° (−27 ticks after conversion), outside the isolated test's accepted raw request of −26 to −20 ticks. Its maximum travel remains 24 ticks. No policy target was issued to the physical arm.

In simulation the [isolated elbow motion](../runs/console-v2/unfolded-elbow-sim-1834.json) cleared initial contact in the native model and showed no sampled contact in the fitted model. The [course Reset](../runs/console-v2/unfolded-reset-1834.json) showed possible gripper–shoulder contact in both models. [Keeping the jaw fixed](../runs/console-v2/unfolded-constant-jaw-reset.json) en route to the 17:30 pose avoided sampled contact and met strict Reset in the fitted model only. These simulations do not validate real clearance or motor performance.

The [stationary startup check](../scripts/hold_home_pose.py) now monitors the same six seeded targets for at least five seconds after successful startup, then waits for support confirmation and a separate shutdown key. Early release during startup, a fault, or an emergency stop can cut torque immediately. A [real-time mock bus test](../runs/console-v2/stationary-hold-mock.json) showed the prompt after 5.002 seconds with 403 total feedback samples and one hold goal per joint. The later physical hold also passed.

## Motor positioning before Lift · simulation only

I replayed the [folded pose](../runs/console-v2/book-registers-1817.json) in SAPIEN using the course v2 Reset in degrees. The local physical reset check rejected the starting elbow margin of three ticks. These tests sent no commands to the arm and did not call the policy.

| Simulated sequence | Result with fitted angles and separate collision shapes for the fixed finger and camera mount |
|---|---|
| [Course Reset](../runs/console-v2/folded-reset-split-contacts.json) | Reached strict Reset. The gripper touched the simulated table at four samples and the shoulder at four others. The [original collision shape](../runs/console-v2/folded-reset-contacts.json) also showed both kinds of contact. |
| [Elbow only](../runs/console-v2/folded-elbow-only-split-contacts.json), then [course Reset](../runs/console-v2/folded-elbow-first-reset.json) | The elbow moved 20 of 24 requested ticks. The initial contact cleared, then gripper and shoulder contact returned at four samples during Reset. Strict Reset passed at the end. |
| [Keep the jaw target fixed during positioning](../runs/console-v2/folded-constant-jaw-reset.json) | Interpolated the other five joint targets toward the 17:30 hold over 60 steps and settled for 10. Simulated table contact at the initial hold and step 2. No further contact was sampled. All six joints met strict Reset before the course controller requested any travel. |

These are samples at command boundaries. The simulator cannot establish continuous clearance or predict tracking under the real motor limits. The fitted model settled within one tick of the recorded pose. With native course angles, simulated contact displaced the elbow 58 ticks before any command in the split-shape model. Every native sequence missed strict Reset. The fixed-jaw approach is a simulation candidate only. No physical start checks were changed.

## Upward tracking preflight at 18:10–18:12

The [12-second physical readback](../runs/console-v2/upward-rest-1811.csv) showed 189 identical six-axis readings with all torque flags off. The elbow remained at 2966 ticks, three below its upper limit of 2969. The arm was resting on itself. The local start check requires more than 20 ticks of clearance at every joint. The powered upward trial stopped at preflight. No goal or configuration writes were issued.

The [register readback](../runs/console-v2/upward-registers-1812.json) showed 11.9–12.1 V with motor torque disabled. The elbow still stored 2868 as its goal, 98 ticks (8.62°) above its measured position. The wrist goal differed by 23 ticks. All temporary limits read 100. No drive reported a fault. A stable folded rest gives no evidence that the elbow can track an upward goal or that a separate support will catch a drop. Leave motor power disconnected during any support setup. Do not enable the retained goals.

The [local Lift hold](../scripts/lift_pause.py) now checks the measured pose for at least five seconds before [prompting for support confirmation](../runs/console-v2/hold-prompts.png) on a normal stop. It never schedules a timed release. Stay outside the workspace and confirm the existing mechanical support visually. A tracking fault like the one at 18:04 bypasses this hold. The change has only been tested offline. It leaves the original course package and the near-limit block intact.

## Physical reset and policy test at 17:57–18:04

The [17:51 recording](../runs/console-v2/rest-observation-1751.csv) showed 156 identical readings. Only the shoulder missed strict Reset, by 0.11°. The operator confirmed support and at least 10 mm of clearance below both fingertips. The [supervised reset](../scripts/reset_lift_shoulder.py) used the course v2 reset loop for the shoulder alone. It bounded the single request to eight ticks, issued two-tick increments at speed 50 and RAM limit 100, and stopped when measured positions met the course limits. All other motors remained off. This was a targeted correction from a specific near-home pose. The standard six-axis Reset would also open the gripper.

| Time | Recorded result |
|---|---|
| 17:57 | [Shoulder reset](../output/mt01-wrist/manual-check/shoulder-reset-lc06bmu0.json) advanced the shoulder reading from 1013 to 1015 ticks (0.18°). All 100 torque-off samples matched [strict Reset on all six axes](../runs/console-v2/reset-display.png). |
| 17:58 | [Live cameras and encoders](../output/mt01-wrist/manual-check/live-inputs-uc9tcjaq.json) produced 390 policy targets over 29.22 seconds with zero motor output. The red cube was visible in both views in 5/5 pairs. Elbow proposals reached −12.16° by call five while the arm was stationary. |
| 17:59 | [Stationary hold](../runs/console-v2/supported-after-reset-1757.txt) from 2216, 1015, 2892, 2826, 2139, 2380 ticks. Zero measured movement across 37 hold and 16 torque-off samples. |
| 18:02 | [Stopped before travel](../output/mt01-wrist/manual-check/mt01-v2-vvm2pfpc.json). The controller applied 150 during the hold and rejected the raw −25 elbow and +16 wrist proposal. It restored 100. The isolated path now caps the elbow at 24 ticks before checking the pair and validates the fresh target before changing the limit. The multi-joint checks are unchanged. |
| 18:04 | [Isolated elbow test](../output/mt01-wrist/manual-check/mt01-v2-2p25533g.json) requested 2892 → 2868 with temporary limit 150. It reached 2882 (10 of 24 ticks, 0.88° upward). No other joint moved under power. After torque release the elbow reached 2966 (84 ticks, 7.38° downward). |

The elbow first moved at 0.277 s, reached its final powered reading at 0.504 s and cleared its moving flag at 0.536 s. Its position stayed at 2882 through the final powered sample at 0.650 s, 14 ticks short. Raw load peaked at 150 and settled at 120. This weakens the case for a timeout alone. The 100 and 150 trials used different starting poses, so this comparison cannot isolate the effect of effort. No calibration or EEPROM changes were made.

After shutdown the first five elbow readings were 2882, 2904, 2950, 2965 and 2966 ticks. The last 96 readings were identical. The final pose was 2216, 1014, 2966, 2803, 2137, 2380. It passes the broad course Start check but only three strict Reset limits. The [virtual course Reset](../runs/console-v2/virtual-settled-1804.json) from that pose took 17 commands. Both jaw models predict possible table contact. The [read-only guide](../Check%20Supported%20Pose.command) now shows acceptable ranges instead of a historical target and flags the same 20-tick margin as the local hold. The [supervised launcher](../Supervised%20Lift%20Reset.command) rejects this resting pose without writing.

Before any further powered testing, the setup needs an independent catch that arrests a loss of torque before the arm folds onto itself, inspection of the elbow and support with power disconnected, and a stable in-range pose with clearance. Confirm upward tracking and controlled shutdown before the multi-joint policy. No further effort increase or retry was made after the drop.

### Physics replay from the successful reset

Both simulations started at 2215, 1015, 2892, 2825, 2139, 2380 with zero reset travel and a simulated cube at 250 mm depth. [Native course angles](../runs/console-v2/reset-1757-native/result.json) timed out after 390 steps without a grasp. [Fitted angles](../runs/console-v2/reset-1757-fitted/result.json) first requested closure at step 90 and achieved a 50.83 mm lift at step 106. [Simulation video](../runs/console-v2/reset-1757-fitted/lift-250.mp4). The fitted observation and action correction was confined to the simulator.

## Follow-up at 17:44

The [ten-second read-only series](../runs/console-v2/rest-observation-1744.csv) contains 156 identical six-axis readings. All six torque flags were off. The elbow read **2970 ticks**, one above the stored maximum of 2969. This was 55 ticks (4.84°) beyond the 17:35 reading and 117 ticks (10.29°) from the earlier supported hold. There was no recorded motion during these ten seconds. The earlier change occurred between observations. The checks cannot establish whether the encoder is at a mechanical stop.

The [17:44 pose comparison](../runs/console-v2/rest-observation-1744.png) shows four axes within the strict course reset range. Both arm models predict possible table contact at this pose, with minimum signed jaw heights of −22.39 mm and −0.46 mm. Actual clearance requires inspection. A separate camera-only test passed on 5/5 pairs, with maximum receipt skew 22.6 ms. These follow-up checks issued no motor writes.

Leave powered Reset and Run paused. Before the next powered test, check mechanical support, elbow travel and the saved endpoint with motor power disconnected. Recheck a supported pose within calibration with the read-only guide. Torque-off feedback alone cannot establish electrical isolation.

## Earlier tests through 17:35

| Test | Result |
|---|---|
| [Course console v2](../guidance/track1_robot_console/) | All 12 package files matched `track1_robot_console_v2.zip`. Reset, Check and the 45-second Run completed with recorded video and virtual followers. The run issued 919 virtual targets. |
| Live input check | All six torque flags off, all six initial goal registers zero. Red on the Lift target and visible at the wrist in 5/5 pairs. Maximum receipt skew 8.7 ms. |
| [Stationary policy loop](../output/mt01-wrist/manual-check/live-inputs-5alynhyw.json) | 390 targets over 29.223 seconds, about 13.3 Hz. No motor output. With unchanged state, elbow proposals reached −11.96° relative to the measured pose by call five. |
| Supported hold | All six axes matched strict Reset. The local hold seeded goals from measured encoders. No change across 37 hold samples and 16 post-release readings. |
| [Isolated elbow test](../output/mt01-wrist/manual-check/mt01-v2-kzkzo2x4.json) | The operator held the local button. Only the elbow received a travel command, from 2853 to 2829 ticks, at speed 50 and temporary limit 100. All 41 post-command readings remained at 2853. Torque off verified on all axes. |
| Later readback | The operator observed settling against the support with power off. The follow-up test rejected the changed pose. It never applied the proposed temporary elbow limit of 150. |

Load reached 100 at 0.2102 s and remained there through the last elbow sample at 0.6628 s. The moving flag cleared at 0.4856 s. Velocity stayed zero, current peaked at 6 raw units, voltage was 11.9–12.0 V, temperature 28–29 °C and status zero. The load plateau matches the configured limit numerically. These raw values do not measure delivered joint torque. The trace gives little support to a timeout alone explaining the stall. Available effort, friction and mechanical interference still need to be distinguished.

## Pose and recovery

[17:35 comparison](../runs/console-v2/settled-pose.png) · [17:44 comparison](../runs/console-v2/rest-observation-1744.png)

Values below use `home_right` encoder ticks. The [Lift configuration](../configs/lift_home_right.json) gives the nominal angles and tolerances. The tight match to the previous hold is a local diagnostic check, separate from the course's ±3° or ±3 percentage point reset tolerance.

| Joint | Supported at 17:30 | Settled at 17:35 | Change | Strict reset after settling |
|---|---:|---:|---:|---|
| Shoulder pan | 2219 | 2220 | +1 | Pass |
| Shoulder lift | 1023 | 1017 | −6 | Pass |
| Elbow flex | 2853 | 2915 | +62 | Fail |
| Wrist flex | 2821 | 2789 | −32 | Fail |
| Wrist roll | 2139 | 2139 | 0 | Pass |
| Gripper | 2380 | 2381 | +1 | Pass |

The virtual course Reset from the settled pose used 15 commands. The [jaw geometry check](../scripts/lift_reset_path.py) estimated minimum clearance of −6.62 mm using the console angles and +16.94 mm using the fit. The disagreement leaves actual clearance unresolved. Keep motor power off until the arm has an independent support that catches a loss of torque without obstructing travel. Check clearance, stable support through power loss and upward tracking before any multi-joint run. The [previous drop](mt01-manual-check.md#downward-response-and-release) explains why the immediate encoder samples alone are insufficient.

The [read-only guide](../scripts/lift_home.py) has a `--supported` mode for comparing encoder readings with strict course limits. It requires live encoders with torque off and cannot move the arm. It cannot verify physical support. The local single-target test still requires an operator-held button. The stock v2 Run calls follower configuration, enables torque and sets a gripper maximum of 1000. It does not implement the local supported startup or elbow tracking checks.

## Reproduce the offline tests

Use the [home MT-01 wrapper](../scripts/mt01_course_policy.py) with **Normalized** cleared or `--no-normalized`. Both home wrappers expect five angles in degrees and jaw opening in percent. Lift uses the right follower's `wrist` stream even with the lens on the left side of the bracket. Keep the USB view unmirrored, rectify it with the calibrated intrinsics and use the [home wrist adapter](mt01-wrist.md). A horizontal flip failed to compensate for the changed viewpoint in [earlier paired tests](mt01-home-to-ta.md#wrist-camera-check).

Run from the repository root with the local checkpoint, calibration files and fitted wrist weights. The recorded-video console also needs PyAV. This Mac has a cached PyAV wheel, detailed in the [environment notes](mt01-manual-check.md#course-console-on-the-home-mac). The live home path uses FFmpeg separately. The installed LeRobot is 0.6.1 and the package lists 0.7.0.

```sh
export PYTHONPATH="$PWD/src:$PWD"
py=scripts/h0/.venv/bin/python
console=guidance/track1_robot_console/scripts/robot_console.py
cached_av="$HOME/.cache/uv/wheels-v8/pypi/av/19.0.2-cp312-abi3-macosx_14_0_arm64"
if [ -d "$cached_av/av" ]; then export PYTHONPATH="$PYTHONPATH:$cached_av"; fi
for operation in reset check run
do
    "$py" "$console" scripts/mt01_course_policy.py --headless --simulate \
        --no-normalized --task lift --operation "$operation" --log-dir runs/console-v2 || break
done
```

Each recorded operation starts a new virtual follower. Use the SAPIEN comparison below for a continuous Reset → Run in one scene with a dynamic cube and simulated cameras. Both trials started at the measured 17:30 pose. Reset required zero travel. The local evaluator limits these comparisons to 390 physics-control steps. V2 also imposes its 45-second wall clock limit.

```sh
export PYTHONPATH="$PWD/src:$PWD"
py=scripts/h0/.venv/bin/python
"$py" -m scripts.auto_lift_sim --ticks 2219 1023 2853 2821 2139 2380
"$py" -m scripts.auto_lift_sim --ticks 2219 1023 2853 2821 2139 2380 --fitted
```

The native console angles timed out after 390 steps without a grasp. The fitted-angle trial first requested closure at step 178 and lifted the cube to 50.99 mm at step 193. [Simulation video](../runs/console-v2/fitted-current/lift-250.mp4) · [Numeric result](../runs/console-v2/fitted-current/result.json). The fitted reference changes policy input and output in simulation only. The physical calibration and model weights are unchanged.
