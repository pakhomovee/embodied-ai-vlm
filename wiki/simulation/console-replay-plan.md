# Simulator plan after inspecting the December console

[Phase 2 camera timing, usage and verification](camera-timing.md)

[Phase 0 and 1 implementation, results and remaining errors](arm-geometry.md)

[Timing and board measurements](ta-session-audit.md) · [Demo frame counts](../../experiments/records/camera-diagnostic/frame-reuse.csv) · [Diagnostic replay](diagnostic-replay.md)

## Provenance and confidence

The supplied scripts.zip SHA-256 is d04f175337219735046f1f1bd0b29461d2df40467a7b33a7f77d14ee0757f364. Its camera_monitor.py, lift_loop.py and console_simulation.py match the repository console copies byte for byte. Its robot_console.py and policy_adapter.py differ. All 17 logged hardware runs used degrees and the team wrapper. Their operation_started events lack the five view and lighting fields always emitted by the supplied robot_console.py lines 585–596. The repository version's event schema matches. The exact deployed revision, active profile, wrapper policy and exposure settings remain unconfirmed. The ZIP has no calibration/camera_views.json. Do not select settings by filename or launch defaults alone.

## Reconstruct the observation path

1. camera_monitor.py lines 18–36 and robot_console.py lines 212–238 request V4L2 640 × 480 at 30 FPS with a one-frame driver buffer, MJPG overhead and YUYV wrists. Each thread overwrites its latest frame after read(). Requested settings are unverified. The timestamp is host read completion. The policy does not wait for a fresh exposure or a synchronized triplet.
2. robot_console.py lines 352–402 selects latest frames, rejects missing samples or age over 400 ms, prepares images, converts BGR to RGB and reads joints. camera_age before measured describes the input. The subsequent check before sending verifies availability and leaves the pending action unchanged. The GUI polls independently at a requested 15 ms interval and caches by source timestamp and display parameters. The console's --simulate path loops prerecorded videos independently of actions.
3. The supplied version can remap the front image from tape or board coordinates, stretch margins, apply lighting and sharpening, and optionally zoom wrists around a fingertip. Wrist denoising and cast correction are per frame. A front-only profile does not zoom wrists. Keep raw, console-prepared and policy-adapter outputs separately inspectable. Do not encode image warps in the physical camera mount.
4. Lift uses a full 1/30 s wait after inference and send. Stack and Sort budget processing against the 1/30 s tick. The two Sort arm writes are sequential. Model observation selection, measured state and send as distinct events. Logs contain no exposure timestamps.

## Timing evidence

For each runs.csv interval, take every camera_age event from the raw JSONL in order. Subtract the reported seconds for each stream from the log event time. Difference successive estimates within each run and retain positive intervals above 1 ms. Sort medians were 99.84 ms overhead, 44.17 ms left and 44.24 ms right. Wrist intervals cluster around 44 and 88 ms. These include freshness polls and can miss arrivals. Use the preceding input poll alone for policy reuse. At the two Sort runs' logged steps the top repeated 65.62%, left 44.41%, right 44.56%. The implied 10.3 and 16.7 Hz are effective different inputs per second at a nominal 30 Hz control rate. A fixed camera period cannot reproduce the observed variation. Median input-poll to measured-event gaps were 1.29 ms Lift, 1.28 ms Stack and 2.47 ms Sort. They include image preparation, bus reads and logging.

## Work order and release checks

1. **Freeze the baseline and calibrate arm geometry.** Maintain separate demo and station models. First establish which coordinate space each observation belongs to. Per-image board registration precedes wrist fitting. Use 21.12 mm grid pitch and individual tape strips. Constrain link lengths and joint zeros with overhead arm landmarks, jaw and board edges. Test whole excluded postures. Compare the fixed mount against the current 26–54 px misses. Keep physical offsets unchanged when underdetermined. The supplied local left home override is conditional on a calibration signature. Both Sort runs started near 14.98%, while the checker capture read 2.86%. Never infer jaw gap from either percentage alone. The gripper calibration JSONs referenced by gripper_openings.py are absent.
2. **Implement asynchronous replay.** Prioritize synchronized and exact logged schedules. Keep each stream's last image until a new availability event. Use continuous timestamps and physical state history, without forcing a fresh render each control step. Use a separate, explicitly unknown exposure-to-host delay parameter. Replay joint and send times separately. Derive stochastic schedules from joint sequences of events across streams, retaining correlations and repeated streaks. Verify every recorded selection and action timestamp, then compare reuse rates, age tails and cross-stream skew on excluded runs. Keep training video similarity a separate statistic because AV1 obscures raw repeats.
3. **Validate lenses and processing.** Compare pinhole and radial candidates including f = 1,200.5 px and k1 = −0.495. Test native images first, then isolate console transforms and wrapper transforms. Check whether a mapping fits tabletop points but displaces elevated fingers. Score cube centers, boundaries, jaw silhouettes and calibration corners on excluded examples. Avoid double correction. No left checker was visible.
4. **Reconstruct motion and tune contact.** Fit actuator response to actual sent targets and subsequent readings. Reconstruct cube pose with camera-specific time and visibility, carrying uncertainty over occlusions. Reserve independent views for checking motion. Only then fit contact and friction. Compare approach, closure, lift, slip and release without image-driven cube corrections in policy runs.
5. **Evaluate policy sensitivity.** Hold scene seeds and initial poses fixed. Toggle timing, image processing, lens and physics independently. Report action disagreement and simulated outcomes. Hardware logs do not establish task success.

Phases 0 through 2 have opt-in implementations. The default camera schedule remains synchronized.
