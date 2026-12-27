# Home Copy • single-arm SO-101 simulator

Use [the pilot profile](home-copy-phone.md) with `--pilot` for calibrated overhead projection, wrist lighting and refined physics. Both cameras support optional delayed delivery in Python.

See [the finger flex audit](home-copy-jaw.md) to compare the moving jaw against the wrist video at the same encoder reading.

Use [the refined profile](home-copy-refined.md) with `--refined` for the updated encoder, fingertip and cube models and the release analysis.

For calibrated motor response and a compliant finger, see [Home Copy dynamics and replay results](home-copy-dynamics.md). Use `--physical` for this profile.

Use **Home Copy** for the bonus task. One arm inspects a reference through its wrist camera and has eight loose cubes to reproduce it. This scene provides physics, camera observations and a symbolic build format. You supply the perception model, controller and success check.

![Simulated home station with a reference tower and two groups of supply cubes](simulation/figures/home-copy/overview.png)

## Switch from the TA simulator

Run these commands from the repository root with `uv`, Python 3.12 and a working Vulkan driver. On macOS install MoltenVK once with `brew install molten-vk`. See [graphics setup](../README.md#simulation-smoke-test). The default scene needs no robot, camera, videos, FFmpeg or policy checkpoint. Initial dependency installation may need network access.

```sh
uv sync --locked
uv run --locked python -m scripts.home_copy_sim --inspect --view
```

This replaces the viewer command `python -m scripts.view_ta --task sort` for this task. Leave the TA profiles as they are. [MT-01 home Lift and Stack](home_simulator.md) uses an earlier camera setup.

| If you used the TA setup | Use this for Home Copy |
|---|---|
| TA station selection and task flags | Run `scripts.home_copy_sim` and choose a reference with `--pole` or `--build`. |
| Two-arm or normalized policy vectors | Send six absolute follower values to `HomeCopy.step`. Convert your controller output to degrees and jaw percent first. |
| Course front and wrist streams | Read `phone` and `wrist` from `observe()`. The raw phone is sideways, with the chair on the left. |
| TA control clock and optional learned motor response | Advance the 240 Hz physics clock explicitly. Home Copy already applies its own drive calibration. |
| Environment reset, rewards and termination | Create a fresh `HomeCopy` per episode. The caller decides when to stop and how to score a build. |

After setup, double-click [Home Copy Simulator.command](../Home%20Copy%20Simulator.command) on the Mac. It starts with the wrist looking at a four-cube reference. Use **1** for orbit, **2** for the unmasked phone, **3** for wrist, **WASD** to rotate, **+ / −** to zoom and **Q** to close. The viewer is for inspecting a settled scene. It opens no serial or camera devices.

[Scene](simulation/figures/home-copy/overview.png) · [Inspection](simulation/figures/home-copy/inspect-wrist.png) · [Six levels](simulation/figures/home-copy/six.png) · [Eight-cube build](simulation/figures/home-copy/columns.png) · [Masked observation](simulation/figures/home-copy/policy.png)

## Choose a reference

```sh
# Save images and exit without opening a window
uv run --locked python -m scripts.home_copy_sim --inspect --samples 4

# Inspect a six-level tower or an eight-cube structure
uv run --locked python -m scripts.home_copy_sim --view --inspect --pole red green blue yellow green red
uv run --locked python -m scripts.home_copy_sim --view --inspect --build configs/home_copy_build.json
```

The default pole is red, green, blue, yellow from bottom to top. `--inspect` starts in an inspection pose, using a second pose for five or six levels. Without it the arm starts near the pilot resting pose. These initializations do not plan a physical trajectory. `--samples 1` is the fastest lighting option. The default still render uses 32 samples. Omitting `--view` still requires Vulkan.

Look in `output/home-copy-sim/` for `overview.png`, `phone.png`, `wrist.png` and `policy.png`. Inspection files use the prefix `inspect-`. Repeated runs replace previews of the same name. The policy image hides the reference. The viewer's **2** key shows it for debugging.

![Wrist view of the example multi-column reference](simulation/figures/home-copy/columns.png)

The [example file](../configs/home_copy_build.json) follows the [wrist description contract](home-copy.md#wrist-observation-and-copy-contract). Use one to four adjacent columns, chair-left to chair-right, each containing one to six colors from bottom to top. There are two loose cubes per color. A single supported tower could be written as follows.

```json
{"columns":[["red","green","blue","yellow"]],"uncertain":false}
```

Validate a proposed description with `uv run --locked python -m scripts.home_copy_plan red green blue yellow < configs/home_copy_build.json`. The output gives symbolic placements in level order. An uncertain description, gaps or excess inventory cause an error.

## Use from a controller

```python
from so101.simulator.home_copy import HomeCopy, INSPECT, bonus

sim = HomeCopy(bonus(["red", "green", "blue", "yellow"]), start=INSPECT)
sim.step(ticks=240)
obs = sim.observe(samples=4)
target = obs["state"].copy()
target[0] += 2
sim.step(target, ticks=10)
next_obs = sim.observe(samples=4)
```

The six entries are pan, shoulder lift, elbow flex, wrist flex and wrist roll in follower degrees, then jaw opening in percent. Commands are absolute. Each tick advances 1/240 s. The last target stays active between sends. Observations contain RGB uint8 phone and wrist images, joint state and simulation time in seconds. The policy phone masks the reference footprint and its projected height. Shadows outside the rectangle can provide indirect cues. Use `sim.render("phone")` for diagnostics or `sim.render("overview", samples=32)` for a studio view. One sample gives fast hard shadows. Multiple samples integrate the ceiling light and smooth the lighting ratio. For a fresh episode construct a new instance.

Both camera arrays are height × width × 3. `step(target, ticks=10)` advances 41.7 ms and returns the joint state. Call `observe()` separately for images. When testing recognition, feed the model the wrist image and masked phone only. Keep the answer JSON and simulator cube poses outside the policy inputs. For custom builds in Python use `bonus(columns=report["columns"])` after validating the report.

## Geometry, materials and assumptions

- Coordinates use millimetres from the middle of the clamped edge. Positive X goes into the table and positive Y points chair-left. The copy and reference centers are (235, 0) and (370, 0). The top spans 600 mm in X. The 800 mm lateral extent outside the image, underside, room and chair are approximate.
- [Material extraction](../scripts/bake_home_copy.py) uses native frames from IMG_0180.MOV at 11 and 71 s and IMG_0182.MOV at 25 and 31 s. It rectifies samples of laminate, print lines, servo housings, PCB, wood, tape and block faces. Colors and contrast are adjusted to the overhead view. The empty calibration frame provides actual marks, bars and scuffs. All scenes use one laminate map with five black squares and two black bars. The historical videos still show the temporary white guides. Run `.venv/bin/python -m scripts.bake_home_copy --movies ~/Downloads` with the original movies and `runs/home-copy/20261227-115226-254034/{layout.json,raw.png}` to regenerate the PNGs.
- The [scene](../src/so101/simulator/home_copy.py) uses the project URDF, mirrored wrist carrier, split jaw hulls, existing home offset estimates rounded to 0.01°, calibrated jaw travel, link-mounted cables and board. The visual bevels on the 29 mm blocks surround box collision shapes. Tape is flush. Cable bends and clamp details are visual. The rear wall and table collide. Blocks are independent rigid bodies throughout. No grasp attachment, scripted release or recorded cube trajectory is used.
- [Settings](../configs/home_copy.json) include the assumed wood density of 550 kg/m³ (13.4 g per block), friction, motor drives, effective 45 ms command delay and light direction. Drive stiffness and delay were compared on the free motion and red, green and yellow trials. The delay combines with motor response and the sampled control interval. These are effective parameters. Weighing a cube and measuring sliding friction would improve their physical interpretation.
- The phone uses a nominal 775 px focal length at 1280 × 720 and a pose fitted to five marks. The lens height comes out near 601 mm. The wrist uses the existing home camera transform and radial distortion at 640 × 480. The renderer approximates exposure and soft shadows. The actual wrist view can be substantially darker beneath the arm. The physical loom flexes and the real setup includes clutter outside the table.

## Replay the six included demos

The [Home Copy pilot dataset](../dataset/home-pilot/README.md) includes all six takes. The [replay loader](../scripts/home_copy_replay.py) reads `dataset/home-pilot/` first and falls back to the original `runs/home-pilot/` location for missing takes. Each take needs `episode.json`, `controls.jsonl`, `frames.jsonl`, `initial.png`, `phone.mp4` and `wrist.mp4`. Install FFmpeg for movie export. Take 1 is free motion, 2 red, 3a and 3b green, 4 yellow and 5 blue.

```sh
.venv/bin/python -m scripts.home_copy_replay
.venv/bin/python -m scripts.home_copy_validate
.venv/bin/python -m scripts.home_copy_sim --compare 5 --time 10.8
.venv/bin/python -m scripts.home_copy_movie 5
```

Results go to `output/home-copy-sim/`. Replay uses the installed model. Validation refits separate folds. The comparison shows the recorded and simulated cameras side by side before contact. The movie compares the full transfer. The [blue diagnosis](../scripts/home_blue_diagnosis.py) reproduces the earlier baseline study.

## Checks and troubleshooting

- Run `uv run --locked python -m unittest tests.test_home_copy_sim tests.test_home_copy tests.test_simulation`. The test that replays both green takes skips when both dataset locations are absent.
- If the viewer cannot open a display, omit `--view` and inspect the saved PNGs. For Vulkan initialization errors, verify the driver and run the [graphics smoke test](../README.md#simulation-smoke-test).
- If a replay reports missing files, check the exact take folders. Use the ordinary viewer or still renderer to work without recordings.
- If the supplied configuration changes, rerun the tests and compare against the [baseline settings](../configs/home_copy_baseline.json). Keep a copy of local settings before using `--install`.

## Replay validation

[Grouped validation](simulation/home-copy/validation.json) · [Installed model](simulation/home-copy/replay.json) · [Original results](simulation/home-copy/baseline.json)

The six takes span 211.4 s and 5,308 sends. Replays use the logged send times and the original console's clipped targets. The first measured pose and observed initial cube placement set the starting conditions. Subsequent motion follows PhysX drives and contact. Video timing uses host receipts. The still comparisons separately use interpolated encoder positions with a stationary initial cube, so use them before contact.

The [validation script](../scripts/home_copy_validate.py) reruns the [original dynamics](../configs/home_copy_baseline.json), then fits four models. Each fold excludes one transfer color, including both attempts on green. Free motion is always training data. The installed model uses the blue fold. Run the validation command with `--install` to rebuild it. The simulator needs only the saved configuration at runtime.

The fit estimates shoulder, elbow and wrist tracking residuals from sent poses, pairing each measurement with the last command at least 100 ms earlier. This time shift is used for fitting only. Ridge regression and a half-strength correction bounded to ±2° keep the learned part small. Steady blocked gripper observations estimate the jaw zero offset, capped at ±1° because contact compliance can also affect the readings. All folds reached +1°. No recorded pose corrections are injected into the deployed model. This calibration affects only simulation.

| Take | Original endpoint error | Excluded from fit | Installed model |
|---|---:|---:|---:|
| Red | 2.84 mm | 2.37 mm | 4.61 mm |
| Green miss | 8.56 mm | 4.44 mm | 4.54 mm |
| Green retry | 3.44 mm | 2.80 mm | 2.80 mm |
| Yellow | 2.06 mm | 2.73 mm | 2.56 mm |
| Blue | 9.89 mm | 8.99 mm | 8.99 mm |

Endpoint errors compare simulated XY to the estimated real final cube center. They use segmented color centroids and an approximate 20 mm effective projection height. The installed blue replay ended 19.58 mm from the nominal goal. The five transfer takes have equal weight, including the miss. Mean endpoint error fell from 5.36 to 4.27 mm across folds. Mean absolute arm error fell from 0.543° to 0.468°, and jaw error from 0.800 to 0.536 percentage points.

The pilot informed model selection, including the original physics and correction strength. This is exploratory validation. Blue was excluded from the installed coefficient fit but has already been inspected. The installed model is less accurate on red and yellow than the original. Rotation is also unresolved. Using approximate final top corners modulo 90°, mean yaw error changed from 7.10° to 6.76°, with about 12.5° remaining on blue. The pilot supports preliminary perception and transfer work. It does not validate precision stacking.
