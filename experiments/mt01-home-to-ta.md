# MT-01 at home and at the TA station

**15 December 2026 · One SO-101 · Lift and red-on-green Stack**

[TA checklist](#ta-station-checklist) · [Home setup](#rebuilding-the-home-scene) · [Wrist camera](#wrist-camera-check) · [Stack evidence](#where-stack-failed) · [Offline camera check](#checking-a-recorded-pair)

**Keep the TA camera feed in its native format by default.** Our home experiments produced a working camera model and one successful simulated Stack. The same adjustment failed on four other starts. We have no closed-loop physical results on either station. The [round-10 MT-01 model card](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/blob/d7cf16a4e5343d387ce71b4ab9bde15eb00fc473/README.md) reports 73/100 fresh simulated Stacks. That is a separate evaluation.

## TA station checklist

**Deadlines.** MT-01 used 13 s for Lift and Stack and **45 s for dual-arm Sort**. The updated v2 console gives all three tasks 45 seconds of wall time. Use 45 s for MT-01 Sort simulations and verify the lab console version before scheduling a physical Sort trial. [Sort timing and simulation override](../wiki/simulation/tasks/sort.md#reset-actions-and-scoring)

The main risk is declaring the system ready when it can pick up red but cannot place and release it accurately. Check the following in order.

1. **Verify the adapter offline.** The [project BC entry point](../scripts/dummy_eval.py) loads a different actor format. Use a reviewed MT-01 console wrapper. Compare its outputs with the round-10 decoder on identical saved observations, including a close, hold, release and reset. Verify the task prompt selects Stack. A working simulator loader alone does not establish console compatibility.
2. **Check the actual feeds at rest.** Save synchronized front and right-wrist images and the measured right-arm state. Compare tape intersections, arm orientation, cube size and both jaw tips with course examples. Check for mirrored, swapped, cropped, stale or color-swapped streams. Start with native 640 × 480 RGB. Disable the iPhone crop, turn, plane remap and color gains. Run the [recorded-pair check](#checking-a-recorded-pair) with both cubes visible in several positions.
3. **Check cadence and feedback.** On the target host, time complete control cycles with camera capture, preprocessing, inference and command handling. Log frame age, actual rate, median and p95 cycle time and missed updates. The [v2 console](../guidance/track1_robot_console/scripts/robot_console.py) now allows Stack 45 seconds of elapsed time. The following comparison uses the original 13-second benchmark. The only successful home run used 376 of 390 updates, leaving about 0.47 s at 30 Hz. A slower loop can run out of time. Confirm the follower calibration ID, task-specific home pose and measured opening with the TA.
4. **Stage physical checks with the TA.** Follow the [console readiness and stop procedure](../guidance/track1_robot_console/README.md). Check a supervised center Lift first. Confirm the jaws retain the cube and open cleanly. Then try Stack with separated cubes in both left/right orders and at different depths. Record both streams, timestamps, measured and issued targets, close intent and outcome. Check whether green moves, whether red lands centrally, and whether the jaws clear both cubes. A Lift pass alone leaves placement untested.
5. **Decide on changes using matched starts.** If the native view has an obvious mismatch, correct one measured issue and compare against native on the same starts. Keep separate unseen starts for the decision. Include offsets on both sides, different cube faces, wrist occlusion and realistic loop delays in simulation. Require repeatable released, stable stacks within the time budget before calling the transfer reliable. Revert changes that improve pickup alone. If failures persist after input and timing checks, collect placement and release corrections for the failing states.

### MT-01 interface to verify

- Select `--no-normalized` in v2 so both policy inputs and outputs use degrees. Lift uses ID 0 and Stack ID 1. Both use front then right wrist, RGB uint8, downsampled by area interpolation to 192 × 144. Use the measured state in console joint order, five angles in degrees, opening in percent and the previous binary close intent. Start intent at zero.
- Use observations at ticks −15, −10, −5 and 0, repeating the first observation during warm-up. Predict 30 targets and execute five before replanning. The first five outputs are absolute angles. The sixth is a close logit. Decode positive as close with the [released BinaryGripper](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/blob/d7cf16a4e5343d387ce71b4ab9bde15eb00fc473/gripper.py), using current jaw feedback and the command clock every tick. Limit changes from the previous command, then apply the release bounds.
- Return **one decoded target per console call**. Keep the five-step plan inside the wrapper. The [console adapter](../guidance/track1_robot_console/scripts/policy_adapter.py) drains returned sequences before calling the policy again, which would skip fresh jaw feedback. Reset the plan, history, clock, previous intent and command between episodes.

## Rebuilding the home scene

[Live iPhone guide and arm reference](../wiki/simulation/iphone-alignment.md) · [Measured tape blueprint](../output/pdf/so101-tape-layout.pdf) · [Chair-side dimensions](../output/pdf/so101-tape-layout.png) · [iPhone alignment](../output/pdf/so101-phone-alignment.png)

The original trials used the measured iPhone view and simulated arm, tape, contacts, lighting and wrist view. They used the project camera-link pose and 50° vertical field of view. A later stationary check established which side the home wrist camera sees. The [follow-up wrist experiment](mt01-wrist.md) measured the home lens and estimated its pose from the bracket and a fingertip. The following original results retain their original camera geometry.

| Item | Home setting |
|---|---|
| Overhead | iPhone 16 Pro on the shelf, same 1280 × 720 feed at about 30 Hz. Lens about 655 mm high and 347 mm from the chair edge. Visible width near the board about 482 mm. |
| Print | The 100 mm bar printed at 96 mm. Assume uniform scaling. Use 9 × 6 inner corners and a 22 × 0.96 = 21.12 mm pitch. Outer grid spans 211.2 × 147.84 mm. |
| Base and axes | Rear of base flush to the chair edge, aligned with the initial board center. From that edge, x increases into the table and y to the operator’s left. Chair edge is left in the raw movie and top after rotation. |
| Tape and cubes | Plain 29 mm cubes. Place 20 mm tape across x = 148–168 and 332–352 mm. Side-strip inner edges are 85 mm left and 81 mm right of the base centerline. The 166 × 164 mm clear opening centers at (250, 2) mm. Measure directly on the table. |
| Direct front view | Undistort at the fitted raw intrinsics, take columns 250–789 inclusive, rotate clockwise 90° and resize to 640 × 480. Preserve the shifted principal point. |

We sampled every fifth frame, detected the full grid in 488/527 frames and fitted 17 different views. Raw focal lengths were 991.7 and 982.0 px, principal point (639.6, 355.0) px and radial coefficient k1 = −0.00963. Other distortion coefficients were fixed at zero. Five additional views gave 0.49 px RMS after estimating each board pose. The rendered initial board matched the recorded crop to 0.31 px RMS. This checks image geometry near the table. A raised cube or a moving wrist can still look different. Recheck the pose when the phone moves or the feed changes.

## Wrist camera check

**Follow-up.** The [USB lens calibration and trained adapter](mt01-wrist.md) supersede the initial optical estimate for home experiments. No physical policy test has been performed.

**Keep the home bracket in place.** The home arm and course recordings agree on the side of the fixed finger. In the stationary USB view, the red cube placed just beyond the fixed finger appeared over the left tip. The iPhone showed the board to the left when viewed from behind the arm in the pictured pose. No robot commands were sent. The [updated guide](../wiki/simulation/iphone-alignment.md#check-the-wrist-camera) shows how to repeat this check at the TA station.

In the [Lift clip](../guidance/track1_robot_console/data/eai/lift/videos/observation.images.wrist/chunk-000/file-000.mp4) from 2.00 to 2.60 s, the left tip stays near the same pixel as the right jaw opens. The [real Stack recording](../dataset/lerobot-v3-real-bc-v1/real/stack/videos/observation.images.wrist/chunk-000/file-000.mp4) shows this especially clearly in episode 0. Between frames 85 and 104 (2.83–3.47 s), the logged opening rises from about 22% to 31%. The left tip stays near x = 200 while the right tip moves from roughly x = 300 to x = 490. On the home wrist camera the fixed tip appeared near (260, 310) at 640 × 480, compared with about (200, 410) in the demo. This identifies a framing difference. These single views cannot determine the focal length or full lens pose.

The [default simulator](../src/so101/simulator/cameras.py) uses the URDF camera link. Opening the simulated jaw from 21.6% to 31.3% leaves the **right** tip in place and moves the **left** tip out of view. This is the source of the reversed illustration. It also affects the inputs to MT-01.

We tested the same frozen checkpoint and decoder for 390 control steps on each original start. For the other side we reflected the optical pose across the gripper's local XZ plane and reversed the camera's lateral axis to retain a proper rotation. This moved the lens from y = −38.3 to +38.3 mm. The arm geometry, visible housing, lighting, front camera and physics stayed fixed. The final test also reversed the wrist image columns before policy input. Only the viewpoint was approximated. These trials do not predict the real station's success rate.

| Simulated Stack, five starts each | Original wrist | Other side | Other side with horizontal flip |
|---|---:|---:|---:|
| Course, grasped / completed | 5 / 4 | 0 / 0 | 0 / 0 |
| Home with remap and color adjustment, grasped / completed | 5 / 1 | 0 / 0 | 0 / 0 |

The [paired results](records/mt01-stack-wrist.csv) show a failure before pickup in both modified conditions. The successful home replay below used the original virtual wrist. We retained the native orientation, measured the wrist lens with the 21.12 mm grid, trained a wrist adapter and repeated Lift and Stack in simulation. The exact mount pose and matched physical views at multiple heights still need independent verification. A single horizontal flip cannot recover the viewpoint and occlusions of a lens on the opposite side.

The local simulation scripts under `runs/iphone-sample/calibrated/diagnostics/` are `wrist_side.py` for the jaw comparison, `wrist_test.py` for the alternate pose and `wrist_flip.py` for the flip control. They use the experiment environment described below. The simulation presets and checkpoint remain unchanged.

## Where Stack failed

We replayed the saved commands in SAPIEN at 240 physics ticks per second and checked the joint state, red cube height and final outcome against each trace. Each cell below counts **episodes out of five**. The first five rows reuse the same home placements. The full [course preset](../configs/setup/track1.yaml) uses separate seeds 0–4, other objects, lighting and station geometry. Its result cannot isolate a single cause.

| Stack condition | Grasped red | Held pickup | Released on green | Completed |
|---|---:|---:|---:|---:|
| Home, direct crop | 2 | 2 | 0 | 0 |
| Home, color adjustment only | 2 | 2 | 1 | 0 |
| Home, remapped front | 5 | 4 | 3 | 0 |
| Home, remap and color adjustment | 5 | 5 | 4 | 1 |
| Home, simulated course camera pose and optics | 4 | 4 | 2 | 0 |
| Full course simulation | 5 | 5 | 5 | 4 |

[Per-start evidence](records/mt01-stack-phases.csv) · [Pickup tracker](../src/so101/simulator/pickup.py) · [Stack scorer](../src/so101/simulator/stack_env.py) · [Thresholds](../configs/stack_env.yaml)

“Held pickup” means the grasped cube bottom stayed at least 20 mm high for 0.5 s. “Released on green” counts even brief support after a grasp, with green supported by the table and both cubes clear of the arm. For completion the simulator also requires horizontal center separation ≤5 mm and low motion continuously for 0.5 s. These are local diagnostics. The TA determines physical scoring.

**Grasping improved first.** The home camera centers one workspace. The course camera sees the right arm’s workspace off-center at a modeled height of 407 mm. We mapped the front image into the course view at the cube-center plane, 14.5 mm above the table, and filled missing pixels with a neutral color. This raised grasp count from two to five. A fixed plane cannot reproduce the changing perspective of an elevated gripper. Across three releases onto green, the closest supported offsets were 30.2, 17.3 and 16.5 mm. All exceeded 5 mm.

**Placement remained fragile.** We then adjusted brightness and white balance on both views and brightened predominantly red and green pixels to approximate the course render. The weights and action decoder stayed fixed. On start 4, both cubes began 250 mm from the edge, red 45 mm left and green 45 mm right. After retries, the stack finished at step 376 with a 2.05 mm offset. On start 0 the offset briefly reached 4.63 mm but all criteria held together for only one physics tick, about 4 ms. That run timed out.

The direct home view completed 4/5 Lifts. Changing the simulated camera alone still gave 0/5 Stacks. Even the full course scene missed once, with a best released offset of 6.17 mm. The evidence supports sensitivity to appearance and viewpoint, with a further placement and release problem. It does not isolate a unique cause or establish that a color transform will transfer to real hardware.

## Lighting and shadows

**Use randomized lighting in the next training comparison.** Keep a fixed-light baseline. The [SAPIEN setup](../src/so101/simulator/station.py) already enables directional shadows through the [tabletop settings](../configs/simulation/tabletop.yaml). In a controlled on/off check at the initial course Stack pose for seed 0, toggling shadows changed at least one RGB channel by five or more levels in 41% of front pixels and 82% of wrist pixels after resizing to 192 × 144. This measures a rendering difference, not realism or task success.

With MT-01 frozen, we repeated the five original course Stack seeds. All five summaries matched the original run, including step counts. Then we changed only the light direction from (0.5, 0.6, −1) to (−0.5, −0.6, −1), holding the starting poses and intensity fixed. Completion changed from 4/5 to 5/5. Seed 4 went from timeout to completion in 150 steps. Seed 3 slowed from 186 to 313 steps, about 4.2 seconds longer. This small [paired comparison](records/mt01-stack-lighting.csv) shows sensitivity to lighting. It cannot establish a preferred light direction or the benefit of retraining.

1. Sample the main light direction, brightness, ambient fill and color temperature once per simulated episode. Keep the scene lighting consistent across both cameras and the four-frame history. Let the moving robot cast shadows. Use mild, camera-specific exposure and white-balance changes that preserve the distinction between red and green.
2. Compare the same training budget with fixed and randomized lighting. Include the nominal setup and reserve unseen lighting combinations, objects and starts for evaluation. Track released support, offset, completed stacks and timeouts separately. [Tobin et al.](https://arxiv.org/abs/1703.06907) provide a precedent for visual randomization in localization and grasping. Stack placement still needs its own evaluation.
3. Use the existing [Mitsuba path tracer](../wiki/simulation/gallery.md#render-modes-and-files) offline for soft shadows from large light sources, reflected light and glare on tape. Compare matched frames at the policy resolution, especially around the jaws during release. Add path-traced examples to training only if the comparison reveals consequential gaps and held-out results justify the render cost.

## Checking a recorded pair

[The offline check](../scripts/check_mt01_stack_inputs.py) only reads saved files. It repeats the first observation four times, sets previous intent to zero and uses MT-01’s auxiliary red and green coordinates for the front view. It compares each prediction with the centroid of the largest matching color region. The color masks are independent diagnostics. The policy never receives them.

For each stationary Stack start, save one directory with `front.png`, `wrist.png` and `state.json`. Use normal-color 640 × 480 PNGs and a JSON array with six measured values in [console order](../guidance/track1_robot_console/README.md). Use the actual pair from the same observation. From the repository root, with the [existing environment](../scripts/h0/pyproject.toml) and the pinned model files available, run the following. Substitute the directory holding that observation.

```sh
scripts/h0/.venv/bin/python scripts/check_mt01_stack_inputs.py \
  --pair /path/to/stack-start --out runs/mt01-check/start.csv
```

Inspect the CSV coordinates on the original image, with x rightward and y downward. Look for red/green swaps, a consistent bias, missing regions or positions outside the visible cubes. A missing region can also mean occlusion or lighting. Inspect the wrist image separately. If there is a mismatch, resolve stream roles, RGB order, orientation and timing before adjusting calibration or running a physical trial.

**Recorded baseline.** On [100 archived physical Stack starts](records/mt01-course-inputs.csv), median model-to-color distances were 3.10 px for red and 3.94 px for green. The 95th percentiles were 6.19 and 10.07 px. Use these as comparison values for initial images only. A colored silhouette can differ from a cube’s projected center. This check cannot establish physical placement accuracy, depth or release. In a deliberate error test on episode 0, swapping cameras lost the green region and reversing RGB channels lost the red region.

```sh
scripts/h0/.venv/bin/python scripts/check_mt01_stack_inputs.py \
  --dataset dataset/lerobot-v3-real-bc-v1/real/stack \
  --out runs/mt01-check/course-inputs.csv
```

## Reproduction notes

- The home transformation runs in this order. First, map the cropped front image to the course view at the cube-center plane. Fill uncovered areas with RGB (187, 179, 168). Then adjust both cameras with the following fixed per-channel gains. Apply each row to the original pixel, clamp to 0–255 and convert to uint8. These values were chosen for the simulated home materials.

| Pixel selection | RGB multipliers | Added per channel |
|---|---|---:|
| R exceeds both G and B by more than 35 | 1.60, 1.55, 1.60 | 7 |
| G exceeds both R and B by more than 16 | 1.92, 1.97, 1.14 | 0 |
| Other pixels | 1.20, 1.26, 1.34 | 4 |

- The input check uses the [course recording release](../wiki/data/real-bc.md) and checks hashes for `modeling_so101.py`, `config.json` and `model.safetensors` from [MT-01 revision d7cf16a4](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/d7cf16a4e5343d387ce71b4ab9bde15eb00fc473). Put those files in `runs/iphone-sample/calibrated/mt01/` or pass `--policy-dir`. The tested environment used PyTorch 2.9.1 on CPU.
- Simulation used project revision `9e27ed7`. The first experiment covered 25 Lift and 25 Stack episodes. A follow-up added five color-only Stack episodes. The local, Git-ignored `runs/iphone-sample/calibrated/` directory holds the fit, scene, transforms, action traces and replays. In that directory, `README.md` covers the original runs. Run `diagnostics/color_only.py` and then `diagnostics/stack_phases.py` with the same Python environment and `PYTHONPATH` as `simulate.py` for the follow-up. Replays compare joint readings and cube height at every control step. Support and stability are evaluated at every physics tick.
- The [phase CSV](records/mt01-stack-phases.csv) uses `home` for the direct crop, `remap` for the plane transform, `balanced` for the transform plus color adjustment, `color_only` for color without remapping, `reference` for course optics in the home scene and `course` for the full course scene. Home starts 0–4 use red/green centers in millimeters of (232, 44)/(268, −40), the reverse, (216, −38)/(284, 42), the reverse, and (250, 45)/(250, −45). The same starts informed the adjustments. Treat the results as exploratory.
