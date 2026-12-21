# MT-01 wrist adaptation · 15 December 2026

**One SO-101 follower, right arm, Lift and red-on-green Stack.** Keep the existing bracket. In the native wrist image the fixed finger is on the left. The pivoting finger is on the right. Use the [corrected home adapter](../output/mt01-wrist/home-corrected.safetensors) for the [home simulation](#home-simulation). It completed one of five Stacks with the original pose estimate and zero of five in the [manual camera check](mt01-manual-check.md). Keep physical runs on hold. [Hardware illustration](../output/so101-arm-reference.png) · [Earlier camera-side comparison](mt01-home-to-ta.md#wrist-camera-check)

## Closed-loop results

The [selected wrist adapter](../output/mt01-wrist/adapter.safetensors) adds 113,392 trainable parameters. Load it alongside the original MT-01 model. It does not contain the base policy. No physical policy trial was run.

| Course simulation with home wrist optics | Original MT-01 | MT-01 with adapter |
|---|---:|---:|
| Lift completed | 0/10 | 9/10 |
| Stack grasped red | 0/10 | 10/10 |
| Stack completed | 0/10 | 3/10 |

[Paired test outcomes](../output/mt01-wrist/paired-results.csv) · [Training and validation record](../output/mt01-wrist/training.json) · [Lens and estimated mount](../output/mt01-wrist/wrist.json)

The empty-grasp failures from the original wrist mismatch largely cleared in this sample. In all seven unsuccessful adapted Stacks, the bottom of the red cube reached more than 50 mm above the table and the final horizontal offset exceeded the 5 mm tolerance. The smallest final miss was 5.14 mm. Ending positions alone cannot distinguish release drift from an approach error. The next training comparison should focus on the carry, placement and release phases. Keep the 20 test starts out of training and use new seeds for further evaluation.

Update 350 had the lowest validation score. On the first five predicted targets per decision, mean absolute error against the frozen reference policy fell from 2.05° to 0.34° for Lift and 3.19° to 0.71° for Stack. Close/open disagreement fell from 27.3% to 0.2% on Lift and 37.0% to 4.6% on Stack. These comparisons measure imitation on saved states. The table above measures task completion when the policy controls the simulation.

## Lens verification

The first live tool kept requesting more up/down tilt after it had already detected 17 usable views. It tested the range of each tilt axis separately and hid the live detection status under a warning. A camera moving together with its bracket can give useful angles even when that range is small. The revised tool reports both messages separately. It checks viewpoint diversity, numerical stability across five splits and the reprojection error for every omitted view.

| USB HD Camera at 640 × 480 | Result |
|---|---|
| Grid | 9 × 6 interior corners, 21.12 mm nominal pitch after 96% printing |
| Accepted views | 17, totaling 918 corner measurements |
| Focal lengths, x and y | 461.43 and 463.51 pixels |
| Principal point | (319.97, 242.49) pixels |
| Radial distortion, k1 and k2 | +0.05021 and −0.06026 |
| Fit RMS on all views | 0.285 pixels |
| Five-fold RMS, worst held-out view RMS | 0.322 and 0.627 pixels |
| Relative range of focal lengths across folds | 0.87% and 0.61% |
| Repeating validation after removing each view in turn | 0.264 to 0.333 pixels over 17 refits |

The [corner measurements](../output/mt01-wrist/corners.json) contain only numbers and camera settings. The [wrist configuration](../output/mt01-wrist/wrist.json) includes the held-out indices, estimates, errors and camera pose used in simulation. On each fold, the test board poses were solved with the lens parameters fixed. The [17 sensitivity checks](../output/mt01-wrist/lens-sensitivity.csv) each omit one view and repeat the full cross-validation. Replaying the saved coordinates through the revised preview loop produced a fit at view 16 and released the camera in the test. The final offline refit uses all 17 views.

These checks measure projection of the grid within this capture. Detected corners spanned x = 20–590 and y = 24–329 pixels. The gripper partly obscured the bottom of the image, so the lens model has less support there. Neither corner errors nor the printed grid certify grasp accuracy.

**Initial mount estimate.** The first checkerboard session estimated the lens intrinsics without joint readings. The [later encoder comparison](mt01-manual-check.md#how-well-the-cameras-agree) tested this estimate. The simulator estimates the optical center from the 32 mm bracket opening and a 5.7 mm lens offset. It adjusts the viewing direction by 1.50° to put the modeled fixed tip at the approximate native pixel (255, 310) from the stationary wrist check. That single point constrains two angles. Translation and roll come from the CAD assumption. The match at this point is by construction. The original course housing and collision meshes are unchanged. The new camera is mounted virtually to the gripper link. Only this extra camera supplies the student's wrist view.

Shifting the fingertip annotation five pixels along either image axis changes the estimated viewing direction by about 0.6°. This sensitivity is one reason to verify the mount independently. Moving the board or the whole arm during lens calibration leaves the camera-to-gripper relationship intact if the bracket stays fixed.

For the home path, undistort the USB image using the saved K and D while retaining K, then convert BGR to RGB and area-resize to 192 × 144. The simulator renders this pinhole view. Do not horizontally flip the feed. Keep the iPhone's separate calibration. The TA camera needs its own lens and pose check.

## Fine-tuning procedure

The option `--view fitted` selects the simulated camera with the calibrated USB lens and the estimated mount. The option `--adapter` loads a separate file of learned weights for the right-wrist image features. They are independent. For instance, the original-model comparison uses the fitted view with no adapter. Neither option affects the iPhone tape guide or requires a new physical part.

The released round-10 weights and gripper decoder remained frozen. A small adapter learns how to transform the right-wrist features before the existing transformer combines them with front-camera features, joint readings and task ID. The original front image and arm-state path remain intact. Each observation uses four frames at −15, −10, −5 and 0 ticks. Only the first five steps of each prediction are executed at a simulated 30 Hz. Scores use 390 ticks per attempt. Training and the 20 held-out trials use the course front camera, lighting, markings and 30 mm cubes. Keep these separate from the simulated home check below.

1. The original MT-01 policy drove simulated episodes on seeds 1000–1021. The pilot student saw the opposite bracket with the original 50° field of view. There were 32 successful training trajectories and seven validation trajectories. On six separate starts per task, the pilot went from zero to four completed Lifts. Neither variant completed Stack.
2. With the measured lens and estimated mount, the original policy generated paired observations on seeds 1100–1133. We retained its successful episodes. The pilot student then drove eight additional Stack attempts on seeds 1060–1067. The frozen policy labeled the same states from its original wrist view, including the student's failed attempts. These are policy-generated targets and can contain errors.
3. Starting from the pilot adapter, the final pass used 52 training episodes with 1,330 decision windows. Twelve validation episodes on seeds 1127–1133 supplied 291 windows. The first 100 updates matched wrist features. The remaining 250 updates also matched the original policy's predicted arm targets and gripper intent. Checkpoint selection used validation angle error plus five times the intent mismatch rate, summed across tasks.
4. The final closed-loop comparison uses seeds 2100–2109 for each task. Both runs use the same fitted wrist camera. These are new local test starts. The original external model's full training seed history is unknown.

## Home simulation

The [home scene](../scripts/mt01_home_scene.py) uses the [shelf camera and tape dimensions](../configs/mt01_home.yaml), one arm, 29 mm cubes and fixed lighting. The front image is rendered in the calibrated iPhone crop, then mapped to the course view at the cube-center height of 14.5 mm. This mapping becomes less accurate further above the table. Both simulated cameras receive the [earlier home color adjustment](mt01-home-to-ta.md#reproduction-notes). The wrist camera uses the measured USB lens and estimated mount in every evaluation below. No live camera images were used in training.

| Five home layouts per task | Lift completed | Stack grasped red | Stack completed |
|---|---:|---:|---:|
| Original MT-01 | 0/5 | 0/5 | 0/5 |
| Course adapter | 0/5 | 1/5 | 0/5 |
| Home adapter | 3/5 | 2/5 | 0/5 |
| Home adapter after corrections | 3/5 | 5/5 | 1/5 |

[Paired home outcomes and cube centers](../output/mt01-wrist/home-results.csv) · [Home adapter](../output/mt01-wrist/home-adapter.safetensors) · [Training record](../output/mt01-wrist/home-training.json)

**What changed.** After corrections, Stack grasped red on every layout. On layout 3 the stack succeeded after 226 ticks (7.53 simulated seconds) at a 4.59 mm final offset. The other four ended 14.09, 15.04, 79.43 and 73.11 mm off center. On the last layout the red cube's bottom reached only 28.51 mm above the table, below the top of a standing 29 mm cube. The gripper can register a grasp without carrying the cube high enough to stack. The two near-edge Lift misses persisted. Future tests should log height and lateral offset throughout carry, release and settling, and include fresh starts.

The [home runner](../scripts/mt01_wrist_home.py) reuses the five original layouts per task, with 390 ticks per attempt. These layouts were excluded from training, but earlier experiments informed our choices. Treat these as regression checks. They do not measure performance on the physical table or at the TA station. The earlier successful home Stack used the default simulated wrist on the opposite side.

**Home fine-tune.** The original policy used its original simulated wrist and the remapped home front image to generate targets for 18 new layouts per task. The alternate camera saw the same simulated states. We kept both successful and unsuccessful attempts, up to 110 ticks for Lift and 175 for Stack. Seeds 3000–3013 supplied 699 training windows. Seeds 3014–3017 supplied 198 validation windows. Starting from the course adapter, we used 80 updates for matching features and 170 more for matching features and predictions. Update 250 scored best. The two Lift misses were the closest starts to the chair edge, both at x = 215 mm. Stack lifted red on layouts 1 and 3. Their final center offsets were 38.9 and 53.3 mm.

**Correction pass.** We chose eight new layouts per task on seeds 2456–2463 to sample more near-edge starts. The first home adapter drove each episode for up to 145 Lift or 390 Stack ticks. The frozen policy supplied targets from its original wrist view of those same states. These labels include mistakes. The one successful Stack in this collection is training data. The combined set supplied 1,485 training windows, with the original 198 validation windows kept separate. The [correction run](../output/mt01-wrist/home-corrected-training.json) used 60 feature updates and 165 joint updates. The [saved correction adapter](../output/mt01-wrist/home-corrected.safetensors) came from update 200.

## Reproduce locally

The [project environment](../scripts/h0/pyproject.toml) and the original `config.json`, `model.safetensors`, `modeling_so101.py` and `gripper.py` from [MT-01 revision d7cf16a4](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/d7cf16a4e5343d387ce71b4ab9bde15eb00fc473) in `runs/iphone-sample/calibrated/mt01/` are required. The commands below use fresh run directories. The calibration refit uses saved numeric detections and does not open a camera.

```sh
d=runs/wrist-repeat
.venv/bin/python scripts/calibrate_wrist.py --refit output/mt01-wrist/corners.json --out "$d/lens"
.venv/bin/python scripts/estimate_wrist_mount.py --lens "$d/lens/lens.json" --tip 255 310 --out "$d/wrist.json"
export PYTHONPATH="$PWD/src"
py=scripts/h0/.venv/bin/python
roll=scripts/mt01_wrist_rollout.py
train=scripts/finetune_mt01_wrist.py
"$py" "$roll" --collect --start 1000 --count 22 --out "$d/pairs"
"$py" "$train" --pairs "$d/pairs" --valid-from 1018 --out "$d/pilot"
"$py" "$roll" --collect --start 1100 --count 34 --calibration "$d/wrist.json" --out "$d/fitted-pairs"
"$py" "$roll" --correct --tasks stack --start 1060 --count 8 --view fitted --calibration "$d/wrist.json" --adapter "$d/pilot/adapter.safetensors" --out "$d/corrections"
"$py" "$train" --pairs "$d/fitted-pairs" --corrections "$d/corrections" --view fitted --valid-from 1127 --init "$d/pilot/adapter.safetensors" --warmup 100 --steps 350 --out "$d/adapter"
"$py" "$roll" --start 2100 --count 10 --view fitted --calibration "$d/wrist.json" --out "$d/base-test"
"$py" "$roll" --start 2100 --count 10 --view fitted --calibration "$d/wrist.json" --adapter "$d/adapter/adapter.safetensors" --out "$d/adapted-test"
```

[Calibration](../scripts/calibrate_wrist.py) · [Pose estimate](../scripts/estimate_wrist_mount.py) · [Simulation](../scripts/mt01_wrist_rollout.py) · [Training and adapter loader](../scripts/finetune_mt01_wrist.py)

### Evaluate the saved adapter without training again

From the repository root, with the original release files and environment present, run the following in a fresh output directory. This uses simulation only.

```sh
PYTHONPATH="$PWD/src" scripts/h0/.venv/bin/python scripts/mt01_wrist_rollout.py \
  --start 2100 --count 10 --view fitted --calibration output/mt01-wrist/wrist.json \
  --adapter output/mt01-wrist/adapter.safetensors --out runs/wrist-recheck
```

### Repeat the home comparison

The home runner defaults to the saved USB calibration. Omit the adapter argument to evaluate the frozen model. Each adapter loads directly with the same base policy. Choose one adapter at a time.

```sh
export PYTHONPATH="$PWD/src"
py=scripts/h0/.venv/bin/python
home=scripts/mt01_wrist_home.py
train=scripts/finetune_mt01_wrist.py
d=runs/home-repeat
"$py" "$home" --out "$d/original"
"$py" "$home" --adapter output/mt01-wrist/adapter.safetensors --out "$d/course"
"$py" "$home" --adapter output/mt01-wrist/home-adapter.safetensors --out "$d/home"
"$py" "$home" --adapter output/mt01-wrist/home-corrected.safetensors --out "$d/corrected"
```

To repeat the fine-tune, continue in the same shell.

```sh
"$py" "$home" --collect --start 3000 --count 18 --out "$d/pairs"
"$py" "$train" --pairs "$d/pairs" --view fitted --valid-from 3014 --init output/mt01-wrist/adapter.safetensors --out "$d/tune" --warmup 80 --steps 250
"$py" "$home" --correct --adapter "$d/tune/adapter.safetensors" --start 2456 --count 8 --out "$d/corrections"
"$py" "$train" --pairs "$d/pairs" --corrections "$d/corrections" --view fitted --valid-from 3014 --init "$d/tune/adapter.safetensors" --out "$d/corrected-tune" --warmup 60 --steps 225
```

## Before any physical rollout

### Home follower check on 15 December

The visible inner edges measured approximately 168 × 162 mm against a 166 × 164 mm target. The iPhone put the red cube within 2 mm of the Lift target. It was also visible between the fingertips in the undistorted USB image. The arm and cable partly obscured the near bar and left rail in the overhead view. We kept the tape in place. These were separate camera checks without synchronized encoder readings.

The [read-only inspection script](../scripts/inspect_follower.py) returned the same [register snapshot](../output/mt01-wrist/follower-before-calibration.json) twice. The six IDs reported STS3215 model 777, position mode and torque off. All six had nonzero offsets and limits of 0–4095. Names in the snapshot assume the usual joint order. The initial inspection used only read requests. The snapshot predates the subsequent travel-limit calibration and is for comparison only.

The Mac initially had no matching calibration in the default LeRobot directory. The [installed home_right profile](mt01-manual-check.md#installed-home-profile) now matches this follower after a limits-only calibration. [LeRobot 0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/robots/so_follower/so_follower.py#L126-L157) retains the full encoder range for wrist roll and measures the other joints and the gripper. The alternative [full guided calibration](https://wiki.seeedstudio.com/robotics/soarm_sim2real_vla_chapter_7/#75-calibrate-the-arms) changes stored offsets and ranges. Check the physical joint mapping, angle directions and open and closed gripper readings before using the results.

### Camera and policy checks

The [manual check](mt01-manual-check.md) paired 12 grid views with encoder readings. Both independent cube checks showed residual errors. The [supervised gripper and wrist checks](mt01-manual-check.md#supervised-movements) passed. Check the cube and jaw projections near pickup height before a policy trial. The USB calibration is tied to this device, resolution, crop and lens setting. Use the [TA checklist](mt01-home-to-ta.md#ta-station-checklist) for input roles and timing. Preserve the baseline separately for the original camera and for dual-arm Sort. This adapter supports single-arm Lift and Stack only.
