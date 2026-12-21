# Team policies on the Track 1 console

For the Linux station, start with the [installation and physical trial walkthrough](STATION_WALKTHROUGH.md). The [setup script](setup_station.sh) installs the console and inference packages together.

From the repository root, `python console/team/run.py --list` lists the entries. The launcher starts the TA console with a policy file, degree-mode callbacks and the selected calibration. The console owns device selection, readiness, reset, the control loop, the stop gate and torque release. Opening the desktop console leaves motion under operator control.

| Selector | Implementation | Tasks | Runtime |
| --- | --- | --- | --- |
| `lift` | Home CPU trajectory with fitted right-arm geometry and registered front RGB | Lift, Stack | CPU |
| `luca` | Luca’s scripted expert with front-camera detection and URDF IK | Lift, Stack, Sort | CPU |
| `jonas` | Jonas’s CPU controller with front detection, wrist refinement and grasp/regrasp routines | Lift, Stack, Sort | CPU, SciPy, greenlet |
| `stanley` | Stanley’s MT-06 round-82 three-member ensemble | Lift, Stack, Sort | CPU or CUDA |
| `pi05` | Stanley’s π0.5 LoRA motor-keyframe controller with one adapter per task | Lift, Stack, Sort | CUDA |

## Station trial order

Use **Lift** for the first comparison. All four policies support it. Use the same red cube, marked starting position, camera mounts and follower IDs for each trial. If Stack is the goal, use Stack throughout with red and green at marked positions. The calibration scans themselves use Sort on both arms.

Before the session, prepare the π0.5 release, base weights and tokenizer in the CUDA environment used by the console (see below). Run `python console/team/prepare_mt82.py` from the repo root for Stanley’s checkpoint. Have the printed [calibration target](../mt06_b/target.pdf) and its measured 100 mm bar length ready. In the existing TA console, note the device ports and saved follower IDs, select this checkout’s `console/team/dummy_eval.py`, click **Apply file**, and turn **Normalized** off.

1. **π0.5 baseline.** Edit the existing keys in `console/team/policy.toml`. Set the top-level `policy = "pi05"` and leave `alignment = ""`. Under `[pi05]`, set `use_station_profile = false` and `joint_offsets = "none"`. Select the task, reset to its starting pose if needed, restore the cube position, then **Check readiness → Run policy**. Record the observed outcome and the console log path.
2. **Measure the station.** Finish the trial, note the cube placement, and close the evaluation console to free the devices. From the repo root run `python console/mt06_b/ta_arm.py --pipeline`. For an external TA console, append `--console /actual/path/to/scripts/robot_console.py`. Use the same ports and follower IDs. Follow the prompts for the uncovered tape, centered checker, overlay inspection and right then left wrist scans. In each scan console select **Sort**, keep **Normalized** off, and follow the prompted readiness, run, supported torque release and close sequence. On success the pipeline prints the exact `station.npz` path and evaluation command.
3. **π0.5 with station camera alignment.** Set the top-level `alignment` to that NPZ’s absolute path and change `[pi05].use_station_profile` to `true`. Keep its `joint_offsets = "none"`. Remove the board and use the pipeline’s printed evaluation command to reopen the shared submission with the measured devices. Switch back to the trial task and repeat the same reset, cube placement, readiness check and run.
4. **Stanley MT-06 round 82.** Set `policy = "stanley"`. Under `[mt]` use `mode = "random_batch"`, `seed = 9000000`, and `joint_offsets = "calibrated"` for the ensemble baseline. Repeat the trial.
5. **Jonas manual calibration.** Select `jonas_manual`, configure the manual JSON and use the panel through the console (Lift for right, Sort for left). Follow [step 5 of the walkthrough](STATION_WALKTHROUGH.md#5-run-jonass-manual-calibration).
6. **Jonas CPU trial.** Set `policy = "jonas"`, keep the station NPZ and the saved manual JSON, and repeat the evaluation trial.
7. **Your CPU trajectory.** Set `policy = "lift"`, keep the same profile, and repeat. This selector runs your Lift or Stack implementation according to the task selected in the console.

Save each config change while the console is idle and before **Check readiness**. The shared submission reads the config again for **Run policy**, so keep it fixed between those clicks. For the π0.5 pair, note whether the cube was acquired, lifted and held, and the first visible difference if the outcomes diverge.

## One submission and one config

Select `console/team/dummy_eval.py` in the TA console and use degree mode. Edit `console/team/policy.toml` to choose `lift`, `luca`, `jonas`, `stanley` (MT), or `pi05`. For station-profile mode, set `alignment` to the exported station file. Relative paths start at the TOML directory. `SO101_ALIGNMENT` takes precedence. The console constructs a fresh policy for Check and Run. Keep the same configuration for both.

```sh
python console/team/prepare_mt82.py
python console/team/run.py --config console/team/policy.toml --alignment /path/to/station.npz
```

The preparation command needs huggingface_hub and downloads the round-82 archive checkpoint and compatible inference runtime. The loader verifies their hashes and loads all three actors with strict state-dictionary checks. To select a different TOML file when opening the submission directly, set `SO101_TEAM_CONFIG`. The launcher's optional positional selector overrides the TOML policy for that process.

| MT mode | Behavior |
| --- | --- |
| `single` | Use `member` (0, 1, or 2) for the entire episode. |
| `random_batch` | Draw one member uniformly for each five-command chunk, shared across both arms. Reset restarts the seeded stream. |
| `close_lift` | Use the configured member until the first executed row whose CLOSE logit is positive. Freeze the measured pose, close the triggering jaw, wait nine control ticks at closing pressure, then follow a bounded 70 mm ascent and hold until reset. Subsequent model commands are discarded. During Sort the other arm holds its pose. Simultaneous CLOSE commands lift both arms. This experiment ends in a hold even for Stack and Sort. |

MT uses fitted joint corrections by default, with the original B prior when a fit is unavailable. Set `mt.joint_offsets = "none"` for raw follower angles. π0.5 defaults to **zero additional joint shift**. The released motor controller has its own TA joint offsets, normalized scales and jaw conventions. Its training used TA images, real action sequences and analytical pose labels. Simulation was used for evaluation. Set `pi05.joint_offsets = "calibrated"` to apply the fitted-minus-release angular difference. This option requires `pi05.use_station_profile = true`. With the supplied `use_station_profile = false`, the shared entry point passes original RGB to the release and enables its tape registration, even when a station NPZ is configured for other policies. Set it to true to use the NPZ for camera alignment while leaving additional joint offsets off.

## Calibrate and launch

Use the Python 3.12 environment for the policy and the TA console. Install the project and the console requirements, including the console’s LeRobot Feetech extra on the equipment machine. Jonas also needs `scipy>=1.13,<2` and `greenlet>=3,<4`. For round 82, install PyTorch, torchvision and huggingface_hub and run the preparation command above. The simulator replay needs PyAV.

```sh
python -m pip install -e . -r guidance/track1_robot_console/requirements.txt
python -m pip install 'lerobot[feetech]==0.7.0' 'scipy>=1.13,<2' 'greenlet>=3,<4'
python console/mt06_b/ta_arm.py --pipeline --policy jonas
```

The calibration pipeline captures the front board and both wrist scans through the TA console, fits the geometry offline and prints the evaluation command with the same device ports and follower IDs. Use that command for the first check. To switch policies, close the console and change the selector, keeping the station file and device options. Select the task in the GUI. A desktop launch with an existing station file looks like this:

```sh
python console/team/run.py jonas --alignment /path/to/station.npz
```

Use `--console /path/to/scripts/robot_console.py` with both the pipeline and launcher to select an extracted TA v2 console. The desktop Device ports panel also accepts the station’s devices and saved IDs. The calibrated CPU adapters use degree mode. Keep **Normalized** off for the team launcher, including π0.5. Its wrapper converts to the model’s native normalized training units internally. To check the adapter with the recorded Lift video and virtual followers:

```sh
python console/team/run.py luca --alignment /path/to/station.npz --simulate --headless --task lift --operation check
```

For Stack or Sort replay, add `--recordings dataset/lerobot-v3/real`. Readiness checks one observation and one policy response. A recorded camera stream cannot establish physical grasp or placement success.

## Frames and inputs

The shared TA station export supplies the measured front pose, arm bases, joint zeros and wrist models. New task-specific exports also carry the front pose. Re-export older task profiles missing that field for geometric controllers. The home CPU trajectory additionally accepts the right-only home station export. The existing Mac home launchers retain their iPhone registration, fitted reset and device setup.

Luca projects raw front RGB through the measured camera at the estimated cube height. Jonas rectifies the front image into his controller’s pinhole view and reconstructs each wrist mount in the URDF tool frame. His wrist routine must confirm the coarse front estimate. His calibrated absolute targets preserve the upstream tracking check. Both Sort controllers use red in the right zone and green in the left. The home CPU trajectory still assumes its demonstrated pickup and jaw geometry. Real jaw grip and success require an equipment trial.

MT-06 uses its existing fitted-angle and camera alignment path. In station-profile mode, π0.5 maps the measured camera to the release camera at cube mid-height, aligns wrist views and converts each action chunk back into follower degrees. The jaw stays in percent and Sort uses left then right throughout. The π0.5 controller retains its learned TA base geometry and jaw calibration. A large change to the physical base locations or jaw mechanics requires a separate evaluation.

## π0.5 release on the CUDA station

Use the pinned release on a CUDA machine with room for the 14.47 GB base weights, the tokenizer and three 28 MB adapters. Install the release dependencies alongside this project and the TA console. Run from the project root:

```sh
export PI05_RELEASE="$PWD/runs/pi05-keyframes"
hf download StanleyYang/so101-pi05-lora-keyframes --revision af94611ec10758d24e3b5c120500b71e7043bb86 --local-dir "$PI05_RELEASE"
(cd "$PI05_RELEASE" && sha256sum -c SHA256SUMS && bash scripts/pi05/download.sh)
python console/team/run.py pi05
```

If the verified base weights and tokenizer already share a directory, set `PI05_BASE` to it and omit the base download. Leave `PI05_RUN` and `PI05_MOTORS` unset for this release. Station-profile mode uses the Sort B reference camera. Release registration uses the native Sort view setting (default Sort B). Upstream inference uses eight absolute commands per prediction. [π0.5 model card](https://huggingface.co/StanleyYang/so101-pi05-lora-keyframes/tree/af94611ec10758d24e3b5c120500b71e7043bb86)

Luca’s expert is imported from `luca/ta-sim-scripted` at `e05a1c5`. Jonas’s deployed controller tracks `jonas/scripted-policy` at `0612f75`. Its motion configuration is copied to `console/team/jonas/motion.json`. The real adapter uses the common SO-101 URDF chain for forward kinematics inside his SciPy solve and the calibration pipeline for station transforms.
