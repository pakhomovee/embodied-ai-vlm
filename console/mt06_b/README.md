# MT-06 round 76 for the Track 1 TA console

Select **dummy_eval.py** in the unmodified TA console. Keep the adjacent **mt06/** folder with it. The adapter verifies the pinned release files before loading. It needs no project checkout or download when the packaged weights and dependencies are installed.

## Unified station

Follow [One station for Lift, Stack and Sort](CALIBRATION.md#one-station-for-lift-stack-and-sort). Two validated Sort scans, one per arm, supply a shared v3 profile for all tasks. The optional front-view roll experiment produces diagnostics only.

## Paper calibration

Use [calibrate.py](calibrate.py) for the station check and optional paper scan, then switch to [dummy_eval.py](dummy_eval.py) for evaluation. Follow the [station guide](CALIBRATION.md) and print the [SO101-Checkerboard-A4 sheet](target.pdf). With only one taped square, capture the uncovered square first, then the paper without moving the camera. Measure the printed 100 mm bar. Use the exported task profile through `SO101_ALIGNMENT` to opt into camera alignment and fitted joint corrections. Sort requires both wrist fits when using angular calibration. With no profile the original MT-06 B behavior is unchanged.

## Run locally with recorded video

Use the console's Python 3.12 environment. Install its requirements and this folder's requirements. If PyTorch and torchvision are already installed as a compatible pair for the machine's CUDA version, keep them and install safetensors and OpenCV 4.8 or newer. From the extracted TA v2 console root, with this folder beside it, run

```sh
python -m pip install -r requirements.txt -r ../mt06_b/requirements.txt
python scripts/robot_console.py ../mt06_b/dummy_eval.py --simulate --headless --task lift --operation check
python scripts/robot_console.py ../mt06_b/dummy_eval.py --simulate
```

The archive includes Lift video only. For Stack and Sort, pass `--recordings /path/to/dataset/lerobot-v3/real`. Append `--no-normalized` for degree mode. Virtual followers use prerecorded images independent of commands. These tests exercise the interface and timing only.

## Units and calibration

* The console v2 Normalized checkbox controls inputs and outputs through `enable_normalized()`. The original console uses degrees. Both use jaw percent. The v2 console supplies its `joint_units` module for float32 encoder conversions.
* Stack and Sort take scales from the console at each policy initialization. **Lift v2 skips the scale callback.** With `--simulate` the adapter reads the console's simulated right spans. Otherwise it assumes the TA paired right spans of 2588, 2392, 2238, 2394 and 3833 ticks. If the selected right follower differs, set `MT06_LIFT_PROFILE` to its actual LeRobot calibration JSON before starting the console, or select degree mode. The policy cannot verify the selected Lift profile through the v2 callback.
* Without wrist fits the adapter uses hypothesis B. With wrist fits (including legacy profiles), the four fitted angles per arm replace B for pan, lift, elbow and flex. Roll keeps B and jaw stays unchanged. Add the selected offsets to observations and subtract them from decoded targets in degrees. A separate encoder profile only changes units. It does not adapt the geometry to a home arm.
* Lift and Stack use right-arm feedback and front/wrist RGB. Sort uses left then right with front, left wrist and right wrist RGB. Images are area-resized to 192 × 144. The ensemble predicts every fifth tick. The adapter returns one 6- or 12-value target at a time to use fresh jaw feedback. Reset clears history and restarts the seeded selector at 9000000.
* The adapter tracks its own bounded targets for slew limiting. The callback has no acknowledgement of the actual motor command. The console owns readiness, reset, final limiting and timing. No hardware movement has been validated.
* CUDA is selected when available. Set `MT06_DEVICE=cpu` for CPU inference. This package uses [StanleyYang/so101-multitask-22854fb2](https://huggingface.co/StanleyYang/so101-multitask-22854fb2) revision `a6dcfc5df6d07830942736141e9bac1089a805e3`, round 76. The inference export contains all three actor state dictionaries and uses the checkpoint’s switch seed with the existing MT-06 runtime. See mt06/README.md for the model description.

## Building from the workspace

From the repository root with the release in `runs/mt06/a6dcfc5d`, run `python console/mt06_b/build.py`. The output is `runs/mt06_b.zip`. The ZIP includes both policy files, the printable sheet, documentation, requirements, four verified runtime files and the model card. The console itself and calibration logs stay separate.
