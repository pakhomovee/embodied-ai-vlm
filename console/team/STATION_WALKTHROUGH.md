# Running the team policies at the TA station

Use this on the Linux station connected to the SO-101 followers and cameras. Start with **Lift** to compare the five trials on the same red cube. For a Stack comparison, select **Stack** for every evaluation and mark both cube positions. The shared station scan uses **Sort** for both wrists. Jonas’s manual calibration uses **Lift** for the right arm and **Sort** for the left.

## 0. Install the branch and models

From your account on the station, use a dedicated checkout. The station needs GitHub access to the project, Python 3.12 with Tk and venv, a working NVIDIA CUDA driver, curl, sha256sum, and access to Hugging Face and the tokenizer download. Allow space for the 14.47 GB π0.5 base plus the Python/CUDA environment, caches and task weights.

```bash
git clone --branch codex/ta-station-policies --single-branch \
  https://github.com/pakhomovee/embodied-ai-vlm.git embodied-ai-vlm-station
cd embodied-ai-vlm-station
./console/team/setup_station.sh
```

For an existing station checkout, update the script before running it:

```bash
git pull --ff-only
./console/team/setup_station.sh
```

Setup is repeatable. It pulls fast-forward updates from the station branch, installs dependencies in `runs/station-venv`, prepares Stanley’s round-82 checkpoint, downloads the pinned π0.5 release and base, verifies hashes, and loads the models without opening hardware. The CPU controllers ship in Git. For an existing verified base and tokenizer, export `PI05_BASE` as their **absolute directory** before setup and retain it during evaluation. If GitHub or Hugging Face asks for access, authenticate as the station user and rerun setup.

For each new terminal, from the checkout root:

```bash
source runs/station-venv/bin/activate
export SO101_TEAM_CONFIG="$PWD/runs/station.toml"
```

Setup creates that local config on first install with π0.5 selected. Your edits survive subsequent setup runs. Use an editor such as `nano "$SO101_TEAM_CONFIG"`. Change existing TOML keys in place. The top-level `policy` and `alignment` keys go **above** the `[mt]` and `[pi05]` sections.

## 1. π0.5 with its original TA camera registration

In the local config, check these settings. Keep the existing `[mt]` section for later.

```toml
policy = "pi05"
alignment = ""

[pi05]
use_station_profile = false
joint_offsets = "none"
```

If a TA console is already open, note its three camera paths, both follower serial paths and saved follower IDs. To use the prepared Python environment and local config, close that window while idle, then reopen the TA console from the activated terminal:

```bash
python console/team/run.py
```

If the TA uses a separately installed v2 console, add `--console /actual/path/to/scripts/robot_console.py`. Use the same external console path for the calibration command in step 2. A console already launched from this environment with `SO101_TEAM_CONFIG` set can stay open. Select this checkout’s `console/team/dummy_eval.py` and click **Apply file**.

In **Device ports**, enter the station paths and saved follower IDs, click **Apply ports**, and check the front and wrist feeds. Select **Lift** and leave **Normalized** unchecked throughout this walkthrough. The wrapper converts degree input to π0.5’s training units.

For each evaluation trial:

1. Save the config while the console is idle and verify the selected task.
2. Use **Reset** if needed to reach the task start. With the arm stationary, restore the marked cube position and clear the workspace.
3. Click **Check readiness**, then **Run policy** when ready. Keep the config fixed between those clicks.
4. Record the policy, settings, log path, and observed result. For Lift, distinguish reaching the cube, closing on it, lifting it, and retaining it during the hold. Esc stops new commands. Support the arms before releasing torque.

The first run uses π0.5’s tape-based front-camera registration. No station NPZ is needed.

## 2. Measure the physical station

Close the idle evaluation console to free the devices. Have the printed [checkerboard](../mt06_b/target.pdf) and the measured length of its printed 100 mm bar ready. Leave the cameras and arm bases fixed. From the same activated terminal run:

```bash
python console/mt06_b/ta_arm.py --pipeline
```

1. Enter the camera devices, serial ports, saved follower IDs and measured bar length. The pipeline guides the **right side, then left side**.
2. Follow the prompts for the uncovered tape and the centered checker. Inspect the tape edges and board overlay before accepting each view.
3. In each scan console select **Sort**, keep **Normalized** off, check readiness and start the supervised scan when clear. After the completed return, follow the prompted supported torque release and close the scan window so the fit can finish.
4. After both sides validate, copy the **exact absolute path** to the exported `station.npz` and the printed **Evaluation command**. The default destination is under `runs/ta-arm/station-…/`. Use the file from this physical setup.

## 3. π0.5 with station camera alignment

Remove the checker. In the same local TOML, keep `policy = "pi05"`, set the top-level `alignment` to the absolute NPZ path, and set these two keys:

```toml
[pi05]
use_station_profile = true
joint_offsets = "none"
```

Run the **Evaluation command** printed in step 2 in the same terminal. It carries the device choices and measured profile into the console. Switch back from Sort to your evaluation task. Repeat the trial at the marked cube position. Between the two π0.5 trials only the camera alignment setting changes.

## 4. Stanley’s MT-06 round-82 ensemble

Leave the console open and the station NPZ selected. Set top-level `policy = "stanley"` and use the following MT settings. Repeat the same task and trial sequence.

```toml
[mt]
mode = "random_batch"
member = 0
seed = 9000000
joint_offsets = "calibrated"
```

This samples one of the three actors per five-command chunk. For a separate single-actor trial set `mode = "single"` and select `member = 0`, `1`, or `2`. For the first-CLOSE experiment use `mode = "close_lift"`. It takes over at the selected member’s first CLOSE and ends in a lift and hold. Use `random_batch` for the standard Stack comparison.

## 5. Run Jonas’s manual calibration

Leave the evaluation console idle after Stanley’s trial. Keep the top-level `alignment` path to the `station.npz` from step 2. That file supplies camera geometry. Jonas’s panel saves his joint and base adjustments in a second file.

Edit `runs/station.toml` in place. Change the existing **top-level** selector:

```toml
policy = "jonas_manual"
```

Update the existing `[jonas]` section, or append it once if your local config predates the panel:

```toml
[jonas]
manual_profile = "jonas-station.json"
```

This filename resolves beside the local TOML, at `runs/jonas-station.json`. Use a fresh filename when calibrating a different setup.

1. Remove the cubes. Select **Lift** for **right-arm** calibration. Reset if needed, then **Check readiness**. The first check seeds a new JSON from the station fit or loads the existing file. **Run policy** opens Jonas’s manual panel. The gripper holds its starting command. Pose buttons and adjustments can command motion.
2. Choose a reference pose suited to the clearance. For **Front**, sight along the upper-arm and forearm housings to check that both are level and the gripper points straight ahead. **Vertical** checks the upright alignment. Let each movement settle. Adjust **Offset** to correct the observed joint error. **Position (link)** changes the commanded pose. The **Front line (X)** and **Middle line (Y)** targets place the fixed jaw’s inner face about 10 mm above a selected tape point. Adjust **Base offset** to align that sightline. Verify the reference again after editing.
3. Confirm the panel shows **Saved** with the intended filename after edits. End the run and close the manual panel. If the console’s run timer expires, start another supervised run to continue from the saved profile. For **Sort evaluation**, repeat the manual step with **Sort** selected to calibrate the **left** arm in the same JSON. The right arm holds its starting command during the left-arm session. Lift and Stack evaluation use only the right arm.

## 6. Run Jonas’s CPU controller

After the panel shows **Saved**, end the calibration run and close the panel. In the same TOML, change the top-level selector:

```toml
policy = "jonas"
```

Keep `alignment` pointing to the station NPZ and `[jonas].manual_profile` pointing to the JSON just saved. If you used **Save as…**, update the JSON filename to match the panel. Select the evaluation task again, reset if needed, restore the marked cube placement, then click **Check readiness → Run policy**. Each check and run loads the saved profile. Jonas’s `0612f75` update uses the 1.5× arm interpolation step from `console/team/jonas/motion.json` during policy execution. Record whether wrist refinement led to a grasp.

## 7. Your CPU controller

Change only the top-level selector to `policy = "lift"` and save. Keep the station NPZ selected and repeat the trial sequence. Your controller uses the NPZ and ignores Jonas’s manual JSON. **Lift** in the task menu runs your pickup trajectory. **Stack** runs your red-on-green placement trajectory; the TOML selector stays `"lift"` for both.

If a run fails, keep its console log and record the last physical action before changing settings. For missing-model errors, rerun setup from this branch. For missing-profile errors, check the exported NPZ path. A console launched with `--alignment` or `SO101_ALIGNMENT` gives that path precedence over the TOML value.
