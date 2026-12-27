# Track 1 simulator policy interface

This folder connects the TA console’s policy interface to the simulator so we can test our final submission before running it on the robot. It uses the same policy adapter as the TA console, so we can load the same Python file and test it with simulated camera images and joint readings. The observation and action formats match the console exactly.

## Available policies

| Policy | Entry script | Status |
| --- | --- | --- |
| Jonas scripted policy (default) | [scripted_policy/scripted_policy_eval.py](scripted_policy/scripted_policy_eval.py) | [Benchmark results](benchmarks/scripted_policy/SCRIPTED_POLICY_BENCHMARK.md) |
| Luca scripted policy | [luca_policy/luca_policy_eval.py](luca_policy/luca_policy_eval.py) | Lift, Stack, Sort |

### Luca’s policy

From the repository root, launch the TA simulator with Luca selected.

```sh
.venv/bin/python simulator-ta-interface/run.py --policy luca
```

Choose **Lift**, **Stack** or **Sort**, then **Check readiness** and **Run policy**. Both normalized and degree modes work. The initial front view must show the red cube for Lift and both red and green for Stack and Sort. Sort sends left-arm targets first. Reset before switching tasks.

This entry uses the RGB experts from `luca/home-copy` at `4f22bfe` in the repository’s [scripted policy directory](../src/so101/policy/scripted/). Keep the checkout together. The adapter uses the task-specific `station_8490` calibration and reads only RGB and measured joints. For a physical TA station, use the [team launcher](../console/team/README.md) with its measured calibration. The home phone and single follower have different geometry.

Run `.venv/bin/python simulator-ta-interface/test_luca.py` for offline file-loader checks. The simulated console also completed one normalized trial per task at seed 887. Lift took 83 steps, Stack 176 and Sort 268. These counts describe one scene per task.

## Benchmarks

[benchmarks/](benchmarks/BENCHMARKS.md) contains the reusable runner and per-policy reports. The default suite runs each task on the same ten seeds through this simulator interface.

## Run a policy

Run all commands from the repository root. You need a desktop session, Tk, `uv` and a SAPIEN-compatible GPU.

Install the project and the scripted policy dependencies once.

```sh
uv sync --locked --inexact
uv pip install -r simulator-ta-interface/scripted_policy/requirements.txt
```

Launch the simulator.

```sh
.venv/bin/python simulator-ta-interface/run.py
```

1. The console opens with **Lift** and the scripted policy selected. To switch policies, paste the entry script’s absolute path into **Policy file** and click **Apply file**.
2. Select **Lift**, **Stack** or **Sort**. Leave **Normalized** checked unless your policy expects degrees.
3. Click **Check readiness**. This checks the starting pose and requests one action without moving the arms.
4. Click **Run policy**. The console reports the termination reason and step count. Click **Reset** for a new random episode. The terminal prints its seed.

Press **Esc** or click **Emergency stop** to stop. Closing the viewer also stops the simulation. Click **Reset stop**, then **Reset** to start again.

## Add your own policy

Start with the [pose-hold template](dummy_eval.py). Replace `my_policy` with your policy name.

```sh
mkdir -p simulator-ta-interface/my_policy
cp -n simulator-ta-interface/dummy_eval.py simulator-ta-interface/my_policy/my_policy_eval.py
realpath simulator-ta-interface/my_policy/my_policy_eval.py
```

1. Keep the exported names `DummyPolicyConfig` and `DummyPolicy`. Replace the body of `get_actions(self, observation)` with your inference code. The console also accepts `get_action`. It creates a fresh policy for each check and run and calls `reset()` if defined.
2. Keep model files and helpers in your policy folder. Resolve paths relative to `Path(__file__).resolve().parent`. For package imports, see [the scripted entry point](scripted_policy/scripted_policy_eval.py).
3. If your policy needs extra packages, list them in `simulator-ta-interface/my_policy/requirements.txt` and run `uv pip install -r simulator-ta-interface/my_policy/requirements.txt`.
4. Launch the simulator as above. Paste the path printed by `realpath` into **Policy file**, click **Apply file**, then check readiness and run. Add your script and task status to the table above.

### Policy inputs and outputs

Use `observation["prompt"]` to distinguish Lift from Stack. Both use the same policy type.

| Task | `config.policy_type` | Keys in `observation["images"]` | Keys in `observation["state"]` in output order |
| --- | --- | --- | --- |
| Lift, Stack | `single_arm` | `front`, `wrist` | `right_arm` |
| Sort | `dual_arm` | `front`, `left_wrist`, `right_wrist` | `left_arm`, then `right_arm` |

Images are RGB `uint8` arrays of shape `(480, 640, 3)`. Each arm has six values in order — shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper opening. The first five values use normalized units from −100 to 100 by default, or degrees with **Normalized** unchecked. The gripper always uses 0–100%.

In normalized mode, both the console and simulator pass per-arm calibration scales through `set_normalized_scales()` for all three tasks. Lift uses the same right-arm calibration as Stack.

Return **absolute targets** in the same units as the input. Return one vector of shape `(6,)` or `(12,)`, or a sequence of shape `(H, 6)` or `(H, 12)`. The console executes all H targets before asking for another prediction.

## Settings and logs

The simulator appends console events to `simulator-ta-interface/outputs/console.jsonl`. Search for `operation_error` to find failed runs and joint tracking errors.

Set the initial policy, units, station and optional 3D viewer in [run.py](run.py). The viewer renders on each GUI pump. The terminal reports policy, simulator step, viewer or console redraw times above 250 ms. Set `SHOW_3D = False` to skip preview rendering entirely. The viewer supports right-drag, WASD and scroll. Physics advances on policy commands for up to 45 simulated seconds at 30 Hz. Slow rendering or inference extends wall time. The console reports the termination reason and step count.
