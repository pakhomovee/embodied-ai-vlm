# Simulator policy benchmarks

The runner uses the same `run.py` controller, TA adapter, normalized scales, physics and termination rules as the console. Each episode runs in a fresh process and performs Reset, Check readiness and Run policy. The GUI and real-time delay are disabled. The limit remains 1,350 steps at 30 Hz (45 simulated seconds). Wall times include startup and depend on worker concurrency.

## Setup

Follow the [interface setup](../SIMULATOR_TA_INTERFACE.md#run-a-policy). Run from the repository root.

```sh
.venv/bin/python simulator-ta-interface/benchmarks/benchmark.py
```

For another policy, edit `POLICY` in [benchmark.py](benchmark.py) to point to its entry file in a dedicated policy folder. Set `NORMALIZED` to match its input units. Adjust `TASKS`, `SEEDS` and `WORKERS` there if needed. The default suite uses seeds 0–9 for each of Lift, Stack and Sort. Use one worker for policies that need exclusive accelerator access.

The scripted policy reads individual views synchronously. For this entry only, the runner renders each requested camera at the current physics step and caches it for that observation. Other policies and timed camera streams get the console's full images.

## Results

Each run replaces the matching logs and `results.jsonl` in `simulator-ta-interface/benchmarks/<policy folder>/`. The runner generates the Markdown report after verifying that every task and seed appears exactly once. Save prior results before rerunning.

- [Scripted policy benchmark](scripted_policy/SCRIPTED_POLICY_BENCHMARK.md)

## Optional macOS software rendering

The recorded run used SAPIEN's Vulkan shaders on Chrome's bundled SwiftShader because the session could not reach Metal's compiler service. Pixel values can differ across drivers. Use the normal command above on a working GPU. To repeat the CPU configuration on macOS with Chrome installed in Applications, run the following from the repository root.

```sh
clang -dynamiclib -I.venv/lib/python3.12/site-packages/sapien/include simulator-ta-interface/benchmarks/software.c -o simulator-ta-interface/benchmarks/software.dylib
VK_ICD_FILENAMES="$PWD/simulator-ta-interface/benchmarks/software.json" .venv/bin/python simulator-ta-interface/benchmarks/benchmark.py
```

The local adapter handles the MoltenVK portability extension requested by macOS SAPIEN when using SwiftShader. The driver selection applies only to that command. On a Mac without a display, `mac_offscreen.py` stops GLFW's initial wait for desktop events.

## Camera verification

Run `.venv/bin/python simulator-ta-interface/benchmarks/check_views.py` from the repository root with the same Vulkan driver. At reset, the check compares every on-demand RGB array with its standard console counterpart before moving the robot. All seven views matched pixel for pixel in the SwiftShader check.
