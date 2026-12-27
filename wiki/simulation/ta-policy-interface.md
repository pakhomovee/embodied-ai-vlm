# SO-101 π0.5 through the TA console

Use [the TA v2 console](../../guidance/track1_robot_console/README.md) in **Normalized** mode for all three tasks. The policy file is [dummy_eval.py](https://huggingface.co/StanleyYang/so101-pi05-multitask-expertmixed-3000/tree/main) from the shared **expertmixed, step 3,000** release. The simulator entry point is [make_physical_env](../../src/so101/simulator/motor_physics.py). The [runnable example](../../scripts/run_ta_policy.py) connects them without opening any devices.

```text
RGB frames + measured joints  →  TA Controller  →  PolicyFileAdapter  →  dummy_eval.py
          ↑                              ↓            queues 8 targets
          └──── physical simulator ← one absolute position target per tick
```

## Try it from the repository root

Use Linux, Python 3.12, `uv` and a working [SAPIEN renderer](../../README.md#simulation-smoke-test). Start with an eight-command hold policy that has no model weights. The test checks that the next call replans at command nine on Lift, Stack and Sort.

```sh
uv sync --locked --extra lerobot-data
.venv/bin/python -m unittest discover -s tests -p 'test_ta_policy_bridge.py' -v
```

For π0.5 use a CUDA GPU with BF16 support. The reference environment uses PyTorch 2.9.0 with CUDA 12.8 and Triton 3.5.0. Keep the whole model folder together. Allow about 16 GB for the files in addition to the Python environment.

```sh
export POLICY="$PWD/runs/pi05-expertmixed-3000"
uvx --from huggingface-hub hf download StanleyYang/so101-pi05-multitask-expertmixed-3000 --local-dir "$POLICY"
(cd "$POLICY" && sha256sum -c SHA256SUMS)
export PI05_BASE="$POLICY/base"
bash "$POLICY/prepare_base.sh"
uv pip install --python .venv/bin/python -r "$POLICY/requirements.txt"
.venv/bin/python -m scripts.run_ta_policy "$POLICY/dummy_eval.py" --task lift --seed 0 --max-steps 16
```

The 16-command run is a connection check. A timeout at this limit is normal. Omit `--max-steps 16` for up to 1,350 commands (45 s of simulated time). Choose `--task stack` or `--task sort` to switch tasks. The example prints the termination reason, command count, physics ticks and the number of commands clipped by the TA console.

The base script verifies existing files first. To reuse a local base, point `PI05_BASE` at the directory containing `model.safetensors` and `tokenizer.model`. The release checkpoint is `step_03000.safetensors`, SHA-256 `58ac624ad54e90e0f040f239a106bf1c894c427a3eae051e479c13b35d47a90d`. The policy checks all three digests when it first loads. Keep using `.venv/bin/python` after the extra install so the project environment retains the policy dependencies.

## The contract

| Task | Console prompt | Config | RGB keys | State and output order |
|---|---|---|---|---|
| Lift | `lift the cube` | `single_arm` | `front`, `wrist` | right |
| Stack | `stack the red cube on the green cube` | `single_arm` | `front`, `wrist` | right |
| Sort | `sort the cubes by color` | `dual_arm` | `front`, `left_wrist`, `right_wrist` | **left, right** |

Each camera supplies one uncropped `uint8` RGB array of shape `(480, 640, 3)`. Single-arm `wrist` means the right wrist. The simulator already supplies RGB. The live console converts OpenCV BGR to RGB. The model handles resizing and padding internally. Lift also accepts the training prompt `lift up the red cube`.

Every arm has six values in this order.

| Index | Channel | TA normalized units | Simulator units |
|---|---|---|---|
| 0 | shoulder pan | −100 to 100 | degrees |
| 1 | shoulder lift | −100 to 100 | degrees |
| 2 | elbow flex | −100 to 100 | degrees |
| 3 | wrist flex | −100 to 100 | degrees |
| 4 | wrist roll | −100 to 100 | degrees |
| 5 | gripper opening | 0 to 100% | 0 to 100% |

1. **Reset once per episode.** The [file adapter](../../guidance/track1_robot_console/scripts/policy_adapter.py) calls `DummyPolicyConfig(policy_type=...)`, `DummyPolicy(config=...)`, `reset()` and `enable_normalized()`. Call `adapter.reset(task_name=task, normalized=True)` even when repeating the same task. This clears queued targets and policy history.
2. **Read measurements.** Give the adapter `{"images": rgb, "state": {"right_arm": q_right}, "task": {"name": task, "prompt": prompt}}`. For Sort put `left_arm` first, followed by `right_arm`. Each joint vector is a finite float32 array of shape `(6,)`. The adapter adds `state["arm"]` as a right-arm alias and passes the prompt at the top level to `get_actions`.
3. **Plan and dispatch.** The policy predicts a 20-step plan and returns its first eight absolute position targets as float32 `(8, 6)` or `(8, 12)`. The adapter's `get_action` returns **one row** per call. The [controller](../../guidance/track1_robot_console/scripts/robot_console.py) calls that method and applies range checks. Use its returned rows in arm order. Never add the measured state to a target or create a second queue.
4. **Advance once and read again.** At 30 Hz the simulator takes one flat command and runs up to eight 240 Hz physics ticks. Stop on either `terminated` or `truncated`. Feed the next measured state back to the controller. The policy uses the current and preceding planning observations. It receives no scene coordinates, episode ID or success flag.

The wrapper limits the change per command to `[3, 4, 4, 3, 3, 8]` per arm in normalized units, starting at the first measured state and then using the preceding issued target. This is part of the evaluated model package. The TA controller separately clips to the calibrated absolute ranges. Keep one copy of each operation. The runner's `console_clipped_commands` counts only the latter.

## Swapping the backend

**Simulation.** The runner reuses the supplied `Controller.action` and `PolicyFileAdapter`. It divides measured joint angles by the per-follower scale before inference, then multiplies each checked target by the same scale before `env.step`. For the first five channels the scale is `span_ticks × 360 / (4095 × 200)`. The jaw scale is 1. Use [demo_degrees](../../src/so101/actuator/ta.py) for the simulator's calibration. Each arm has its own spans. The built-in console simulation plays a recorded Lift episode. Use the physical runner for closed-loop responses to new actions.

**TA hardware.** Keep the same policy folder, prompts, arm order and Normalized setting. Load `dummy_eval.py` in the [supplied console](../../guidance/track1_robot_console/README.md) and let it own the cameras, actual follower calibration IDs, limits, readiness checks, timing and motor writes. Leave simulator degree conversion and simulated calibration on the simulator side. Use the course's supervised procedure before enabling any motion. The model has no verified hardware result. Inference time and memory on the TA host still need measurement.

## Reproduce a matched start

Seeded runs need no demonstrations. For recorded starts, place the TA parquet files under `dataset/lerobot-v3/real/{lift,stack,sort}/data/*/*.parquet`. Run either command below from the project root.

```sh
.venv/bin/python -m scripts.run_ta_policy "$POLICY/dummy_eval.py" --task stack --episode 25
.venv/bin/python -m scripts.run_ta_policy "$POLICY/dummy_eval.py" --validation
```

The runner sets the initial layout and arm state, then uses the policy throughout. The [physical drive notes](physical-drive.md) give the separate TA command replay, calibration limits and results. The [course brief](../../guidance/track1_details/track1_realworld_details.pdf) describes position control and `get_actions` in sections 3.2 and 3.4.
