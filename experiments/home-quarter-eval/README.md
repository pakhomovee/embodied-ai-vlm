# Home Copy evaluation for SO-101 DAgger round 16

The student trained with the Q23 quarter-speed teacher completed **34/40 Lift** and **34/40 Stack** cases on the randomized simulator development set. It also completed all ten fixed starts. The held-out test was never used here. These measurements do not establish performance on a physical arm.

| Condition | Cases per task | Lift wins | Stack wins |
|---|---:|---:|---:|
| All randomized | 40 | 34 (85%) | 34 (85%) |
| Native motor | 12 | 12 | 11 |
| Moderate motor disturbance | 20 | 14 | 16 |
| Strong motor disturbance | 8 | 8 | 7 |
| Fixed starts, reported separately | 5 | 5 | 5 |

The motor rows partition the 40 randomized starts. Both tasks use the same five fixed seed numbers. Identify a case by its slot, or by task and seed together.

## Reproduce the recorded scores on a CPU

This command runs the original success rules against the stored simulator measurements. It needs only Python 3.12 and NumPy. It works without access to the model.

```bash
git clone --depth 1 --single-branch --branch codex/home-quarter-eval \
  https://github.com/pakhomovee/embodied-ai-vlm.git
cd embodied-ai-vlm/experiments/home-quarter-eval
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python -m unittest -v test_scoring
python rescore.py
```

Expect both randomized rows to report **34/40** and both fixed rows to report **5/5**. The script checks the SHA-256 of the plan and the evidence, recomputes the score from tick 1 in every case, and compares each result with [reference.json](reference.json). It verifies the outcome, elapsed ticks, longest hold, first grasp, first lift and first placement. It fails if any differ.

The compressed [evidence.npz](evidence.npz) contains the simulated measurements consumed by [Score.step](scoring.py). For each slot, `f` holds packed grip, green-on-table, red-on-green and two arm-clear flags. The `z` array holds the red hull’s lowest height on gripped ticks. The `p` arrays contain qualifying Lift poses. The `v` arrays contain linear and angular velocities of both blocks while supported and clear for Stack. The replay reads no success labels or dwell counters as inputs. It checks scoring only. Running the policy again also tests vision, inference, contact generation and physics.

## Run the model from scratch in simulation

Use the same checkout and active environment. Fresh rollouts require Linux, a C++17 compiler, an NVIDIA GPU with CUDA and Vulkan support, and access to the [private Hugging Face model](https://huggingface.co/StanleyYang/so101-home-dagger-quarter). The original evaluation used Python 3.12.3, SAPIEN 3.0.3, an RTX 4090 Laptop GPU with 16 GB, driver 595.91.07 and eight render workers.

```bash
python -m pip install torch==2.9.0 torchvision==0.24.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
hf auth login
hf download StanleyYang/so101-home-dagger-quarter round-0016.pt \
  --revision 2c509fa9dd5f308562a7f02cff6c5ba486daa8c0 --local-dir weights
sha256sum -c checkpoint.sha256
./run.sh weights/round-0016.pt --workers 8 --output results/round-0016.json
```

The full run starts 90 fresh episodes. It reads only the model parameters and buffers from the checkpoint. It uses [plan.json](plan.json) for the fixed geometry, layout variants, seed and disturbance switches of every case. Its metadata describes the original case generator, while the evaluator uses the quarter-speed run’s student. It never reads stored trajectories as policy inputs. The original simulator, assets and calibration files come from [8308d80](https://github.com/pakhomovee/embodied-ai-vlm/commit/8308d80e903afd0bba0706a15628c08888dc04ce), the parent of this evaluation branch. Keep the rest of the checkout in place.

For a quick installation check, add `--smoke --workers 1` and choose a new output file. This checks one fixed case per task and reports no aggregate rate. The launcher accepts the same release’s `model.safetensors` as an alternative to the training checkpoint. For another compatible Home student, pass the matching file and its expected `--sha256`. Leave the case plan unchanged for comparisons.

The output JSON records the actual checkpoint hash, plan hash, inference settings, ten aggregate rows, individual episode results and motion statistics. For the pinned weights, `changed_outcome_slots` lists wins or failures that changed relative to the recorded evaluation. The program refuses to overwrite a previous output. Use one to eight render workers. Fewer workers reduce memory use. Concurrent requests are grouped into FP32 CUDA graphs of width one or four. Request timing, GPU kernels and physics can change trajectories even on the same starts. Report fresh results as a separate measurement. Use the CPU command to check the exact historical result.

### Independent fresh run

A fresh run with the downloaded checkpoint and four render workers produced **34/40 Lift and 32/40 Stack**, with 5/5 on both fixed sets. The original used eight workers. All 90 cases matched in layout, simulator settings, motor bias and delay. Four Lift outcomes changed (two gains and two losses) and twelve Stack outcomes changed (five gains and seven losses). The batch counts also differed. The comparison does not isolate a single cause for the changes.

See the [per-case comparison](comparison.csv). To repeat the four-worker configuration, run the following from this directory after installing the dependencies and downloading the weights.

```bash
./run.sh weights/round-0016.pt --workers 4 --output results/four-workers.json
```

## What counts as success

Each episode runs for up to 45 simulated seconds. Scoring happens after every 240 Hz physics tick. After 120 settling ticks the student receives phone and wrist images at 192 × 144 with a 16-tick exposure age. It replans at 6 Hz and executes the first five of 30 predicted commands at 30 Hz. Quarter speed describes the training teacher’s nominal target. Keep the student command clock unchanged. The teacher has no role in evaluation.

- **Lift** requires opposing loaded contacts and the red block’s lowest hull point at least 50 mm above the table for three elapsed seconds. From a qualifying start, center drift may not exceed 3 mm and orientation drift may not exceed 3°. The scorer tracks all viable hold starts.
- **Stack** requires a prior grasp, red supported on green, green supported on the table, both blocks clear of the arm and both quiet for 120 consecutive ticks. Quiet means linear speed at most 0.01 m/s and angular speed at most 0.2 rad/s.

The simulator keeps calibration, motor bias, delay, jitter gating and native actuator limits. [episodes.py](episodes.py) contains the student loop extracted from the training harness. [rollout.py](rollout.py) runs the renderer workers, [fast_policy.py](fast_policy.py) handles inference and [home.py](home.py) applies the motor model and ticks the scorer. The standalone launcher omits training, replay sampling and local storage management.
