# SO-101 DAgger with command and feedback history

[Design and training specification](spec.md) · [Round 16 on Hugging Face](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/tree/round-16) · [All 60 evaluations](outputs/DAgger-canonical.md) · [Motor coverage](outputs/DAgger-canonical-coverage.md) · [Source history](provenance/README.md)

One policy controls Lift, Stack and Sort. It starts from **actor 0 of the original round 82 ensemble** and learns from fresh rollouts in the original simulator. A gated GRU reads the last 16 pairs of arm commands and measured positions. At initialization the gate is zero, so the new inputs leave the original policy's predictions unchanged. Training adds randomized execution errors to the simulator's moderate randomization. The expert keeps its step limits. The student can compensate for bias and delay within the absolute joint limits.

## What the scores mean

| Round | Lift | Stack | Sort | Total | Cumulative optimizer steps |
|---|---:|---:|---:|---:|---:|
| [0, original actor 0](reports/evaluation/eval-physical-0000.json) | 2/5 | 0/3 | 0/3 | 2/11 | 0 |
| [9, before the restart](reports/evaluation/eval-physical-0009.json) | 5/5 | 3/3 | 0/3 | 8/11 | 8,016 |
| [16, released](reports/evaluation/eval-physical-0016.json) | 5/5 | 3/3 | 3/3 | **11/11** | 17,835 |
| [48](reports/evaluation/eval-physical-0048.json) | 5/5 | 3/3 | 3/3 | **11/11** | 77,167 |
| [59, last completed](reports/evaluation/eval-physical-0059.json) | 5/5 | 3/3 | 2/3 | 10/11 | 100,757 |

The evaluation uses the [physical-servo simulator](https://github.com/pakhomovee/embodied-ai-vlm/tree/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4) and the same 11 recorded starting conditions every round. The policy gets observations and a task ID. Recorded actions are never played back to solve the task. The actor outputs direct follower angles, with zero extra calibration offsets and the training gripper controller. It executes five ticks per decision at 30 Hz. The name `physical` in the reports refers to the motor simulation. These scores do **not** establish performance on a real robot or new starts. Training stopped during collection for round 60.

The [round table](reports/rounds.csv) gives the training budget and checkpoint SHA-256. The [episode table](reports/episodes.csv) includes all 660 outcomes. Run `python3 verify_release.py` from this directory to check the published records offline with Python 3.12. This reads the saved results and does not start training.

## Get the code and environment

Use Linux, Git, Python 3.12 and uv. The recipe uses the repository's assets and guidance files through relative symlinks. Keep the checkout intact. The second checkout supplies the frozen evaluation simulator. The training simulator is already included in [trainer](trainer).

```bash
git clone --branch codex/dagger-motor-history https://github.com/pakhomovee/embodied-ai-vlm.git
cd embodied-ai-vlm
export LAB="$HOME/so101-lab"
mkdir -p "$LAB"
export D1_SIM="$LAB/physical"
git worktree add --detach "$D1_SIM" 256cc90f64cde6bc86ef34b2b0f1ac2162949dc4
uv venv --python 3.12 "$LAB/env"
source "$LAB/env/bin/activate"
cd experiments/dagger-motor-history
uv pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
python verify_release.py
```

## Load or evaluate the released checkpoint

For inference alone, the [model card](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/blob/round-16/README.md) includes a standalone CPU example with Safetensors. For the simulator, download the original training checkpoint. The following commands verify the exact file and exercise all three tasks through the evaluation wrapper on CPU with synthetic inputs.

```bash
uvx --from huggingface_hub hf download StanleyYang/so101-multitask-dagger-motor-history \
  round-0016.pt --revision round-16 --local-dir "$LAB/r16"
export R16="$LAB/r16/round-0016.pt"
python verify_release.py --checkpoint "$R16"
python run.py evaluate --storage "$LAB/eval16" --checkpoint "$R16" --check-only
```

For a scored evaluation, point `REAL` to an authorized local copy of the TA recordings. Keep the `dataset/lerobot-v3/real` suffix. Each of `lift`, `stack` and `sort` needs its `data/*/*.parquet` files. The pinned simulator supplies the fixture table. The files supply the recorded initial joint positions. Rendering requires NVIDIA Vulkan, even though the actor runs on CPU. Set `NVIDIA_ICD` if your NVIDIA ICD manifest differs from `/usr/share/vulkan/icd.d/nvidia_icd.json`.

```bash
export REAL="/path/to/dataset/lerobot-v3/real"
python run.py evaluate --storage "$LAB/eval16" --checkpoint "$R16"
```

Results go to `$LAB/eval16/so101-dagger3-capped-expert-r9/follower-calibrated-v1/` under `reports` and `validation`. The runner reuses verified completed cases in the same directory. Choose an empty directory for an independent repeat.

## Train from the original actor

Use the same environment and evaluation inputs as above. [The source checkpoint](https://huggingface.co/StanleyYang/so101-multitask-22854fb2/tree/ec79519d2e0f2fbb069cac5006db32e6d2bf976c/runs/22854fb2efef489d8891df28c087a6ab/round-000082) contains three actors. Initialization checks the SHA-256, imports actor 0 only and starts a fresh optimizer and replay buffer. No old ensemble replay is consumed. The preparation step uses CPU only.

```bash
export PARENT="runs/22854fb2efef489d8891df28c087a6ab/round-000082/checkpoint.pt"
uvx --from huggingface_hub hf download StanleyYang/so101-multitask-22854fb2 "$PARENT" \
  --revision ec79519d2e0f2fbb069cac5006db32e6d2bf976c --local-dir "$LAB/base"
export R82="$LAB/base/$PARENT"
export STORAGE="/path/on/large-drive/so101-history"
python run.py prepare --storage "$STORAGE"
```

Choose a dedicated empty directory **outside** the repository. Allow roughly 5–6 GiB of replay per round, an additional copy for round 10 relabeling, checkpoints, and at least 12 GiB free for the storage guard. Plan for about 120 GiB through round 16. The training code checks for a 4090 on GPU 0. The original used an RTX 4090 Laptop GPU. Use the following command only when ready to allocate the GPU.

```bash
python run.py train --storage "$STORAGE" --through 16
```

`--through` is inclusive. Use 59 to follow all completed rounds. Each round retains 4,000 new decisions per task. Training draws each window once, adds 12,000 prioritized draws and interleaves age-weighted replay in batches of 64. See [the exact per-round budgets](outputs/DAgger-canonical.md).

1. **Rounds 0–9.** Test the zero-gated initialization, then train with the original expert and student step limits. The launcher materializes and verifies the recorded [early code changes](variants) in the storage directory.
2. **Round 10.** Copy round 9 into the collection and corrected training directories. Collect the selected student states with both step limits removed. Replay those states on CPU with the original expert to regenerate the labels. Only the corrected labels enter the optimizer. The [spec](spec.md#round-10-restart) explains the remaining selection bias and the checks made on the recorded run.
3. **Rounds 11 onward.** Continue with a capped expert and uncapped student. Evaluate every checkpoint on the pinned simulator. The launcher serializes collection and evaluation for one GPU. The recorded run sometimes overlapped them and backfilled the early evaluations.

The three storage directories are `so101-dagger1-20261227` for rounds 0–9, `so101-dagger2-uncapped-r9` for the round 10 selection and `so101-dagger3-capped-expert-r9` for the corrected run. The last directory contains the round 9 fork, later checkpoints, evaluation reports and generated `outputs`. Keep all three directories together for replay. To stop between stages, create `$STORAGE/STOP`. Remove it and rerun the same command to resume from the files present. A `STOP` file inside a stage also activates that stage's own stop checks.

## Scope of the release

The [source record](provenance/README.md) distinguishes frozen code from packaging changes. The published path was checked on CPU for initialization parity, policy inputs and outputs, simulator prefixes and the evaluation wrapper. The scores come from the original run. A new end-to-end GPU run was not performed for publication and exact replay selection may vary between runs. The model files live on Hugging Face. The TA dataset, raw replay, episode arrays and all other checkpoints stay outside this Git branch. A full training-state checkpoint includes optimizer and RNG state, but resuming the same DAgger run also requires the historical replay.
