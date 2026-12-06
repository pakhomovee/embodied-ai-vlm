# InternVL playing Craftax Classic

This standalone snapshot contains the InternVL3.5-8B inference server, local episode viewer, simulator-labeled scene benchmark and a fixed-context action-decoding experiment. The viewer sends PNG observations and recent actions to the local model. Use its controls to specify a task, advance one frame, stop or restart an episode. Saved trajectories appear under `exports/trajectories/`.

## GPU inference

On a Linux machine with a CUDA GPU capable of BF16 inference (tested on an RTX 4090), create a Python environment with a CUDA-enabled PyTorch build and matching torchvision. Install the Hugging Face model dependencies in that environment:

```bash
python -m pip install 'transformers==4.57.3' accelerate pillow 'huggingface_hub[cli]<1' safetensors
export INTERNVL_MODEL_DIR="$HOME/models/InternVL3_5-8B-HF"
hf download OpenGVLab/InternVL3_5-8B-HF --revision 741a7d03020411e666c6109218ab71e08151ef86 --local-dir "$INTERNVL_MODEL_DIR"
python -m craftax_pilot.internvl_server --model-dir "$INTERNVL_MODEL_DIR"
```

The listener binds to loopback port 18766 and loads weights on the first inference request. Query `http://127.0.0.1:18766/health` for listener status. If the viewer runs on a different machine, forward that port using your own SSH configuration:

```bash
ssh -N -L 127.0.0.1:18766:127.0.0.1:18766 YOUR_GPU_SSH_ALIAS
```

## Episode viewer

Run these commands from the repository root on the viewer machine. A separate CPU environment avoids GPU dependency conflicts.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r craftax_pilot/requirements.txt
python -m craftax_pilot.watch
```

Open http://127.0.0.1:8765 and click **Start episode**. Manual mode waits for **Next frame**. Game rules are in `context.md`. The InternVL adapter uses greedy decoding, up to 384 generated tokens and an optional quarter-step increment for visual rotary positions.

## Evaluate scene understanding

Both splits, screenshots, questions and simulator answer keys are included. From the CPU environment:

```bash
data=exports/craftax-understanding-v1
mkdir -p "$data/runs"
python -m benchmarks.craftax_understanding.evaluate run "$data" "$data/runs/dev.jsonl" --split dev
python -m benchmarks.craftax_understanding.evaluate score "$data" "$data/runs/dev.jsonl" --split dev
python -m unittest benchmarks.craftax_understanding.test_benchmark
```

The score command runs offline. The [benchmark protocol](benchmarks/craftax_understanding/README.md) describes the 108 scenes, three tracks, held-out split and pair-level scoring.

## Evaluate the action interface

The direct GPU runner compares free greedy generation and constrained generation over all 17 Craftax actions on 16 fixed contexts. The script makes 32 generations and appends predictions and timings to `interface.jsonl`. Use a fresh output directory for each run. Stop the viewer's inference server before running this standalone experiment on the same GPU.

```bash
root="$PWD"
mkdir -p runs/interface-1
cd runs/interface-1
cp "$root/action_interface/contexts.json" .
python "$root/action_interface/gpu_interface.py"
```

Use the GPU environment and set `INTERNVL_MODEL_DIR` to the downloaded checkpoint before running this command.
