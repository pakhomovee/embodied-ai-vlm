# Model Architectures

This document describes the two policy networks used in this repository:

- **CrafterVPT** (tiny / base / large): a pixel-based IMPALA CNN + Transformer-XL policy from [crafterdojo](../crafterdojo/README.md).
- **PPO-RNN expert**: a symbolic-observation GRU actor-critic from [craftax-ReMDM-planner](../craftax-ReMDM-planner/README.md).

Sizes were taken from the source code, the model configs, and the checkpoint tensor headers, not only from the READMEs.

## Summary

| Model | Input | Output | Parameters | Checkpoint file |
|---|---|---|---|---|
| CrafterVPT-tiny | 144×144×3 RGB frame sequence | 17 action logits + 1 value | 3,232,165 | `tiny.safetensors` (12.9 MB) |
| CrafterVPT-base | 144×144×3 RGB frame sequence | 17 action logits + 1 value | 15,859,957 | `base.safetensors` (63.5 MB) |
| CrafterVPT-large | 144×144×3 RGB frame sequence | 17 action logits + 1 value | 64,278,101 | `large.safetensors` (257.1 MB) |
| PPO-RNN expert | 1,345-dim symbolic observation + reset flag | 17 action logits + 1 value | 3,323,922 | Orbax checkpoint at `1000000000/default/` (~35 MB) |

Parameter counts are exact. Checkpoint sizes are file sizes. The VPT checkpoints store fp32 weights, so the weights alone are 12.3 MiB, 60.5 MiB and 245.2 MiB.

---

## CrafterVPT (tiny / base / large)

Source: [crafterdojo/upstream/src/crafterdojo/model/vpt/lib/](../crafterdojo/upstream/src/crafterdojo/model/vpt/lib/), configs in [crafterdojo/upstream/models/vpt/](../crafterdojo/upstream/models/vpt/).

### Inputs and outputs

- **Input:** a sequence of RGB frames, each `144 × 144 × 3`. Pixels are scaled by `1/255` into `[0, 1]` (`ImgPreprocessing`, `scale_img=True`, no mean/std statistics).
- **Output:**
  - Policy: a categorical distribution over **17** discrete actions (log-softmax over logits).
  - Value: one scalar per frame. It is an EWMA-normalized head, so the output is denormalized.
  - Recurrent state: a Transformer-XL style attention memory.

### Hyperparameters per size

| | tiny | base | large |
|---|---|---|---|
| `impala_width` | 1 | 1 | 4 |
| CNN channels per stack | 16 / 32 / 32 | 16 / 32 / 32 | 64 / 128 / 128 |
| Flattened CNN output | 32·18·18 = 10,368 | 10,368 | 128·18·18 = 41,472 |
| Dense after CNN | 256 | 256 | 256 |
| `hidsize` | 128 | 512 | 1024 |
| Transformer blocks (`n_recurrence_layers`) | 2 | 4 | 4 |
| Attention heads | 4 | 4 | 8 |
| Attention memory (`attention_memory_size`) | 128 | 128 | 128 |
| Training chunk (`timesteps`) | 64 | 64 | 64 |
| Attention context (`memory − timesteps`) | 64 frames | 64 frames | 64 frames |
| Attention mask | clipped causal | clipped causal | clipped causal |
| Parameters | 3,232,165 | 15,859,957 | 64,278,101 |
| Tensors in safetensors | 100 | 132 | 132 |

### Layer stack (in forward order)

1. **Image preprocessing:** divide by 255.
2. **IMPALA CNN** (`ImpalaCNN`), 3 downsampling stacks. Each stack has:
   - a 3×3 conv (first conv of the stack),
   - a 3×3 max-pool with stride 2,
   - 2 residual `CnnBasicBlock`s, each with two 3×3 convs and GroupNorm.

   That is 5 convs per stack and **15 conv layers** in total. Spatial size goes 144 → 72 → 36 → 18.
3. **CNN dense:** LayerNorm(10,368 or 41,472) → Linear(→ 256, no bias) → ReLU.
   - Verified tensors: `dense.layer.weight` `[256, 10368]` (tiny/base), `[256, 41472]` (large).
4. **Image linear:** LayerNorm(256) → Linear(256 → `hidsize`) → ReLU.
5. **Transformer-XL stack:** `n_recurrence_layers` residual blocks. Each block has:
   - `x = x + Attn(LN(x))`. Attention has Q, K, V and output projections, plus a relative-position term (`r_layer`, 10 basis functions per head, `b_nd` basis of shape `[10, 64]`).
   - `x = x + mlp1(ReLU(mlp0(LN(x))))`, where `mlp0` maps `hidsize → 4 · hidsize` and `mlp1` maps back to `hidsize`.
6. **Last layer:** ReLU → LayerNorm → Linear(`hidsize` → `hidsize`, no bias) → ReLU → final LayerNorm(`hidsize`).
   - Verified tensors: `lastlayer.layer.weight` `[hidsize, hidsize]`, `final_ln.weight` `[hidsize]`.
7. **Policy head:** Linear(`hidsize` → 17). Verified: `pi_head.linear_layer.weight` `[17, hidsize]`, `bias` `[17]`.
8. **Value head:** Linear(`hidsize` → 1) with an EWMA normalizer.

### Layer counts

| Component | tiny | base | large |
|---|---|---|---|
| Conv layers (IMPALA) | 15 | 15 | 15 |
| Max-pool layers | 3 | 3 | 3 |
| Dense layers (CNN + image linear) | 2 | 2 | 2 |
| Transformer blocks | 2 | 4 | 4 |
| Attention layers | 2 | 4 | 4 |
| MLP layers inside blocks | 4 | 8 | 8 |
| Last layer + policy head + value head | 3 | 3 | 3 |

### Notes

- The READMEs list file sizes in MB (decimal). The file sizes match: 12.9 MB, 63.5 MB and 257.1 MB.
- Parameter totals are read from the safetensors headers. Per-block parameter count for base is 3,170,472.

---

## PPO-RNN expert (Craftax-Classic symbolic)

Source: [craftax-ReMDM-planner/Craftax_Baselines/ppo_rnn.py](../craftax-ReMDM-planner/Craftax_Baselines/ppo_rnn.py) (`ActorCriticRNN`, `ScannedRNN`). Config: [config.yaml](../craftax-ReMDM-planner/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M/config.yaml). Checkpoint: [1000000000/default/](../craftax-ReMDM-planner/checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M/1000000000/default/).

### Inputs and outputs

- **Input:** a symbolic observation vector of **1,345** features (`Dense_0` kernel `[1345, 512]`), plus a per-step `dones` flag that resets the recurrent state.
- **Recurrent state:** GRU hidden state of width **512**.
- **Output:**
  - Policy: categorical distribution over **17** actions (`Dense_3` kernel `[512, 17]`).
  - Value: one scalar (`Dense_6` kernel `[512, 1]`).
  - New hidden state.

### Layer stack

1. **Embedding:** Dense(1345 → 512) → ReLU.
2. **Recurrent core:** `ScannedRNN` wraps `nn.GRUCell(features=512)` and runs over time. The carry is reset to zeros where `dones` is set.
3. **Actor head:** Dense(512 → 512) → ReLU → Dense(512 → 512) → ReLU → Dense(512 → 17) (logits).
4. **Critic head:** Dense(512 → 512) → ReLU → Dense(512 → 512) → ReLU → Dense(512 → 1) (value).

The code uses ReLU in the networks. The `ACTIVATION: tanh` key in `config.yaml` is not read by `ActorCriticRNN`.

### Exact sizes

| Tensor | Shape | Parameters |
|---|---|---|
| Dense_0 (embedding) | 1345×512 + 512 | 689,152 |
| Dense_1 (actor) | 512×512 + 512 | 262,656 |
| Dense_2 (actor) | 512×512 + 512 | 262,656 |
| Dense_3 (actor logits) | 512×17 + 17 | 8,721 |
| Dense_4 (critic) | 512×512 + 512 | 262,656 |
| Dense_5 (critic) | 512×512 + 512 | 262,656 |
| Dense_6 (critic value) | 512×1 + 1 | 513 |
| GRUCell_1 | 6 kernels of 512×512, 4 biases of 512 | 1,574,912 |
| **Total** | | **3,323,922** |

Checkpoint files:

- The weights in the `params` tree total 12.68 MiB in fp32.
- The Orbax checkpoint directory is about 35 MB on disk. The `_METADATA` tree also contains optimizer state (`opt_state`).

### Layer counts

| Component | Count |
|---|---|
| Dense layers | 7 (1 embedding, 3 actor, 3 critic) |
| GRU cells | 1 |
| Hidden layers of width 512 | 5 (embedding plus 2 actor plus 2 critic) |
| Output heads | 2 (17 logits, 1 value) |

### Training configuration (from `config.yaml`)

- `NUM_ENVS` 4096, `NUM_STEPS` 128, `TOTAL_TIMESTEPS` 1e9
- `LR` 2e-4, `GAMMA` 0.99, `GAE_LAMBDA` 0.8, `CLIP_EPS` 0.2, `ENT_COEF` 0.01, `VF_COEF` 0.5
- `LAYER_SIZE` 512
