# Goal-conditioned PPO-RNN v2

The frozen PPO-RNN supplies its recurrent output, first actor activation and baseline logits to a residual goal adapter. Episode-split held-out branches provide validation and matched neutral/conditioned evaluation. The original adapter is available with `Config.architecture="v1"`.

## Architecture

```mermaid
flowchart LR
    observation["Symbolic observation · 1,345 features"] --> encoder["Frozen dense encoder · 512 + ReLU"]
    encoder --> gru["Frozen GRU · 512"]
    reset["Episode reset flag"] --> gru
    gru --> actor1["Frozen actor first layer · 512 + ReLU"]
    actor1 --> actor2["Frozen actor remaining layers · 512 → 17"]
    gru --> critic["Frozen critic · 512 → 512 → 1"]
    gru --> concat["Concatenate · 1,073 features"]
    actor1 --> concat
    actor2 --> concat
    goal["Goal ID · 32-dimensional embedding"] --> concat
    concat --> adapter["Trainable adapter · 1,073 → 128 → 17"]
    actor2 --> policy["Categorical policy · 17 actions"]
    adapter -->|"Add residual for non-neutral goals"| policy
```

The adapter receives the frozen GRU output, the first actor activation, baseline logits and goal embedding. Its hidden layer uses ReLU and optional dropout; its output layer starts at zero. Neutral goal 0 uses the original actor logits exactly. The recurrent carry and value depend only on observation history. The v2 adapter and embedding have 140,401 trainable parameters.

Defaults: 20 base episodes per round, 10% held out, 100 updates per round, unlimited replay groups, 128 action examples and 128 sibling pairs per batch, AdamW at 0.001 with weight decay 0.0001, dropout 0.1, equal loss weights, action-frequency exponent 0.5, residual exponent 0, and weight clip 10. Evaluate at least 200 matched trials every three rounds, for up to 30 steps. Settings are in `train.py`; replay limit counts sibling groups. Results and the best validation checkpoint are written to `artifacts/` (or the configured HPC output directory).

## Training methodology and data generation

Training data is generated online from the frozen pretrained PPO-RNN. For each base episode, the collector records states, observations and GRU carries while the expert explores for up to 300 steps. Every 30 steps it checks which goals are feasible and selects a goal; from that branch point it runs one rollout per feasible goal for up to 30 steps, sampling actions from the same expert policy. The sibling branches therefore start from the same state and recurrent carry, while showing what the expert does under different requested goals. Collection uses fresh episodes each round (20 by default).

The trainer uses whole base episodes for its held-out split, keeping all sibling branches from an episode together. It extracts imitation examples from every branch action. For each pair of different-goal branches, it also records the first point where their observations or actions diverge, producing a contrastive example that favors each branch's action under its own goal. The adapter is trained with action imitation plus this sibling-pair contrastive loss; action examples are sampled with goal balancing and inverse-frequency weighting. After each round, held-out branches provide validation losses, and every three rounds matched starts compare conditioned and neutral policies for up to 30 steps. Success counts only when the requested goal is the first detected event.

```sh
(cd ppo-rnn-goal-v2 && uv sync)
(cd ppo-rnn-goal-v2 && uv run python -m unittest -v)
(cd ppo-rnn-goal-v2 && uv run python train.py)
(cd ppo-rnn-goal-v2 && uv run python plot.py)
```

```sh
(cd ppo-rnn-goal-v2 && uv run python viewer.py)
```

Open [http://127.0.0.1:8766](http://127.0.0.1:8766) to select a task, step once, or run freely with the pretrained policy. The viewer loads `checkpoints/1989154/best_adapter.msgpack`; edit `ADAPTER` in `viewer.py` to view another checkpoint.

## Learning curves

HPC job 1989154 completed in 1 hour 46 minutes 55 seconds after 21 rounds (2,100 updates). Training losses are shown at every update, validation losses at each round end, and held-out success every three rounds on 200 matched trials with 95% Wilson intervals.

![Training and validation losses and held-out success](learning-curve-1989154.png)

![Detailed imitation and contrastive loss curves](loss-curve-1989154.png)

At round 21, the conditioned policy succeeded in 138/200 trials (69%), compared with 78/200 (39%) for neutral. The full data is in [metrics-1989154.json](metrics-1989154.json).
