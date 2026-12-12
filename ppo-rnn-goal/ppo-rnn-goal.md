# Goal-conditioned PPO-RNN

## Architecture

```mermaid
flowchart LR
    observation["Symbolic observation · 1,345 features"] --> encoder["Frozen dense encoder · 512 + ReLU"]
    encoder --> gru["Frozen GRU · 512"]
    reset["Episode reset flag"] --> gru
    gru --> actor["Frozen actor · 512 → 512 → 17"]
    gru --> critic["Frozen critic · 512 → 512 → 1"]
    gru --> adapter["Trainable adapter · 544 → 128 → 17"]
    goal["Goal ID · 32-dimensional embedding"] --> adapter
    actor --> policy["Categorical policy · 17 actions"]
    adapter -->|"Add residual for non-neutral goals"| policy
```

The adapter concatenates the new GRU state with a learned embedding for one of 22 goals or neutral. Its hidden layer uses ReLU and its output starts at zero. Neutral goal ID 0 uses the original actor logits exactly. The recurrent carry and value estimate depend only on the observation history.

Adam updates only the 72,689 adapter parameters. Action imitation fits the demonstrated actions for each goal. The contrastive loss scores the demonstrated goal-action assignments above the swapped assignments at the first differing action of sibling rollouts that share an observation and action history.

## Learning curves

![Action imitation loss, goal contrastive loss, and held-out goal completion over 300 optimizer updates](learning-curve.png)

The saved-rollout run used seed 0 and held out one base episode. Training losses are 10-update moving averages. Each checkpoint was evaluated on the same 12 goal trials with a 30-step limit and matched random keys.

The conditioned policy reached the requested goal first in 8 of 12 trials at updates 250 and 300. Neutral PPO-RNN reached 7 of 12 throughout.
