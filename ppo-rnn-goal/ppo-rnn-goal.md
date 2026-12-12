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

## Training methodology

The HPC run collected fresh trajectories from the frozen pretrained PPO-RNN each round. At selected states it sampled 64 short branches from the same world state and recurrent carry, using an action prior that favors movement and interaction. It kept the shortest valid branch for each feasible goal when at least two distinct goals were reached. Each retained branch ends at its first detected goal event and supplies the actions to imitate under that goal.

The frozen network encodes the branch observations and recurrent history. The adapter is trained with cross-entropy on the branch actions plus an equally weighted contrastive loss on pairs that diverge after a shared observation and action history. Adam uses a learning rate of 0.001 and batches of 128 action examples and 128 pairs. The run used four base episodes and 300 updates per round, completing 21 rounds and 6,300 updates.

There is no fixed number of updates per branch. Each update samples action examples and contrastive pairs with replacement from the current round's data. An individual action example is therefore sampled about `300 × 128 / number of action examples` times per round on average. For example, round 1 had 231 action examples, so each was sampled about 166 times on average.

## Learning curves

![Training losses and held-out goal completion for HPC run 1989141](hpc-learning-curve.png)

Losses show individual updates and a 100-update moving average. Seven checkpoints were evaluated on the same 25 trials from two held-out base episodes, with matched random keys and a 30-step limit. A trial succeeds when the requested goal is the first detected event, without simultaneous goal events. The final adapter succeeded in 12/25 trials versus 8/25 for neutral; the best evaluated checkpoints reached 15/25. These results use a small held-out set.

The waves in training loss follow the round boundaries: each round replaces the training data with fresh branches, so loss rises on the new examples and falls as the adapter fits them over 300 updates. For example, imitation loss in round 2 fell from 1.83 to 0.029. A low loss at the end of a round measures fit to that round's data, not generalization by itself.
