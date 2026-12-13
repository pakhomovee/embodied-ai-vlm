# Goal-conditioned PPO-RNN v3

The training entry point is `train.py`.

## FiLM on the actor head

Freeze all pretrained PPO-RNN weights. Apply FiLM directly before the ReLU in each of the actor's two hidden layers. Both layers share a learned 32-dimensional outcome embedding. Each has its own linear projection from 32 to 1,024 outputs, split into 512 scale adjustments and 512 shifts.

```python
e = outcome_embedding(goal)
h = gru_output
for dense, film in [(actor_dense_1, film_1), (actor_dense_2, film_2)]:
    scale, shift = jnp.split(film(e), 2, axis=-1)
    h = jax.nn.relu((1 + scale) * dense(h) + shift)
logits = actor_output(h)  # 17 actions
```

Initialize the embedding randomly and both FiLM projection weights and biases to zero. This reproduces the pretrained policy for every goal at initialization. For neutral goal 0, bypass FiLM at both layers throughout training and evaluation. Use this same unconditioned actor for the KL reference. The recurrent state and critic remain goal-independent.

## Collection

Use the frozen, unconditioned policy to generate base episodes. Select branch points every 15 steps and after detected events. At each point, identify possible outcomes using the current state: targets must be on screen, and inventory, station and other outcome-specific requirements must be met. Exclude outcomes just completed at the branch point.

For each selected outcome, run several stochastic rollouts from the same branch state and recurrent carry, using the current conditioned policy. Roll out for at most 20 steps and stop at the first detected outcome:

- **Success:** the requested outcome occurs first.
- **Failure:** a different outcome occurs first.
- **Discard:** no outcome occurs within 20 steps, or simultaneous outcomes make the first outcome ambiguous.

Keep only successful rollouts for training. A branch point and requested outcome with zero successes contributes no training data. Log failures for statistics and future ablations. Give them no gradient and do not relabel them.

## Success-only training

Freeze a snapshot of the conditioned policy for each collection round. Store the sampled action's log probability at every step. Train only the outcome embedding and the two FiLM projections using a PPO-style clipped objective with positive speed weights. Backpropagate through the frozen actor layers so both projections receive gradients. No critic updates or advantage estimation are needed.

For each successful trajectory of length `T`, use weight `w = 1 / sqrt(T)`. At each step compute the following terms.

- `r = exp(log π_current(a | s, goal) − log π_collection(a | s, goal))`
- `L_step = −min(r, clip(r, 0.8, 1.2)) + β KL(π_current(· | s, goal) || π_frozen(· | s))`

Average the step losses within each trajectory, then take the weighted mean across trajectories using `w`. This gives faster successes more influence without giving longer runs extra weight for having more steps. Skip updates if the round has no training successes.

Start with `β = 0.01` and monitor mean KL and the fraction of ratios above 1.2. With positive weights, clipping removes the incentive to raise the sampled action's probability beyond 1.2 times its collection probability. The KL term anchors the full action distribution to the original unconditioned policy. Disable dropout during collection and loss computation so the probability ratios are consistent.

## Outcome selection

For each outcome, log attempted rollouts, successes, failures, timeouts, ambiguous endings, retained rollouts and actual training samples drawn. Compute success rate as successes divided by **all attempts before filtering**, including discarded rollouts and groups with zero successes. Keep validation statistics separate.

Use the rolling success rate over the most recent 100 training attempts per outcome. As starting settings, require at least 30 attempts per outcome and at least two qualifying outcomes. At each round boundary, compare each qualifying outcome with the median rate across qualifying outcomes, including paused ones. Pause regular collection for outcomes more than 15 percentage points above the median. Every third round, retry paused outcomes at eligible branches and include these attempts in the rolling statistics. Resume regular collection when the gap falls to 5 percentage points or less.

## Starting settings

- **Collection:** 21 rounds of 20 base episode IDs, each up to 300 steps. Hold out 10% of the 420 IDs by whole episode for validation.
- **No replay across rounds.** Train only on retained rollouts from the current round. Discard them after the round's updates and keep the outcome statistics across rounds.
- **Optimizer** — Run 100 AdamW updates per round with learning rate 0.001 and weight decay 0.0001.
- **Evaluation:** Every three rounds, compare conditioned and neutral policies on 200 matched held-out trials for up to 30 steps. Success requires the requested outcome to be the first detected event, without simultaneous events. Save the checkpoint with the best conditioned success rate.

Run four conditioned rollouts per eligible branch and outcome. Each update samples 64 successful trajectories uniformly with replacement from the current round, masks steps beyond each trajectory’s first outcome, and applies the speed-weighted reduction above.

## Results

HPC job `1993546` completed all 21 rounds in 1h 34m. The conditioned policy reached **46.5% (93/200)** first-outcome success on matched held-out trials at round 21, up from 12.5% at round 3. The frozen neutral policy scored **10% (20/200)** on the same trials. The best checkpoint came from round 21.

![Learning curves](results/learning_curves_1993546.png) · 
[Run metrics](results/metrics_1993546.jsonl) · [Outcome analysis](OUTCOME_ANALYSIS_V3.md)

## Gameplay viewer

Run this from the repository root to watch the trained agent in Craftax.

```bash
uv run --project ppo-rnn-goal-v3 --frozen python ppo-rnn-goal-v3/ppo_rnn_goal_v3_player.py
```

Open [the gameplay player](http://127.0.0.1:8768) if the browser stays closed. The viewer loads `ppo-rnn-goal-v3/artifacts/1993546/best.msgpack` if present, or `ppo-rnn-goal-v3/artifacts/best.msgpack` for a local run.
