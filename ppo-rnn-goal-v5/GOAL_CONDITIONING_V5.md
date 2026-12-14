# Goal-conditioned PPO-RNN v5

V5 uses the [v4 training procedure](../ppo-rnn-goal-v4/GOAL_CONDITIONING_V4.md) with a residual actor adapter based on [v2](../ppo-rnn-goal-v2/GOAL_CONDITIONING_V2.md). Use the same frozen pretrained PPO-RNN as the teacher and initialize the new adapter and AdamW optimizer from scratch.

## Residual actor adapter

Keep the frozen 512-dimensional GRU output and the learned 32-dimensional goal embedding. The GRU provides state and history, and the goal embedding tells the adapter which outcome to pursue. Omit v2's first actor activation because it is a deterministic projection of the GRU output. Keep the 17 baseline logits as an explicit input so the adapter can condition its correction on the teacher's action preferences.

Concatenate the three inputs, apply LayerNorm, then use a 256-unit ReLU layer and a linear 17-action output.

```python
features = concatenate(gru_output, baseline_logits, goal_embedding(goal))
hidden = relu(Dense(256)(LayerNorm(features)))
residual = Dense(17)(hidden)
logits = baseline_logits if goal == 0 else baseline_logits + residual
```

Initialize the final layer's weights and biases to zero so every goal starts with the teacher's policy. Neutral goal 0 always bypasses the adapter and supplies the teacher distribution for KL and imitation. The recurrent carry and critic remain goal-independent.

## Collection and feasibility

Use the frozen, unconditioned teacher to generate base episodes with a single rollout per episode (no teacher branching). Select branch points every 15 steps and after detected events. Exclude outcomes just completed at the branch point and reuse the branch state and recurrent carry.

An outcome is initially **feasible** at a branch if either holds:

- **Teacher-demonstrated:** the base episode itself achieves the outcome within the next 20 steps after the branch point. Read these from the already-recorded future events of the same rollout, continuing past intermediate outcomes and stopping at episode termination.
- **Static check:** the v3 state-based requirements pass (target on screen, inventory, station and other outcome-specific requirements).

An outcome is initially **infeasible** if neither holds. Feasibility is an estimate.

At each branch sample one goal uniformly from each available group. Collect **12 independent stochastic conditioned rollouts** per selected goal from the same branch state and recurrent carry. For either initial label, stop each rollout at first target achievement, episode termination, or 20 steps. Intermediate outcomes can be prerequisites and do not end a rollout.

If any rollout achieves an initially infeasible goal, reclassify **all 12 rollouts for that branch and goal** as feasible before computing rewards or sampling minibatches. Include failures in the same group baseline. Only initially infeasible groups with zero successes receive imitation training. The reclassification applies only to this branch.

## Training loss

Freeze the conditioned policy for each collection round and store its sampled-action log probabilities. Update only the goal embedding, adapter LayerNorm, and adapter dense layers. The critic stays frozen and there is no critic-based advantage estimation. Disable dropout during collection and loss computation.

For each sampled action, use the probability ratio

$$r = \exp\big(\log \pi_{\text{current}}(a \mid s, g) - \log \pi_{\text{collection}}(a \mid s, g)\big)$$

The signed PPO term is $-\min\big(r A,\ \mathrm{clip}(r, 0.8, 1.2)\,A\big)$, where $A$ is the branch-centered reward for feasible-goal training and $A = -1$ for flagged actions in the separate immediate-action penalty. Mask steps beyond the trajectory length and compute step means within each trajectory.

- **Feasible goals.** A failure earns $R_i=0$. A success at step $T_i$ earns 1 plus a linear speed bonus, from +0.10 at step 1 to zero at step 20.

  $$R_i = 1 + 0.10\,\frac{20-T_i}{19} \quad \text{on success}$$

  Center the full reward within each feasible branch and goal before minibatch sampling. Use the same advantage for every step of rollout $i$.

  $$M = \frac{1}{12}\sum_{j=1}^{12} R_j,\qquad A_i = R_i - M$$

  Average the per-trajectory PPO losses equally. All failures or identical completion times across 12 successes give zero task gradient. When all succeed at different times, faster successes still receive an advantage. Add the regularizer $\beta\,\mathrm{KL}(\pi_{\text{current}} \,\|\, \pi_{\text{teacher}})$ with $\beta = 0.02$. Monitor mean KL and the fraction of ratios above 1.2.
- **Infeasible goals.** Use the frozen neutral teacher's full action distribution at each visited state as the training target. Minimize KL divergence to the teacher so the goal label preserves teacher behavior on these rollouts.
- **All rollouts.** Apply a separate negative clipped PPO term to sampled actions that immediately reduce health, cause death or game loss, or fail to execute. Use action-specific transition checks for failed execution, including blocked movement that leaves facing unchanged and unmet interaction or crafting requirements. Turning in place, intentional waiting and successful prerequisite actions are valid. Average the penalty over flagged steps, with zero penalty when there are none. Apply it even on successful trajectories and teacher-imitation rollouts.

Compute separate mean losses for feasible trajectories and infeasible imitation trajectories. When both are present, use

$$L = 0.8 L_{\text{feasible}} + 0.2 L_{\text{imitation}} + 0.1 L_{\text{penalty}}.$$

If only one group is present, give it weight 1 and keep the penalty coefficient at 0.1.

## Outcome selection

Log attempts, successes, different-outcome failures, timeouts, retained rollouts, sampled trajectories and steps, and immediate-action penalties by goal and feasibility group. Record initial and final labels and count reclassified groups. Use final labels for the pause rule, counting all 12 attempts in each reclassified group. Use all attempts before filtering as the success-rate denominator and keep validation statistics separate.

Use the rolling success rate over the most recent 100 feasible training attempts per outcome for the v3 pause rule. Require at least 30 attempts per outcome and at least two qualifying outcomes. At each round boundary, compare each qualifying outcome with the median rate across qualifying outcomes, including paused ones. Pause regular feasible collection for outcomes more than 15 percentage points above the median. Every third round, retry paused outcomes at eligible branches and include these attempts in the rolling statistics. Resume regular collection when the gap falls to 5 percentage points or less. Infeasible imitation remains eligible throughout.

## Starting settings

- **Collection** runs for 21 rounds of 20 base episode IDs, up to 300 steps each. Hold out 10% of the 420 IDs by whole episode for validation.
- **No replay across rounds.** Train on the current round's trajectories and discard them after the updates. Keep the outcome statistics across rounds.
- **Optimizer** uses 100 AdamW updates per round with learning rate $3\times10^{-4}$ and weight decay $10^{-4}$. Sample 64 trajectories per update with replacement from the current round, using the loss-group reductions above.
- **Evaluation** compares conditioned and neutral policies every three rounds on 200 matched held-out trials for up to 30 steps. Count the requested outcome if it occurs anywhere within the horizon. Save the checkpoint with the best conditioned success rate. Report this metric separately from v3's first-outcome success rate.

## HPC comparison

Run 141 rounds with seed 0 for the fresh-start comparison. Each run uses 2,820 base episode IDs, with 282 held out. The shared budget targets five hours from the A100 pilot timings. Evaluate at round zero and every three rounds.

Slurm pilot `1993587` and full run `1993589` used the A100 configuration. The full run uses commit `93ede16`. Metrics and checkpoints are in `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v5/runs/1993589`. The log is `/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v5/logs/slurm-1993589.out`.

The pilot was a separate three-round throughput benchmark used to estimate the full-run budget. Its checkpoints and metrics are in [benchmarks/1993587](benchmarks/1993587/); both pilot and full-run logs are in [logs](logs/). The full-run files are in [results/1993589](results/1993589/).

## Results

Slurm job `1993589` completed successfully in 4 h 17 min 20 s. The complete held-out evaluations cover all 141 rounds. The best conditioned score was **57% (114/200)** at round 99, versus **47.5% (95/200)** for the neutral teacher. The final score was **53% (106/200)**. The downloaded metrics and checkpoints match the cluster SHA-256 checksums.

![Matched held-out learning curves](../ppo-rnn-goal-shared/results/learning_curves.png)

![Held-out success by outcome at the best available evaluation](../ppo-rnn-goal-shared/results/outcome_success.png)

![Training loss components averaged per round](../ppo-rnn-goal-shared/results/loss_curves.png)

## Gameplay player

The player loads `results/1993589/best.msgpack`. The final checkpoint is also available at `results/1993589/latest.msgpack`; change the checkpoint path in the player script to use it. From the repository root:

```bash
uv run --project ppo-rnn-goal-v5 --frozen python ppo-rnn-goal-v5/ppo_rnn_goal_v5_player.py
```

Open [the local player](http://127.0.0.1:8770) if the browser stays closed. Choose a goal and press **Step** or **Run freely**.
