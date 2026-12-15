# Goal-conditioned PPO-RNN v7

Train one seed-0 policy for 300 rounds in Craftax Classic. The frozen PPO-RNN 1000M teacher generates the base episodes and provides neutral logits. Two zero-initialized, bias-free 22 → 1024 projections condition its actor on the requested outcome. Goal 0 bypasses conditioning. Only the 45,056 FiLM parameters are trained.

## Collection

Collect 20 teacher episode IDs per round, with 300 base steps and a fixed 10% whole-episode validation split. Branch every 15 steps and after events. Skip terminal states and goals just completed. Eligibility is the union of the radius-7 static checks and goals demonstrated in the next 20 teacher steps, including the terminal transition.

Sample half of the eligible goals at each branch, rounding up. Draw without replacement using weights proportional to `1 / sqrt(1 + prior eligible branches for that goal)`. Update eligibility counts for every candidate, including candidates the sampler skips. Keep the counts across rounds and across checkpoint resumes.

For each selected goal, preserve the branch state, observation, and incoming GRU carry. Sample independent student action and environment RNG streams. Each trial ends at target success, termination, or 20 steps. Stop the group at three successes or 20 attempts. Keep every attempted rollout for training. The adapter remains fixed during collection.

## Objective

A success on step T earns `1 + 0.10 * (20 - T) / 19`. Failures earn zero. Center rewards over the trials actually attempted for each branch and goal. Apply each trial's advantage to all of its active steps. Shuffle complete branch-goal groups with at least one success into PPO minibatches of up to 64 trajectories, using each once. Independently shuffle all trajectories into regularizer minibatches and use each once. Pair minibatches for optimizer updates. Use fresh AdamW at 0.0003 with weight decay 0.0001, PPO clipping at 0.2, and neutral teacher KL weighted at 0.02.

The action penalty has weight 0.10 and uses all active minibatch steps as its denominator. It flags entering lava and deterministic execution errors in movement, crafting, or placement. Incidental damage, sleep, turns, and inconclusive interactions such as a failed sapling draw are excluded. There is no imitation objective.

## Evaluation and outputs

Use the original 200-trial validation set at round 0 and every three rounds for best-checkpoint selection. Also evaluate the final checkpoint on a fixed panel of fresh teacher episodes, reporting equal-weight non-placement success by goal. Compare requested, neutral, and permuted goals on matched trials, and report fallback behavior for initially infeasible requests.

Log eligibility, selected branch-goal groups, student attempts, successes, success rate, optimizer exposure, and action flags by goal. Track completion steps and how often groups reach three successes or the attempt cap. Log loss components, advantage statistics, fixed-batch PPO loss before and after each round, and periodic gradient diagnostics. Save evaluation records, best and latest checkpoints, and resumable state.

See [run instructions](README.md) for environment setup and output paths.

Rounds 142–300 use new teacher episode IDs while retaining the original validation split. Save numbered resumable checkpoints every 20 rounds and at the final round.
