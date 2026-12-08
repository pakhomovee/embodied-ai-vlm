# Turn credit experiment and action trace — 2026-12-08

**Later deployment update:** [SERVER_RUN.md](SERVER_RUN.md) records successful replacement-server tests, GPU smoke and the first full-size block update. The SSH failures below refer to the earlier attempt.

See [the team handoff guide](HANDOFF_START_HERE.md) for complete startup commands and option scopes.

This is an opt-in turn-level REINFORCE experiment, not a claim of improved game success or a new PPO implementation. The existing episode-GRPO mode remains the default.

## Changes

1. Read the deployed-run metrics and inspected the production rollout, loss, token boundaries and queue code. The latest observed baseline was update 20: 766 s training, 2555 s between updates, 1.547 mean achievements. These are training samples, not held-out evaluation.
2. Added `craftax_rl/credit.py`: discounted reward-to-go, same-seed leave-one-out baseline at each turn, and strict sampled-token/turn mapping. A terminated peer has zero future return. The baseline excludes the current episode; no self-dependent standard-deviation normalization is used. Default gamma is 1, preserving undiscounted return.
3. Connected per-turn advantages to the actual chunked loss, including token slices. The turn objective sums sampled-token log probabilities and averages over eligible trajectories, including zero-gradient groups. Forced/injected tokens remain masked. Episode mode retains its existing normalization.
4. Turn mode rejects stale and mixed-weight-version records. A run's `objective.json` prevents silently changing credit assignment or gamma on resume. New turn runs must start in a fresh directory with no existing checkpoint.
5. Added an optional cutoff after identical consecutive invalid replies. It runs after complete turns, preserving record alignment, and never triggers on valid repeated actions. It changes the episode termination rule and is disabled by default. It does **not** stop repetition inside one thinking generation or fix malformed replies by itself.
6. Added invalid-action and invalid-loop metrics, plus tests of reward arithmetic, terminated peers, equal-total-return trajectories, token boundaries, valid-action guard behavior and the production loss's CPU gradients across chunks/slices.
7. Attempted isolated server staging in `/data/craftax-rl-review-20261208`. The SSH connection reset during archive transfer, and two reconnection attempts timed out. Staging and server tests therefore did not complete. No baseline checkpoint or live service was replaced.
8. Implemented a separate short-block A2C/GAE option in parallel, described in `BLOCK_RL.md`. Games pause after a fixed number of turns, the critic bootstraps unfinished games, actor and critic update, then those same games continue. Added collector control-flow and numerical GAE tests.

## Algorithm and remaining limits

For trajectory i at turn t: `G[i,t] = sum_k gamma**k * reward[i,t+k]`; subtract the mean `G[j,t]` of all other trajectories j in the same seed group. Multiply by `gamma**t` for the discounted start-state objective. Turn reward includes the existing recorded budget penalty.

The leave-one-out construction follows the [RLOO baseline principle](https://huggingface.co/docs/trl/v0.26.2/en/rloo_trainer), extended here to environment-turn reward-to-go. This is not a learned value function. The existing Score Centering correction and truncated recurrent backpropagation remain; this is not a proof of exact full-history gradients.

Updates still wait for complete episodes. Per-turn credit changes what is learned, not the collection barrier. Strict version checks can discard asynchronous work; a synchronous collection/update schedule is the next throughput improvement to benchmark. No speedup or reduction in repetitive thinking is established by unit tests.

## Verification commands

Local:

```sh
python3 -m unittest discover -s tests -v
python3 -m compileall -q craftax_rl
git diff --check
```

Server, isolated staging directory (CPU only):

```sh
cd /data/craftax-rl-review-20261208
/data/envs/rl/bin/python -m unittest discover -s tests -v
```

The first system-Python run passed its pure-Python tests and skipped PyTorch checks. Installed torch 2.15.0, numpy 2.4.6 and pillow 13.0.0 into `/tmp/craftax-rl-verify`, separate from project environments. PyTorch checks then passed: production actor loss gradients across chunks/slices, turn-group selection and stale-version rejection, production image-critic gradients, and the production block trainer's update/publication barrier with mocked external dependencies. Server verification could not run because SSH disconnected.

Final integrated command:

```sh
/tmp/craftax-rl-verify/bin/python -m unittest discover -s tests -v
```

Final result: **25 tests passed, zero skips** (1.304 s). Python compilation and `git diff --check` also passed.

No model weights were trained on GPU or deployed by this change. The new block option's first mocked update occurs with zero completed episodes; this validates control flow, not game performance.

## Running the experiment

Use a fresh run and an engine loaded with the same initial model as the trainer. Do not attach a fresh trainer to the baseline's fine-tuned engine. Start the trainer first so it writes `objective.json`, then start the rollout worker. Once GPUs/ports are allocated, add these flags to the respective commands:

```text
trainer: --run turn-001 --credit turn --gamma 1 --max-staleness 0 --save-every 1
rollout: --run turn-001 --invalid-loop-limit 8
```

For a clean credit-assignment ablation, leave `--invalid-loop-limit` at 0 in both runs. Compare frozen checkpoints on identical held-out seeds, with equal episode limits and decoding settings. Record achievement/success rates, invalid-action fraction, repeat-loop frequency, wall time per update and total GPU time. The cutoff-enabled run is a separate ablation; its shorter episodes can make raw return/length comparisons misleading.
