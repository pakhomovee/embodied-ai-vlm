# Validation of the PPO baseline implementation

Validated locally on an Apple M1 MacBook Pro, 16 GB RAM, Python 3.11.9, CPU JAX
0.10.2/jaxlib 0.10.2, Craftax 1.7.0, Flax 0.12.8, Optax 0.2.9, NumPy 2.4.6.
`pip check` reported no broken requirements. No Colab GPU run has been executed
in this session; the notebook's GPU smoke is required before long training.

## Checks completed

- 11 tests passed with `PPO_INTEGRATION=1`: per-task native reward targets,
  first-achievement-only rewards, terminal GAE boundaries, split separation,
  configuration validation, suite dispatch/resume, separate evaluation
  denominators, a real Craftax PPO update, and exact next-update equality after
  restoring the full runner.
- The standalone trainer saved an initial snapshot, latest and best snapshots,
  config/provenance, metrics, and development outcomes. CLI resume advanced from
  update 2 to update 3 with the cumulative step budget.
- A separately launched evaluator loaded the best checkpoint and evaluated all
  20 ordinary development maps. The replay command wrote a GIF and action JSON.
- One epoch of stone-pickaxe BC initialization read only ordinary training maps,
  followed by a shaped-reward PPO update and development evaluation. This was an
  integration smoke using a two-action cap, not a performance experiment.
- The four training shard SHA-256 hashes and the development shard hash matched
  the repository manifests: 7,603 training transitions (2,321 wooden-pickaxe,
  5,282 stone-pickaxe) in 400 episodes; 719 dev transitions in 60 episodes. The
  development data include diagnostic supplied-wood pairs, whereas online PPO
  evaluation uses only ordinary resets.
- All Python modules and notebook code cells parsed; `git diff --check` passed.

## CPU feasibility sample, not a winning policy

A fresh plain PPO run used 4 environments, 64-step rollouts, minibatches of 128,
three optimization epochs, and the normal 32-action wooden-pickaxe task. Three
updates produced 768 transitions. Update times were 17.37, 17.47, and 5.11 seconds;
the first updates include compilation. The last update reached approximately
50 transitions/second. Other validation processes ran during this sample, so
this is only a rough feasibility observation, not a controlled benchmark.
At that rate, two million transitions would take about 11 hours for one task,
before evaluation and other overhead. The four-task suite defaults to two
million transitions **per task**. Colab is the practical long-run target.

This short CPU run earned **0/20 native wooden-pickaxe development successes**.
No final maps were evaluated, and no winning checkpoint or GPU speedup is
claimed. The full Colab training and held-out final evaluation remain to be run.
Raw local validation outputs are in the ignored `runs/` directory. Do not use
its tiny smoke checkpoints as trained baselines.
