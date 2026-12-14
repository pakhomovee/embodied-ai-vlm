# BeeGFS read errors on 2026-12-14

**Update:** A later retry successfully retrieved both full metrics files and all best and latest checkpoints. Their SHA-256 checksums match the cluster files. This confirms those files were readable on retry; it does not establish the health of the whole filesystem.

Slurm recorded both PPO-RNN training jobs as `COMPLETED` with exit code `0:0`. V4 (1993588) ran for 4 h 05 min 53 s and v5 (1993589) ran for 4 h 17 min 20 s.

The login node could list the outputs under `/work`, a BeeGFS mount. Direct reads and downloads stalled or returned `Communication error on send`. A direct read of the v4 metrics stopped after 512 KiB. The v4 best checkpoint transferred successfully. A connection to the second login node timed out, and a short compute-node retry could not get an allocation. The failing BeeGFS component is unknown. The mount reported 92% usage and 5.3 TB free.

Local gameplay uses the retrieved best checkpoints. The full metrics cover held-out evaluations through round 141. See the [v4 notes](../ppo-rnn-goal-v4/GOAL_CONDITIONING_V4.md) and [v5 notes](GOAL_CONDITIONING_V5.md).

## Running new jobs

Slurm still shows the `all` and `gpu` partitions up. Most nodes in those partitions were drained or draining at the latest check, so a new job may queue. The read errors also mean a new job that relies on `/work` could fail during training or leave outputs that are difficult to retrieve. Writes from compute nodes have not been verified since the errors began.

Before a long run, submit a short job using the intended partition and output directory. Have it write and checksum a representative checkpoint or test file on `/work`, then download the entire file and verify the checksum locally. If that fails, share the affected paths and error with HPC support and wait for storage recovery before relying on `/work` for another long run.
