# Reproducing the Craftax Classic comparison

Run from the repository root. The shared CPU environment is .venv. Raw episodes are individually compressed and uniquely keyed by case, method, adapter and inference key. Repeating a command skips completed files. Each snapshot hash is checked before rollout. To audit an independent rerun, choose a fresh output directory.

```bash
.venv/bin/python -m checkpoint.night.settings
.venv/bin/python -m checkpoint.night.policies
.venv/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split dev --methods B1 B2 B3 B2-count stone-CNN
.venv/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split locked --methods B1 B2 B3 B2-count stone-CNN
.venv/bin/python -m checkpoint.night.stall
```

State regeneration requires the installed Craftax 1.7.0 environment. State records contain the teacher trace for each custom case. Camera visibility, HUD and physics all come from the native simulator. The saved event time is dispatch-to-dispatch, including the intervening simulation step and evaluator work. The first event includes plan startup. Processor, encoding and decode measurements include synchronization at their boundaries.

## T4 worker

```bash
python -m checkpoint.night.submit checkpoint/night/pilot-job.json
python -m checkpoint.night.submit checkpoint/night/dev-job.json
python .runtime/collect-gpu.py
.venv/bin/python -m checkpoint.night.workload
python -m checkpoint.night.shards
```

Submission creates a new executable queue entry. For existing jobs use the collector alone. Job 17 supplies the pilot. Job 18 continues with offset 1 and runs the real-token schedule controls and uncached timing comparison. Workers write a measured device-hour ledger. The cache holds only frozen visual features keyed by exact RGB bytes. Each greedy plan and each requested token is computed by the current adapter. The game advances exactly once per A.

## Public symbolic expert

Use the ReMDM repository at fabc473c51a0c1b2e1e77f821035877c876e5605 with its Craftax_Baselines submodule at 3aa6716aa3dec3f662f70dff36fc487469a86071. On this VM these are in .runtime/night-remdm. The isolated .runtime/night-env adds distrax and wandb to the main JAX/Flax environment. The fetcher verifies git blob or LFS content hashes for every release file.

```bash
.runtime/night-env/bin/python -m checkpoint.night.public --native
.runtime/night-env/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split dev --methods PPO
.runtime/night-env/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split locked --methods PPO
```

The native evaluator uses eight parallel environments, first-life return, 1,024 steps, seed 0 and temperature 1. The external reference used 256 environments. The matched runner directly calls the release recurrent policy on the current local symbolic view of the common restored simulator state, resets memory once per episode and records time to each achievement. It supplies no tool goal. The primary sampling key is 30 for every map. Separate rows for 31 and 32 measure sampling variability on the declared subset.

## Analysis

```bash
python .runtime/collect-gpu.py
.venv/bin/python -m checkpoint.night.analysis
.venv/bin/python -m checkpoint.night.replays
```

The completion table uses the primary inference key. Every episode, including additional sampling keys, remains in episodes.csv. Inspect the source path in that table for exact tokens, planner text, teacher move, dispatched action, current frame hash and timings. Plots and paired intervals regenerate from these rows.

After all frozen and development returns are indexed, run .venv/bin/python -m checkpoint.night.followup to train and confirm the reserved-map revision. Run .venv/bin/python -m checkpoint.night.report after analysis to refresh the report and course checkpoint.

A thought call is a dispatch with a positive number of newly generated tokens. For each such dispatch the evaluator compares the executed native action with the greedy current-frame h0 counterfactual and the privileged teacher action. A correction changes a teacher mismatch into an exact match, and a regression does the reverse. Equivalent alternative paths can be valid, so these are diagnostic counts. The paired episode success comparison is the behavioral end point.

If the queue has drained after repeated T4 allocation failures, resume on a restored service with the following command. It walks the declared shard records, collects existing passes, retries only missing transfers or failed allocations, waits for each return, and stops if provisioning fails again. Completed maps keep their original outcomes. The selected Phase D job can start only after its frozen-coverage check passes.

```bash
.venv/bin/python -m checkpoint.night.resume
```

## Manual GPU handoff

Copy the VM's `/root/workspaces/embodied-ai/.runtime/embodied-ai-manual.bundle` to a machine with an NVIDIA RTX 4090 or T4, CUDA-enabled PyTorch and torchvision, and access to PyPI and Hugging Face. The five successful T4 returns, CPU results, frozen states, adapters and original job configurations travel in the bundle. Use a persistent directory so an interrupted session can resume. Run the following in a terminal, or in a Colab Bash cell with persistent storage as the working directory.

```bash
git clone embodied-ai-manual.bundle craftax-manual
cd craftax-manual
python -m pip install craftax==1.7.0 transformers==4.57.6 flax==0.12.12 accelerate matplotlib
python -m checkpoint.night.manual --plan
python -m checkpoint.night.manual
```

The runner checks frozen input hashes, executes the outstanding 20 locked and 16 development/profile shards, and uses the completed comparison to select the revision. The same command resumes in the same checkout. It skips completed shards and atomic episode files. Each error stops the command. Only run one copy per checkout.

Copy `manual-t4-results.tar.gz` back to the VM. It contains the raw compressed episodes, timing profiles, per-shard ledgers, revision weights and projection, the revision decision, and the corresponding CPU controls. To recover partial progress before a GPU session expires, retain the entire checkout on persistent storage.

On the VM, after uploading the archive to the workspace root, run:

```bash
cd /root/workspaces/embodied-ai
tar -xzf manual-t4-results.tar.gz
.venv/bin/python -m checkpoint.night.analysis
.venv/bin/python -m checkpoint.night.replays
.venv/bin/python -m checkpoint.night.report
```

The independent public PPO comparison also needs two release blobs. On an internet-connected machine in the checkout, run `python -m checkpoint.night.public` after installing the dependencies above. Return the resulting `.runtime/night-public/` directory to the same relative path on the VM. Then run the three public symbolic expert commands above before rebuilding analysis, replays and the report.
