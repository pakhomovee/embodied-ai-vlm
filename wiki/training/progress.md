# Training progress dashboard

The dashboard answers three questions in order. Is the policy succeeding on seeded evaluation? Is the learner making progress? What physical condition fails when the policy misses? Use it for Lift and Stack behavior cloning (BC), including legacy PPO comparisons when available.

## Placement

The report reader, standalone dashboard template and local viewer live in `src/so101/visualization/`, with `scripts/plot_training.py` as the entry point. The viewer reads trainer and evaluator artifacts under `runs/<run>/` and works with Python alone. To view a run on a laptop, copy the JSON and JSONL files or forward the GPU server's loopback port. Use a single HTML snapshot for sharing and the loopback viewer for live refresh as logs arrive. [Server dashboard commands](runbook.md#4-review-the-run)

## Run it

From the repository root, render a snapshot or start the local viewer. Pass as many run directories as needed.

```sh
PYTHONPATH=src python3 scripts/plot_training.py runs/lift-chunk-bc-v1-s42 runs/stack-chunk-bc-v1-s42
PYTHONPATH=src python3 scripts/plot_training.py runs/lift-chunk-bc-v1-s42 runs/stack-chunk-bc-v1-s42 --serve 8765
```

Open `runs/training-progress.html` for the snapshot or the local viewer for five-second refresh. Use `--output` to choose another snapshot path. Sync updated JSON and JSONL files into the directories the viewer reads. Save standalone held-out evaluation in each run as `test.json`. Filter by task and run, then use the checkpoint picker or the validation plot to inspect evaluation seeds. On a focused plot, use the arrow keys to inspect points and Enter to select a validation checkpoint. [Local viewer](http://127.0.0.1:8765) · [Training and evaluation commands](runbook.md#3-train-lift-then-stack)

## Data contract

| Input per run | Use |
|---|---|
| `run.json` | Task, stage, planned epochs or updates, seed, device, and configured scoring parameters. Infer the stage for older runs from the trainer arguments or metric rows. |
| `metrics.jsonl` | BC training and validation masked L1 plus the previous-command copy L1 per epoch. Legacy runs show negative log-likelihood. PPO shaped reward per transition, loss, approximate KL, collection throughput and completed rollout outcomes per update. Sum `transitions` for the samples collected by PPO. |
| `validation-<step>.json` | The headline closed-loop success curve, successes / trials, Wilson 95% intervals, and each seed's outcome. Lift also shows the original 5 cm crossing rate. Use the actual epoch or update in the filename and leave unevaluated steps blank. |
| `development.json` | Standalone report for model decisions. Inspect separately from the dashboard's final test panel. |
| `test.json` | Optional standalone held-out report for the checkpoint comparison and per-seed inspection. Shows the checkpoint filename when available. Group comparisons by task. Check recorded evaluation environment and seed sets before showing a BC-to-PPO difference. |
| `dataset.json` | Counts of training and validation demos by split, skipping rows with zero `used_steps`. |
| `best.json` | BC epoch and metric selected for `best.pt`. For older runs the dashboard reconstructs the selection using full success or pickup by action 300, then lower validation negative log-likelihood. Historical chunk runs used full success, pickup by 300, grasp, contact and lower validation L1 in order. V3 saves [independent task and pickup selections](../evaluation/README.md#bc-study-protocol). With simulator validation disabled, lower validation loss wins. Pickup runs show both rates. |

Always show the validation sample count and expose confidence intervals. Keep BC epochs and PPO updates on their native axes. Use a separate comparison for held-out BC and PPO results. PPO rollout outcomes and shaped reward describe training behavior. The validation and test views use the binary task scorer.

For v3, the acquisition panel shows contact, grasp and pickup by 225 and 300. Inspect clipping, jitter, stalls and command versus measured opening together. Phase errors use the first limited prediction on unaugmented validation probes, with separate arm and gripper plots. The ACT panel shows posterior KL and latent variance during training. Compare `development.json`, `development-pickup.json` and `confirmation.json` separately from final tests. Use `scripts/compare_bc.py` for paired differences and repeat statistics.

## Dashboard layout

1. Select the task and run. Show the latest and best seeded validation results and the run's progress against its configured budget.
2. Lead with the validation success curve and its uncertainty band. Use a second dashed trace for Lift's height crossing to reveal the gap between reaching 5 cm and holding for three seconds.
3. Give each training stage its own diagnostics. For BC, plot train and validation losses with the copy baseline for chunk BC. For PPO, plot shaped reward, combined loss, approximate KL with its configured target, collection speed, and completed rollout outcomes.
4. Inspect a validation checkpoint or the final test by seed. Show pass, timeout and fall counts with an exact-values table. For Lift, show the longest continuous hold and which conditions interrupted holds. For Stack, show final center offset and final stable dwell. Use the configured hold, offset and dwell thresholds as references. Describe endpoint measurements as endpoint measurements.
5. Show final test scores with trial counts and intervals. Show the PPO minus BC difference in percentage points when both reports use verified matching evaluation settings and seed sets. Leave missing metrics blank. Surface malformed artifacts with their names and skip any unfinished trailing JSONL row while a run is writing.

Validation reports from older runs can use the environment stored in `run.json`. Treat an older final test with no evaluation environment in the report as unverified, since evaluation can override the task settings. A smoke run or live snapshot may have training rows before a validation report is available.

## Acceptance checks

- Load existing recorder outputs for both tasks without a simulator. Confirm that a real 0% result displays as zero and absent validation displays as waiting.
- Switch between BC and PPO runs and inspect a report by seed. Verify Lift duration, Stack millimeters and Wilson bounds against the input reports.
- Refresh a live view after a JSONL append and keep the selected run and report. Check the standalone snapshot offline and test the layout on narrow screens.
