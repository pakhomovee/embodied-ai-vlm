# Study results and training progress

The [one-VM launcher](runbook.md) creates `runs/bc-v3/dashboard.html` and **`runs/bc-v3/results.zip`** after development evaluation. Share the ZIP. Unzip it and open `dashboard.html` locally in a modern browser. All chart logic, styles and data are embedded. The snapshot works without a server or Python.

For [D5–D7](runbook.md#stable-placements-and-shared-pickup), open `runs/bc-segments-v1/results.zip`. Training shows the number of clips, removed commands, extra segment starts per epoch and D7 initialization. Extra draws are included in simulated starts. Results compares **Stable ≤10 mm** with task success. The 10 mm metric counts an uninterrupted dwell within that radius. Historical runs required 5 mm for task success. Current runs accept any stable, released stack regardless of offset. Per-episode `relaxed_stack` and aggregate `relaxed_stack_rate` appear in new Stack reports. Older runs have no measurement for these fields.

## Export or refresh

The viewer can rebuild a prior version 2 export directly from a ZIP, an extracted folder, or its `results.json`. It reads only the JSON from an archive and renders with the current viewer. Keep the original ZIP and choose a new output name.

```bash
python3 scripts/plot_training.py ~/Downloads/results_bc_v3.zip \
  --output runs/bc-v3-dashboard/dashboard.html --export runs/bc-v3-dashboard/results_bc_v3_fixed.zip
```

In previews that disable JavaScript, the embedded summary shows both tasks, pickup and completion rates, and training trends. The same summary is used when printing. Open the HTML in a browser to switch views and save individual charts. The Training view separates decoded absolute command L1 from the relative reconstruction loss used by A2.

From the checkout containing the updated launcher, this command rebuilds both files using the currently available results, including the two original baseline folders. It runs no simulation or training.

```bash
bash scripts/run_bc_vm.sh --export-only
```

Keep the same `STUDY`, `BC_BASELINES` and `PYTHON_BIN` overrides if used during training. A partial export is a snapshot of the finished reports and metric rows at that time. A study already running on an earlier Git revision should finish on that revision before updating its checkout. Changing commits invalidates resume fingerprints.

### Other studies and individual runs

The [viewer](../../scripts/plot_training.py) uses the Python standard library. Pass one or more study roots, individual run directories or evaluator JSON files. A study root includes its immediate children. It does not recursively read recording trees. To limit an export to specific experiments, list those folders.

```bash
python3 scripts/plot_training.py runs/bc-v3 --export runs/bc-v3/study-only.zip
python3 scripts/plot_training.py runs/bc-v3/lift-A1-5-s42-base runs/bc-v3/lift-A2-5-s42-base \
  --output runs/lift-comparison.html --export runs/lift-comparison.zip
```

### Live monitoring

On the VM, open a second shell in the project root. For the M0–M2 and R0–R1 study, use the same `STUDY` directory as the trainer. The viewer binds to loopback and checks for new runs and reports every five seconds.

```bash
python3 scripts/plot_training.py "${STUDY:-runs/bc-mixed-v1}" --serve 8765
```

Forward with `ssh -N -L 8765:127.0.0.1:8765 user@gpu-server` from the laptop. Open [the viewer](http://127.0.0.1:8765). **Download ZIP** saves a fresh snapshot through the tunnel. A live response can include newer rows than the last screen refresh.

For the earlier A series, supply `runs/bc-v3` and any baseline run directories instead. Each viewer keeps the page code it loaded at startup. After updating the checkout, restart the viewer to pick up new features.

**If the dashboard is blank or shows `DASHBOARD_PREVIEW`**, an older viewer may still be serving an incompatible page or watching another study. Keep the trainer running at its original Git revision because the launcher checks that revision on resume. Start a fresh viewer on a different port, forward that port and open [the new page](http://127.0.0.1:8766). Check the printed directory against the location of the current run's `metrics.jsonl`.

```bash
python3 scripts/plot_training.py "${STUDY:-runs/bc-mixed-v1}" --serve 8766
```

The **Training** view shows the latest epoch's L1 losses, sample counts and optimizer steps as soon as the trainer logs them. M0 has zero real training starts and still measures real validation L1. Seeded rollout scores update separately at epochs 1, 5, 10, 15 and 20. To save an offline copy during training, run `bash scripts/run_mixed_bc_vm.sh --export-only` with the same `STUDY` setting.

## Read the dashboard

- **Results** compares a single task and evaluation group at a time. Choose the reference run and metric. Run labels, episode counts and Wilson intervals appear on the chart. The tables cover acquisition, completion and command quality. Use the coloured seed grid to see the last recorded stage and select one reset for its timing. Missing measurements appear as dashes. A recorded zero remains zero.
- **Training** retains BC, ACT and DAgger plots. Select a run, inspect the validation history and choose a checkpoint. BC uses epoch numbers and DAgger uses round numbers. The validation plot supports pointer selection and the arrow keys followed by Enter. Training and validation losses, clipping, grip discrepancy, phase errors and latent diagnostics appear when recorded.
- **Checks** covers the one-demo learning check, replay differences, historical disagreements, offline horizon errors and held-out camera or command swaps. Select a diagnostic report to compare train and validation. The offline tables in the ZIP also include per-phase and per-source errors.
- **Save PNG** downloads an individual chart with a title and identifying context. **Summary CSV** and **Episodes CSV** export the selected task and evaluation group. **Save JSON** downloads all data loaded into the dashboard.

The [evaluation protocol](../evaluation/README.md#bc-study-protocol) separates development, checkpoint selection, confirmation and test. Execution sweeps and diagnostic seeds have their own groups. Expert handoffs have separate groups by event. Their prefixes contain expert actions. The paired columns require matching environment hashes, identical unique seed sets, verified demonstration exclusions and complete episode outcomes. A gain is a reset where the candidate succeeded and the reference failed. A loss is the reverse. Changing the reference updates the displayed differences. Wilson intervals apply to individual episode rates. They do not measure variation across training seeds.

## Data contract

The [artifact reader](../../src/so101/visualization/artifacts.py) selects fields for a common data model. The [archive writer](../../src/so101/visualization/export.py) uses that model for the offline viewer, JSON and CSV files. The archive contains tables only when data is available.

| Export | Contents |
|---|---|
| `dashboard.html`, `results.json` | Interactive snapshot and its versioned data, with a UTC generation time and read warnings |
| `runs.csv`, `metrics.csv` | Run identifiers, settings, split counts, checkpoint choices and per-epoch or per-update metrics |
| `summary.csv`, `episodes.csv` | Report-level scores, execution settings and per-seed outcomes, errors, conditional progress and timing |
| `paired.csv` | Saved paired gains, losses and differences from `compare_bc.py`, with the original reference for each comparison |
| `offline.csv`, `swaps.csv` | Per-joint errors at each horizon and intervention L1 by phase |
| `checks.csv`, `replays.csv`, `history.csv` | Preflight losses, first divergent steps, maximum absolute errors and historical disagreement seeds |

Use `run_id` for training joins. Use the task, run name, group, checkpoint, step and execution settings to identify trials. Keep the seed column as text for large reset IDs. Rates are fractions. Grip errors use percentage points, arm errors degrees, distances metres and durations seconds unless labelled in milliseconds. Use `results.json` for the nested representation and exact seed strings.

The ZIP excludes weights, optimizer state, raw observations, videos, source manifests, shell commands and full runtime configurations. It retains experiment names, checkpoint filenames and hashes, revision IDs and seeds. Review experiment names before sharing externally. Keep the original run directories for reproducibility and resume.
