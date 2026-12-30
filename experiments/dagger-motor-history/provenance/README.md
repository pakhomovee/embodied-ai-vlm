# Reconstructing the training run

Use the [recipe](../README.md) to start a new run. The historical files below explain how the recorded results were produced. The [specification](../spec.md) describes the policy, optimizer, randomization and evaluation.

## Which code produced which data?

| Period | Code used for the recorded run | Packaging for new runs |
|---|---|---|
| Initialization, rounds 1–9 | [Parent manifest](parent.json) and the early source snapshots | [Patches and digests](../variants) for round 1, round 2, round 3 and rounds 4–9 |
| Round 10 collection | [Selection manifest](selection.json) with both command step limits removed | [Selection patch](../variants/selection.patch) for collection only |
| Round 10 expert replay, training, rounds 11–59 and canonical evaluations | [Corrected branch manifest](canonical.json) with the original expert restored | [Packaged trainer](../trainer) and [pinned evaluation simulator](https://github.com/pakhomovee/embodied-ai-vlm/commit/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4) |

The SHA-256 values in these three manifests describe the original recorded files. Machine-local path prefixes in the manifests are replaced with environment variable names. Each patch is relative to the packaged trainer. The corresponding JSON gives the recorded source identifier and expected hashes of changed files after applying the patch. The [launcher](../run.py) checks them before using each copy.

## What changed for publication?

The policy, expert, simulator source, learner, sample selection, optimizer, domain checks, evaluation protocol and configuration files retain their recorded contents. The repository already contains the identical shared assets and guidance files. The packaged trainer reaches them through relative symlinks. The historical [upstream simulator list](../trainer/upstream-simulator.sha256) describes the base source before local training changes. Use the [canonical manifest](canonical.json) to check the actual training code.

The [original file copies](../archive/canonical) preserve the launch scripts and versions of files that changed for packaging. For any path in the canonical manifest, first look there and then in [trainer](../trainer). The verifier checks 208 of the 210 entries byte for byte. The two exceptions are the storage mount in `env.sh` and the relative mesh paths and whitespace in [physics.urdf](../trainer/mesh/physics.urdf). The archived scripts describe a specific workstation and job. Use `run.py` for execution.

- **Storage and scheduling.** A locked, dedicated storage directory replaces the previous mount and workstation service. The launcher evaluates synchronously, checks the simulator revision and passes the actual round 9 hash into the relabeler. The historical job overlapped some evaluations with collection. Current outputs stay under the chosen storage directory.
- **Round 10.** The recorded collection needed 603 episodes to select 12,000 decisions. New collections may require different numbers of top-ups. The relabeler requires at least the 600 base episodes, unique seeds, matching source hashes and exactly 4,000 windows per task. The [original verification](../trainer/tests/verify_relabel.py) is specific to the recorded shortlist and archived audit. The [teacher checks](../trainer/scripts/domains.py) run on newly collected labels.
- **Evaluation.** The wrapper reads its task, stride and target settings from [the bundled configuration](../trainer/eval/config.json). It loads one trained actor. The prior ensemble's weight files are unnecessary for this wrapper. The simulator, follower joint frame, grip controller, seeds and limits are fixed by [the protocol](../trainer/scripts/protocol.py).
- **Reported evidence.** The canonical tables use only [verified evaluation summaries](../reports/evaluation) and [training reports](../reports/training). The [coverage files](../reports/coverage) compare the trained and parent actors with the fresh collection from each round. Round 59 coverage was calculated after the stop using its saved traces. Coverage JSON files refer to the included CSV files. The historical job stopped before completing round 60.
- **Exploratory work.** The [online correction experiments](../archive/correction), [audit scripts](../audit), [older reports](../reports/historical) and [design notes](../outputs) document the investigation. They can depend on unpublished historical traces or machine-specific paths. The deployed evaluation interface uses no correction module. The [four-run comparison](../spec.md#future-study-of-motor-history-and-randomization) remains a proposal.

## Verification

From the [experiment directory](../README.md), run the following commands with Git and Python 3.12.

```bash
python verify_release.py --variants
python -m unittest test_recipe
```

The first command checks recorded file hashes, variant construction, round budgets, the expert relabeling evidence, each case result, the spec table and coverage summaries. Add `--checkpoint /path/to/round-0016.pt` to check the downloaded file without deserializing it. The second command tests round routing, restart behavior, conflicting checkpoints and the stop guard with local dummy files.

For publication, the original checkpoint hashes, raw episode traces, gripper commands and reports were checked locally before export. The released CPU tests covered actor 0 initialization, zero-gate parity, simulator prefixes, round 9 handoff and the round 16 wrapper. The round 16 Safetensors export was compared against all 209 model tensors and buffers and against predictions for all three tasks with empty, partial and full command histories. The public record checker can verify the included summaries and files. Repeating trace-level checks needs the original local arrays or new evaluations.
