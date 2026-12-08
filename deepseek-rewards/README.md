# Craftax DeepSeek thinking rewards

This directory contains a runnable offline reward pipeline for recorded Qwen3-VL-8B Craftax-Classic episodes. DeepSeek reads the model’s thought and proposes factual claims. A second DeepSeek call reviews the interpretation against the complete thought. Python checks accepted claims against Craftax and decides the reward. A separate, older pilot in `deepseek-pilot/` asks DeepSeek to judge actions directly; its ratings are displayed for comparison. The thinking reward is computed independently of those ratings.

The entry point on the GPU VM is `/data/craftax-rl/deepseek-rewards`. The baseline on the VM contains 11 episodes, nine distinct seeds, 648 turns, links to the original recordings under /data/craftax-rl/runs, label caches, reference scores, test fixtures and viewer/rendering source. The generated viewer and MP4s are optional local outputs. Replaying, scoring and viewing those episodes requires no model download, API credential, GPU allocation or network connection.

The GitHub checkout includes source and regression fixtures. The following baseline replay commands use recordings and label caches from the VM.

## Reproduce the baseline

Run these commands on the GPU VM. The installed harness includes Python, Craftax, JAX, NumPy and Pillow. The bundle contains the simulator wrapper. The scoring pipeline and HTML viewer use no FFmpeg. Optional MP4 rendering needs a separate media environment with Pillow, NumPy and imageio-ffmpeg providing libass-enabled FFmpeg. The harness package versions are in `simulator/installed-packages.txt`.

```bash
cd /data/craftax-rl/deepseek-rewards
PY=/data/envs/harness/bin/python
export PYTHONPATH="$PWD/simulator${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
mkdir -p work/baseline

"$PY" -m unittest discover -s thinking-reward -v
"$PY" thinking-reward/score.py recordings --output work/baseline/scores.jsonl
cmp thinking-reward/scores.jsonl work/baseline/scores.jsonl
"$PY" thinking-reward/compare_extractions.py recordings
```

A successful `cmp` prints nothing. The reference distribution is 75 turns at +0.05, 102 at −0.10, 15 at −0.05 and 456 at zero. Across the 11 games, native return sums to 35.00, bonuses to +4.50 and penalties to −11.70. Native plus thinking sums to 27.80. These are retrospective scores on an untuned model. The pipeline does not start a PPO/GRPO trainer or modify checkpoints.

To verify the input state independently, replay the actions from seed. The exporter checks the recorded HUD, every pre-action PNG and each final PNG before publishing the new JSONL. It runs the simulator on CPU on this VM.

```bash
"$PY" export_states.py recordings work/baseline/visible-states.jsonl
"$PY" thinking-reward/score.py recordings \
  --states work/baseline/visible-states.jsonl --output work/baseline/replayed-scores.jsonl
cmp thinking-reward/scores.jsonl work/baseline/replayed-scores.jsonl
```

## From thought to reward

1. **Record and align.** Each `recordings/qwen*/s*-r*/` directory holds `meta.json`, `steps.jsonl` and `frames/`. Row zero is turn one. The thought, frame, stats and inventory describe the instant before the selected action. Native reward and result describe the transition after it. The exporter reconstructs a 7-row × 9-column visible grid, facing direction and relative mob coordinates. A HUD change compares two consecutive pre-action snapshots, so it belongs to the preceding action.
2. **Extract propositions.** The spatial and HUD passes run separately. Each gets the full thought and up to ten chronological original observations ending on the target turn. DeepSeek identifies the quoted assertion, target, scope and polarity or numeric operation. The review call gets the complete thought and proposed claims, without simulator truth. Cached outputs store the candidates and the zero-based indices admitted by the reviewer. The spatial instructions are in `thinking-reward/extract.py`; HUD instructions are in `thinking-reward/hud-prompt.md`. Both use the DeepSeek HTTP client in `grounding-audit/audit.py`.
3. **Verify.** `score.py` checks supported spatial language against the visible state. It handles terrain visibility, explicitly faced objects and a conservative grammar for diagonal regions. `terrain.py` shares the vocabulary with the extractor. The direct-facing detector also supports cows, zombies and skeletons. `hud.py` checks four vitals and twelve inventory counters, including exact counts, possession and explicit changes. A quote, semantic review, wording check or visibility limitation can produce an abstention. For example, “next to the tree” cannot establish that the immediately faced tile is a tree. There is currently no dedicated adjacency reward.
4. **Pay for new information.** All pre-action snapshots update episode history, including turns when Qwen says nothing. A supported observation must also be newly eligible to earn +0.05. Initial HUD values establish a baseline. A changed HUD field must reach an unseen value; possession can earn credit on first acquisition. Simple visibility and facing each use first observation of the relevant type. Quadrants require a newly observed tile and a new type/quadrant combination. Negative spatial claims can be checked but earn no positive bonus. Each turn can receive one bonus and one −0.10 penalty; a mixed turn nets −0.05. The positive episode cap is +0.50. Repeating a confident falsehood on later decisions can incur the penalty again.
5. **Inspect the evidence.** Each score row is keyed by `(ep, turn)` and includes the action, claim quotes, verdicts, evidence, novelty flags, `bonus`, `penalty`, `thinking`, `native`, `penalty_only` and `combined`. To integrate with a training rollout, attach the thinking term exactly once to the decision that generated the thought. `combined` already contains native reward. It must not be added on top of native a second time. This bundle provides the replay scorer; online trainer integration and policy evaluation remain separate work.

## Score a new cohort

Use a fresh output directory for each dataset and prompt revision. The extractor resumes by episode and turn; reusing a cache after changing a thought or prompt would reuse its earlier labels. The recording root must contain only the intended `qwen*/s*/steps.jsonl` episodes. For example, `recordings/` in this bundle contains links to the four cap-profile directories from the larger training project's `runs/`. For a new cohort, collect or link the desired run directories under their original names into a separate recording root. Preserve the seed, tile-pixel profile, actions, full thinking, HUD snapshots and frames in the same schema.

With the environment variables from the quick start, run:

```bash
REPLAY_ROOT=/path/to/selected-recordings
OUT="$PWD/work/experiment-01"
mkdir -p "$OUT"
"$PY" export_states.py "$REPLAY_ROOT" "$OUT/states.jsonl"
"$PY" thinking-reward/extract.py "$REPLAY_ROOT" --output "$OUT/spatial.jsonl"
"$PY" thinking-reward/extract.py "$REPLAY_ROOT" --hud --output "$OUT/hud.jsonl"
"$PY" thinking-reward/score.py "$REPLAY_ROOT" \
  --states "$OUT/states.jsonl" --spatial-labels "$OUT/spatial.jsonl" \
  --hud-labels "$OUT/hud.jsonl" --output "$OUT/scores.jsonl"
```

Only the two extraction commands need DeepSeek access. They send thoughts, actions and images to the configured DeepSeek endpoint. The current client reads a key from `~/.credentials/deepseek.key` on the machine that runs extraction. No credentials are included. To keep the existing key on the local VM, run those two commands there against the same recordings and transfer the two resulting JSONL files to `$OUT` on the GPU VM. Offline tests, the simulator and the scorer stay on the GPU VM. This workflow does not use a ChatGPT or OpenAI API.

On a partial extraction, rerun the same command with the same output path to fill missing turns. For a repeatedly malformed long thought, add `--chunk-size 3200` on retry. Candidate extraction then uses paragraph-sized groups and semantic review still receives the complete thought. A coverage mismatch during scoring means the state file, labels and replay cohort do not contain the same episode/turn keys. Resolve the mismatch before interpreting the output.

## Inspect the viewer and videos

First run `"$PY" thinking-reward/viewer.py recordings` in the package root to generate the HTML on the VM. Open `replays-8b/cap1024-seed1-viewer.html` to select any of the 11 episodes, step through the before/after images, read the scrollable thought, and expand **Claim evidence**. For proxy or SSH port forwarding, run this from the package root on the GPU VM and forward remote port 8772 through your VM connection. Use the same port for the local endpoint or use the local port assigned by your client.

```bash
"$PY" -m http.server 8772 --bind 127.0.0.1 --directory replays-8b
```

Open `http://127.0.0.1:8772/cap1024-seed1-viewer.html` through that forward. This is a separate endpoint from the workspace VM's existing viewer. The GPU VM server only runs while the command is active.

The following commands target the bundled historical cohort and its cap/seed naming. Run from the package root. The viewer command generates the standalone HTML from the **published** score cache. Verification reads the videos. Media generation rewrites those outputs in place; to rerender from the raw PNGs, first run the four base renderers, then add the reward strip once. DejaVu Sans fonts are installed on this VM.

```bash
"$PY" thinking-reward/viewer.py recordings
# Optional only: select a Python with the media dependencies before these commands
"$PY" recordings/render.py
"$PY" recordings/render_short.py
"$PY" recordings/render_thought.py
"$PY" recordings/reward_video.py
"$PY" thinking-reward/videos.py
"$PY" thinking-reward/verify_videos.py
```

## Files and validation

| Path | Contents |
|---|---|
| `thinking-reward/claims.jsonl`, `hud-claims.jsonl`, `scores.jsonl` | Published extraction inputs and per-turn output. |
| `thinking-reward/coverage-replay-claims.jsonl` | Independent revised spatial pass. Use the comparison script to inspect changed turns. |
| `grounding-audit/visible-states.jsonl` | Published simulator truth, one record per pre-action observation. |
| `export_states.py`, `simulator/` | State exporter, recording-compatible Craftax wrapper and harness dependency snapshot. |
| `thinking-reward/test_*.py`, `probe_extraction.py`, JSON fixtures | Offline tests for all 15 gameplay terrain types, HUD fields, generated trajectories, novelty, occlusion, mixed payouts, chunk recovery and saved live extractions. |
| `deepseek-pilot/`, `grounding-audit/` | Earlier action-judge and spatial-audit code, prompts, small label caches and evidence. |
| `recordings/`, `replays-8b/` | Symlinks to input PNGs and traces, media-generation scripts, and output location for user-generated visualizations. |

The revised pass changed the net thinking reward on 33 of 648 turns. On seed 1 turn 47, for example, the revised reviewer rejected “now they're facing the tree” although Qwen used that belief to justify interacting and the environment showed stone. This illustrates the distinction between deterministic fact checking and fallible extraction. For detector boundaries, real examples, per-seed returns, validation methodology and experiment goals, see the [claim protocol](thinking-reward/claim-protocol.md), [score report](thinking-reward/README.md), [validation report](thinking-reward/validation.md), [penalty design](thinking_penalty_design.md) and [project scope](PROJECT_SCOPE_AND_REWARD_DESIGN.md).
