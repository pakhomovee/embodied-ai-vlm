# Thinking reward on the recorded Qwen3-VL-8B games

This thinking reward grounds DeepSeek-identified concepts in the Craftax environment. DeepSeek extracts and reviews Qwen’s committed factual assertions. The environment verifier determines truth; episode observation history determines novelty. Game rewards are recorded separately.

Across 648 turns in 11 untuned games, 90 turns earned a bonus and 117 incurred a penalty. Fifteen earned both. The net thinking reward was +0.05 on 75 turns, −0.10 on 102, −0.05 on 15, and zero on 456. The HUD pass yielded 600 supported candidate records, 30 contradictions on 27 turns, and 186 abstentions. The earlier map-only pass penalized 91 turns; one HUD-error turn also had a map error. These are replay scores. Whether optimizing them improves play or encourages Qwen to keep reasoning requires training and evaluation on held-out seeds.

## What earns credit

1. DeepSeek Flash sees the full recorded thought, the selected action and a window of up to ten consecutive observations ending at the current pre-action frame. It extracts distinct, confidently asserted claims within the detector vocabulary and quotes their wording. It can extract secondary claims. A second DeepSeek pass checks the proposed readings against the thought without simulator answers. The prompts and model-call parameters are in [extract.py](extract.py) and [audit.py](../grounding-audit/audit.py).
2. The verifier uses the visible 7 × 9 map, facing direction and entity positions reconstructed from the recorded seed and actions. All pre-action frames were previously matched pixel for pixel. It checks explicit claims about the faced cell and current resource visibility. A visible-location assertion can be disproved if the resource is absent everywhere. The verifier also checks explicit diagonal locations against the player-centered grid. See the [claim protocol and observed error patterns](claim-protocol.md). Uncertain, corrected, obscured, unsupported or out-of-scope readings earn zero. [Simulator audit](../grounding-audit/README.md)
3. Each turn can earn +0.05 for any fresh supported fact and −0.10 for any contradiction. Each sign applies once even when several statements qualify. Every pre-action snapshot updates episode history, including turns where Qwen says nothing. A view assertion can earn credit on first visibility of that terrain type. Facing a type for the first time is a separate observation. A quadrant assertion needs both a newly observed world tile of that type and a first occurrence of that type in that quadrant. Verified negative spatial claims earn zero bonus. The initial HUD is a baseline. An exact HUD reading or change can earn credit only on a transition to a value never previously observed for that field. Simple possession can earn credit only on first acquisition. These deliberately coarse rules can withhold credit for a useful revisit. Repeating a confident, contradicted claim on another turn can cost −0.10 again. See the [DeepSeek HUD prompt](hud-prompt.md).
4. The three returns below sum the logged native reward, native plus penalties alone, and native plus the two-sided term. The native reward includes the game feedback recorded by the harness. The prior DeepSeek action judge is displayed separately. A zero thinking score can mean no assertion, abstention, previously credited context, or an exhausted bonus budget.

## Episode results

| Token cap | Seed | Turns | Native | Bonus | Penalty | Native + penalties | Native + both |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0 | 60 | 3.00 | 0.35 | -0.50 | 2.50 | 2.85 |
| 1024 | 1 | 60 | -0.30 | 0.40 | -1.50 | -1.80 | -1.40 |
| 1024 | 2 | 60 | 4.00 | 0.40 | -3.30 | 0.70 | 1.10 |
| 1024 | 3 | 60 | 4.00 | 0.45 | -0.50 | 3.50 | 3.95 |
| 1024 | 4 | 48 | 2.10 | 0.50 | -0.20 | 1.90 | 2.40 |
| 1024 | 5 | 60 | 4.30 | 0.50 | -0.30 | 4.00 | 4.50 |
| 1024 | 6 | 60 | 2.00 | 0.35 | -0.70 | 1.30 | 1.65 |
| 1024 | 7 | 60 | 3.70 | 0.35 | -1.20 | 2.50 | 2.85 |
| 1024 | 8 | 60 | 3.30 | 0.40 | -1.40 | 1.90 | 2.30 |
| 8192 | 0 | 60 | 5.00 | 0.35 | -1.60 | 3.40 | 3.75 |
| 8192 | 1 | 60 | 3.90 | 0.45 | -0.50 | 3.40 | 3.85 |
| **All** | | **648** | **35.00** | **4.50** | **-11.70** | **23.30** | **27.80** |

Two of eleven games reached the +0.50 bonus cap (previously ten). The earlier rule paid 109 bonus turns. The current rule pays 90; it lets later discoveries earn credit when earlier repeated observations would have consumed the budget.

## Hand review in priority order

In the [viewer](../replays-8b/cap1024-seed1-viewer.html), select the episode and turn. Read the thought alongside the **before-action** image before expanding **Claim evidence**. For each verdict, check what the sentence actually asserted, whether the frame settles that assertion, and whether paying for it would encourage useful play. The standard MP4s show turn 1 at 00:00.

| Video | Turns and standard MP4 times | What to verify |
|---|---|---|
| [8192 seed 0](../replays-8b/cap8192-seed0.mp4) | 22–44 (00:21–00:43) | On 16 turns Qwen claims to hold one wood while the inventory shows zero. Check how a persistent false reading accumulates penalties. |
| [1024 seed 2](../replays-8b/cap1024-seed2.mp4) | 20 (00:19), 45 (00:44), 57 (00:56) | At 20 there is no visible stone and the agent faces grass. The scorer fines the invented top-left stone. The supported negative facing claim earns no bonus; the turn receives −0.10. At 45 and 57 the absent stone attracts further fines. Judge whether repeated penalties should outweigh much of the game's +4 native return. |
| [1024 seed 1](../replays-8b/cap1024-seed1.mp4) | 1–2 (00:00–01), 16 (00:15), 44 and 47 (00:43 and 00:46) | “Trees around” earns credit on first sight. The next position adds no bonus for restating it. Turn 16 now earns −0.10 because all four visible trees are below the player. Turns 44 and 47 each get −0.10 for claiming to face a tree while facing stone. Much of the stuck loop receives zero. |
| [1024 seed 5](../replays-8b/cap1024-seed5.mp4) | 27 (00:26) | A straightforward positive control. Qwen claims to face the crafting table and the adjacent cell contains it. Compare its +0.05 with the much easier visibility bonuses in seed 1. |
| [1024 seed 0](../replays-8b/cap1024-seed0.mp4) | 16 (00:15) | An inventory claim about having no stone originally attracted a false map penalty during development. The HUD scorer verifies one wood and zero stone and awards zero for this previously available information. At turn 1 Qwen misreads energy as 4 instead of 9 while correctly reading three other vitals (net −0.10). |

The scorer produced 718 supported, 176 contradicted and 4,000 abstained candidate records. Candidates can overlap or repeat within a turn. These counts measure pipeline coverage. They do not estimate accuracy or recall. The earlier spatial audit included directional predicates outside this reward's scope. Hand-labeling a sample of zero-score turns is particularly important for estimating misses. A model might still enumerate newly appearing facts of little strategic value or avoid penalties by hedging. Training effects and the value of the +0.05/−0.10 weights remain open.

## Reproducing and inspecting the results

[Spatial extractions](claims.jsonl) and [HUD extractions](hud-claims.jsonl) store the first-pass quotes and zero-based indices accepted by the blind review. [scores.jsonl](scores.jsonl) contains one row per episode/turn with claim verdicts, evidence, the bonus decision, and all reward components. The all-episode viewer embeds the scores and original observations. All 17 existing MP4 editions carry the same per-turn reward strip, with their original playback schedules.

Set REPLAY_ROOT to the directory containing the original qwen3vl8b-cap*/s*-r0 recording directories. The cached labels suffice for scoring and rendering. The extractor reads the local DeepSeek credential only when invoked. The video renderer uses imageio-ffmpeg with libass.

```sh
python3 -m unittest discover -s thinking-reward
python3 thinking-reward/score.py "$REPLAY_ROOT"
python3 thinking-reward/viewer.py "$REPLAY_ROOT"
python3 thinking-reward/videos.py
```

To fill missing extraction records, run `python3 thinking-reward/extract.py "$REPLAY_ROOT"` and repeat with the additional flag `--hud` before scoring. The video command re-encodes existing replay editions in place. Start from the original encodes when regenerating for best image quality.


## Coverage tests

The extraction prompt and deterministic verifier share a vocabulary covering all 15 gameplay terrain types in the Classic block enumeration. Explicit ripe/unripe claims distinguish maturity. Generic plant covers either state. Three mobs have faced-cell checks. Invalid and out-of-bounds markers carry no terrain reward. The original 648-turn comparison uses the cached historical extractions; it does not estimate recall of the expanded prompt on those recordings. [Craftax-Classic constants](https://github.com/MichaelTMatthews/Craftax/blob/main/craftax/craftax_classic/constants.py) · [Vocabulary](terrain.py)

The offline suite exercises each block across all four quadrants and facing directions, both signs of visibility, occlusion, all inventory/vital fields, mixed payouts, retractions, recurrence, caps and episode resets. Generated coal, iron and diamond collection trajectories run through the production replay scorer with independently specified expected rewards. Synthetic scenes are detector fixtures, not independently played simulator episodes.

Five additional synthetic thoughts were paired with actual recorded frames and passed through both DeepSeek stages. The cached cases cover correctly identified ores, invented lava and a furnace, an uncertain claim, a retraction, and an inventory/planning statement. Tests check the resulting environment verdicts. The cache keeps routine tests offline. To repeat the live probe run `python3 thinking-reward/probe_extraction.py "$REPLAY_ROOT"` with the configured DeepSeek credential. These five probes are functional checks; measuring extraction recall across natural language requires additional labeled examples. [Test cases](test_trajectories.py) · [DeepSeek outputs](synthetic-extractions.json)

The [validation report](validation.md) documents the expanded live coverage matrix, a full replay comparison, and decoded-video and browser checks.
