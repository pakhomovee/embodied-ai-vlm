# Validation of the Craftax thinking reward

DeepSeek supplies a proposed interpretation of Qwen’s words and reviews whether the thought retained it. Craftax supplies the truth of the proposition. The scorer compares the verified predicate to the episode’s observation history before paying a bonus. This validation tests the three decisions separately, then exercises the complete path on saved recordings.

## Controlled extraction with known answers

We paired twelve synthetic thoughts with the first pre-action frame of cap 1024, seed 0. The terrain, faced cell and HUD values were known independently of the extractor. The test specifies the exact set of supported and contradicted propositions for each thought. Extra scored propositions also fail the test. The scope includes all 15 gameplay terrain types, separate ripe and unripe readings, all three faced mobs, six inventory/vital statements, and a negative control containing only guesses and plans. Several statements confidently describe objects absent from the frame, which is essential for testing the penalty.

The first live run omitted all three absent ores and both plant maturity claims. It also marked crafting-table and furnace statements as corrected even though the speaker had retracted neither. The revised prompt makes a textual retraction necessary and explicitly requires transcribing a statement that conflicts with the image. With the revised prompt the twelve probes returned all 25 expected scored propositions (19 map, 6 HUD), with no scored extras. An earlier five-probe fixture includes positive ore sightings and corrections. The examples are deliberately clear; they do not establish precision on long genuine thoughts. [Probe generator](probe_extraction.py) · [Raw outputs](coverage-extractions.json) · [Expected answers](test_live_coverage.py)

## Deterministic verifier and novelty tests

The offline suite checks every gameplay block across all four quadrants and facing directions, both signs of view claims, entity occlusion, and boundary axes. Generated collection, revisit, change, and repeated-error sequences exercise the production scorer. One additional regression covers a plant ripening directly ahead. “I am facing a plant” remains the same fact across that transition, while “I am facing a ripe plant” can become newly true. The verifier now tracks the predicate Qwen actually asserted for this bonus. This correction did not change a published replay row. [Trajectory tests](test_trajectories.py)

## Playback verification

All 648 published scores reproduced exactly from the cached inputs. All 648 score records also matched the data embedded in the main viewer. Chromium exercised every episode and turn control, checking the displayed scores, thought, before-action image source and number of claim entries. The pilot viewer displayed its thinking-reward field on all 41 selections.

For all 17 MP4 editions we decoded the first frame of every turn and compared its visible turn number and score line with a reference rendered from the saved numerical scores. This covered 996 turn appearances across the standard, chaptered thinking, short thinking and pilot schedules. It checks which turn the viewer sees, including the long video's chapter transitions. It does not assert pixel identity of the entire game image or every intermediate video frame.

## Reproduction

Run the offline suite with `python3 -m unittest discover -s thinking-reward -v`. To refresh the twelve live probes, run `python3 thinking-reward/probe_extraction.py "$REPLAY_ROOT" --matrix` with the configured DeepSeek credential. Each probe receives the same pre-action images and uses the same extraction and semantic-review functions as a genuine thought. The tests themselves read the saved responses and require no network.

The [video verification script](verify_videos.py) runs offline with NumPy and imageio-ffmpeg. It derives the sampling times from each edition’s schedule or chapters, then checks the decoded score glyphs and turn label.

## Full comparison on genuine recordings

We ran the revised spatial extractor and blind review on all 648 original Qwen thoughts and observations. Both comparisons use the same recorded states, cached HUD labels, verification code, novelty rules and reward weights. The 14,778-character thought at cap 8192, seed 0, turn 5 repeatedly produced malformed JSON as a single request. Five paragraph-preserving chunks yielded 20 spatial candidates; blind review of the complete original thought accepted 12. Recovery did not substitute a zero or an old label.

| Outcome | Published extraction | Revised spatial extraction |
|---|---:|---:|
| Turns earning a bonus | 90 | 92 |
| Turns incurring a penalty | 117 | 114 |
| Turns with identical net thinking reward | — | 615 / 648 |

The revised pass gained 13 penalty turns and lost 16. Three turns gained a bonus and one lost it. Net reward changed on 33 turns. This is cross-pass agreement, not measured accuracy: the extraction prompt changed and model outputs can vary. The published viewer and videos retain their original labels so either result can be reproduced. [Revised spatial labels](coverage-replay-claims.jsonl) · [Comparison script](compare_extractions.py)

Two genuine disagreements show why the controlled probes alone are insufficient. On cap 1024, seed 3, turn 8, DeepSeek interpreted “the wood count shows 1” as map wood. The verifier now requires explicit wood-block or wood-tile wording before scoring a map-wood claim; the HUD verifier handles inventory readings separately. On cap 1024, seed 1, turn 47, the revised extractor found “now they're facing the tree,” but its blind reviewer rejected it despite Qwen citing it as the reason to use DO. The player faced stone. The published pass caught this error; the revised pass missed it. Simulator truth is deterministic once a proposition is admitted, but the language stages can still miss a genuine error.

Reproduce the comparison offline with `python3 thinking-reward/compare_extractions.py "$REPLAY_ROOT"`. The checked-in revised labels are separate from the published baseline.
