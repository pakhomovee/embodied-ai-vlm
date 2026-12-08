# Rewarding accurate thinking in Craftax

## Decision

**Check every distinct factual claim we can verify in Qwen’s thinking.** Extracting only the “main reason” is too restrictive for this project. A secondary claim such as “there are trees in the top-left” can survive in the 30-round history and guide later decisions. It is also difficult for a judge to establish which sentence actually caused an action. Action relevance is useful as a label and an experimental comparison. It need not gate extraction.

**Reward accurate observations and penalize hallucinated ones.** DeepSeek identifies what Qwen presents as fact. Craftax checks those claims against the evidence Qwen could see at that turn. A confident tone earns nothing by itself. “Sure” means that Qwen adopts the proposition as true in its final reasoning; words such as “certain” or “definitely” are unnecessary. Hypotheses, unresolved alternatives and unsupported interpretations receive zero. A secondary observation is as eligible as the main premise.

The purpose of positive credit is to keep careful observation worthwhile even when the game awards zero for the action. Whether it prevents Qwen from suppressing its reasoning is an experimental question. The proposed trainer gives the turn’s advantage to all its sampled tokens, so the first experiment caps the contribution from each sign.

## Which claims are eligible

| What Qwen writes | Evidence and treatment |
|---|---|
| “The stone is in the top-left.” | A current visual assertion. If the visible grid contains no stone, flag it even if the eventual move is legal or useful. |
| “I’m facing a tree.” | Check the pre-action direction and adjacent tile. A tree elsewhere on the screen cannot satisfy the claim. Account for a mob occupying the target when interpreting a claim about what DO will hit. |
| “I need wood. Maybe there is a tree beyond the water.” | A goal and a hypothesis about unseen terrain. Neither incurs a penalty. |
| “That looks like stone. Wait, it’s the crafting table.” | Log the initial error and the correction. Score the retained identification when a detector can verify it. The discarded hypothesis contributes zero. Do not mark an error corrected solely because Qwen chose a different action. |
| “There was a tree here earlier.” | A memory claim. It needs an identifiable earlier observation and a consistent location across camera movement. Missing evidence yields an abstention. |
| “Placing the bench here is a good idea.” | A strategic judgment. Its quality depends on resources, danger, and future use. Score it under gameplay or planning evaluation. Any factual premise, such as “I still have a spare wood,” can be checked separately. |

Use the information available **before** the action. A failed action does not prove its reasoning was wrong, and a successful action does not validate its premises. An uncertain phrase is also not a universal exemption: if Qwen later adopts the same hypothesis as an observation, evaluate that later assertion.

## Scoring pipeline

1. **Capture the turn.** Join episode ID and turn number to the exact pre-action frame, visible grid, facing direction, visible entities, inventory, vitals, full thought, and sampled action. Keep the outcome, native reward, and later frames out of the claim judgment. Preserve them for evaluation.
2. **Extract propositions with DeepSeek.** Supply the complete thought and up to ten chronological frames ending with the current pre-action frame. Ask for each distinct checkable assertion, its verbatim evidence span, object, spatial relation or quantity, reference time, and whether it was retained, corrected, or explicitly hypothetical. Separately tag whether Qwen explicitly cites it to justify the chosen action. Omit the previous audit’s three-claim limit. Split long traces if needed, then reconcile candidates against the full thought so late corrections are respected. Record truncation or extraction failure as missing coverage.
3. **Verify in Craftax.** Start with two predicate families: the identity of the immediately faced tile, and whether a named gameplay resource is visible anywhere in the current view. Both support positive and negative assertions. Record one of three verdicts: supported, contradicted, or unverifiable. Verify the *entire* claim before paying a bonus. If Qwen says “stone in the top-left,” an empty stone map disproves it. Stone somewhere on screen is insufficient to confirm its location. For supported quadrant wording, check both coordinate signs on the same visible tile. An empty target quadrant disproves the claim. See the [implemented claim protocol](thinking-reward/claim-protocol.md) for positive-credit and abstention rules. Define visibility and occlusion explicitly; an object hidden behind a sprite can make an absence claim unverifiable.
4. **Check the interpretation for both signs.** Require the verbatim quote and its full context to support the object, relation, polarity, time, and commitment. Review disputed readings without showing the reviewer the simulator verdict. “Left of the table” and “left of the player” are different predicates. A missing frame, an ambiguous reference, or a failed extraction gives neither a bonus nor a penalty. Track these cases separately from turns with no factual assertion.
5. **Aggregate and log.** Deduplicate equivalent propositions, including paraphrases, within the turn. Store the quote, verdict, simulator evidence, contribution, and any reason for withholding credit. Log gameplay reward, thinking bonus, and thinking penalty separately, even when both signs occur together.

## Proposed scoring rule

Use the following starting values for offline calibration against Craftax’s +1 first achievement. They are experimental parameters.

| On this turn | Thinking reward |
|---|---:|
| At least one eligible verified fact, no verified errors | +0.05 |
| At least one verified error, no eligible verified facts | −0.10 |
| Both an eligible verified fact and a verified error | −0.05 |
| Only guesses, abstentions, repeated facts already credited, or no claims | 0 |

All covered, retained facts get a verdict. Pay at most one bonus and one penalty per turn. The smaller bonus keeps one easy truth from canceling a consequential falsehood. The proposed total is gameplay reward plus the thinking component. A short correct observation can earn the entire turn bonus; extra sentences and tokens earn nothing further.

**Prevent farming across turns.** Every pre-action snapshot updates episode history, including turns where Qwen says nothing. A view assertion can earn credit on first visibility of that terrain type. Facing a type for the first time is a separate observation. A quadrant assertion needs both a newly observed world tile of that type and a first occurrence of that type in that quadrant. Verified negative spatial claims earn zero bonus. The initial HUD is a baseline. An exact HUD reading or change can earn credit only on a transition to a value never previously observed for that field. Simple possession can earn credit only on first acquisition. These deliberately coarse rules can withhold credit for a useful revisit. Repeating a confident, contradicted claim on another turn can cost −0.10 again. As a starting safeguard, cap the episode’s total positive thinking credit at +0.50. Log how often that cap binds. Reasserting a contradicted claim as fact on a later decision remains eligible for the small penalty. Review cumulative penalties in long loops before enabling the signal in training.

## Evaluation on the existing recordings

The earlier audit flagged spatial contradictions on 205 of 648 turns across 11 games. It used bounded extraction and conservative filters. **205 is neither a complete error count nor the number of penalties this design would issue.** [Audit and evidence](grounding-audit/README.md)

- Score all recorded turns under three conditions: gameplay alone, gameplay plus the error penalty alone, and gameplay plus both signs. Keep detector scope, penalties and non-thinking rewards fixed. Re-extract retained claims and verify both signs. The earlier audit’s “consistent” rows alone are insufficient evidence for a payout.
- Use seed 2 turn 20 as a test. “The stone is in the top-left” earns −0.10 because the whole visible grid contains no stone. On the same frame and with the same LEFT action, the counterfactual “I see no stone, so I’ll explore left” earns zero for a verified negative spatial claim. “Maybe there’s stone beyond the water” earns zero. Also test a mixed turn, a self-correction, an occluded target, and a return to a previously credited view. [Original frame](grounding-audit/seed2-turn20.png)
- Blind-review a sample from bonus, penalty, mixed, and zero-reward turns against the frames and complete thoughts. Report precision for each sign, missed claims, abstention rate, and the most frequent rewarded predicates. Inspect whether a policy could earn substantial credit by listing absent resources or changing viewpoints without achieving anything. Lower the cap or narrow eligibility if that behavior pays.
- Use a separate comparison for factual corrections in the next observation. If enabled, keep them identical in the penalty-only and two-sided runs so their effect is distinguishable from the bonus.
- Evaluate frozen checkpoints on matched held-out seeds. Measure resource localization accuracy, failed DO attempts, time to wood and stone, milestone success, and native return. Track the fraction of turns with a checkable claim, accuracy among those claims, unsupported assertions, repeated boilerplate, hedging, and completion length. A drop in errors caused by silence, or a rise in correct claims caused by narrating the HUD, would miss the objective.

The immediate deliverable is an offline comparison of the three conditions. Replay can establish whether the scorer rewards accurate observations and catches real errors. Testing whether the positive term preserves useful thinking or improves play requires a trained policy and fresh games.

## Replay implementation and results

The [replay score report](thinking-reward/README.md) documents the implemented detectors, credit rules, three return comparisons and recommended hand checks. The [viewer](replays-8b/cap1024-seed1-viewer.html) exposes the full thought, original pre-action image and evidence for each scored assertion.

Inventory and vital grounding uses the [HUD claim specification](thinking-reward/hud-prompt.md) and the [claim protocol](thinking-reward/claim-protocol.md). The per-turn reward and episode bonus limits apply jointly to spatial and HUD claims.
