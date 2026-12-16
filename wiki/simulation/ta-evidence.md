# TA visual labels, wrist fit and contact timing

This audit compares with [ta_contact](ta-contact.md) at commit 70b41d3. The previous simulator settings remain in force. We tested the experimental fit through the video verifier. The task scorers, demonstration commands, inference and hardware runners are unchanged.

See the [Sort placement and contact sensitivity study](ta-placement.md) for the follow-up on Sort 23 and 64.

## Independent labels and limits

[Visual review](../../experiments/records/ta-visual-labels.csv) has one entry for each of the 250 real recordings. We inspected endpoint image sheets, the Stack wrist views, Sort left transfer views and selected surrounding sequences. Labels were assigned from recordings and were kept separate from expected replay outcomes. The reviewer had access to previous replay results. This is a first pass by one reviewer. No official verdicts were available.

| Task | Likely success | Of those, replay passes | Ambiguous | Incomplete | Visible failure |
|---|---:|---:|---:|---:|---:|
| Lift | 49 | 49 | 1 | 0 | 0 |
| Stack | 98 | 85 | 0 | 1 | 1 |
| Sort | 74 | 60 | 25 | 1 | 0 |

- Lift 1 has an oblique grasp. A retained cube in the wrist view does not establish exact height. The other clips show apparent retention at the end.
- Stack 19 ends without a completed attempt. Stack 63 carries green onto red. In 63, comparing the recorded grip to simulated red contact would assign it to the wrong object.
- Sort 29 lasts 23 frames without a completed transfer. In Sort 4, 18, 26, 54 and 82, the final frames include human intervention. We used frames 552, 342, 318, 420 and 252 respectively. A crop or overlap with the outer tape can obscure the footprint, so these uncertain placements remain ambiguous even when the visible center looks correct.
- The one visible failure and both incomplete clips also missed in simulation. The simulator passed 19 of the 26 ambiguous clips. Keep those separate. One clear negative is insufficient for a reliable false-positive rate. Exact contact, slips, release, support, height and qualifying dwell are still unverified where occluded or unmeasured.

## Timing

[Jaw events](../../experiments/records/ta-jaw-events.csv) contains 350 arm records. Use the existing ten-frame minimum and 1.05 percentage-point tolerance about 31% right or 27.8% left. Require evidence of closing from above that band within the previous ten samples. In Sort 21 the old longest interval 116–178 was an opening maneuver. The corrected green interval 219–269 overlaps simulated frames 220–268.

The visible-color check uses sampled 160 × 120 wrist frames. It requires the target channel to exceed 25, the other channels by more than 15, and their maximum by a factor above 1.4. More than 4% of pixels must qualify on at least 80% of sampled interval frames. This corroborates color presence in 343 records. Sort 25, 32 and 39 have weak or clipped green signals. Four records lack a usable plateau. Low visibility can result from shadow or clipping and is not a release label.

The original 5,550 image timestamps stay fixed to allow direct comparisons. For timing, retain raw first and last simulated contact and count every span. Report the longest contiguous hold separately, bridging only isolated one-sample gaps. End-of-recording plateaus are censored. Do not count their ends as releases.

| Cube | Matched starts | Within 3 frames | Evaluable ends | Within 3 frames | Both within 3 |
|---|---:|---:|---:|---:|---:|
| Lift red | 49 | 47 | 0 | — | — |
| Stack red | 98 | 96 | 97 | 87 | 85 |
| Sort red | 98 | 91 | 98 | 94 | 87 |
| Sort green | 93 | 87 | 93 | 88 | 85 |

All 49 detected Lift intervals and Stack 91 continue into the last frame. Earlier results counted those clipped ends. Sort green changed from 83 to 85 of 100 under the revised timing measurement. The simulation trajectory did not change. The three-frame target is 100 ms. The 95% timing goal remains unmet.

## Candidate geometry

Four shared poses were screened on the 80 fit episodes. The full audit used the best reset finger alignment of these candidates. At frame zero, take the strongest falling edge on rows 390, 410, 430 and 450 between columns 25 and 181 of the left wrist. This measures a pad edge, not every finger corner. Background texture confounds some session A results. For moving frames, compare green silhouettes on joint detections. In both tables errors are native pixels.

| Measure | Median before → candidate | P90 before → candidate |
|---|---:|---:|
| Reset finger edge | 11 → 2 | 41 → 51.1 |
| Session A green center | 62.14 → 62.02 | 165.21 → 158.14 |
| Session B green center | 65.61 → 64.58 | 182.61 → 176.54 |
| Pickup | 46.00 → 49.03 | 102.40 → 97.20 |
| Transfer | 88.37 → 84.27 | 166.29 → 161.08 |
| Reserved episodes | 73.52 → 77.22 | 196.49 → 196.03 |

Visibility disagreement stayed at 10.17%. Mean left image error rose from 36.44 to 36.93 at 80 × 60. The candidate fails the 10% median improvement and non-regression criteria. All 250 outcomes and sampled contact tracks remained identical. Next, separate pose error from cube displacement using independently marked tape intersections and both jaw corners on clipped and complete views.

## Timing experiments

We screened eight response models across all 100 Sort recordings. Four used linear blends of the current and previous left request with (stiffness, damping, previous weight) of (3, .46, .25), (3.6, .46, .5), (4.2, .46, 1) and (3.6, .42, .75). Four used the original drive and previous weights .25, .5, .75 and 1 only when opening from below 32%. Commands in the archive were unchanged. All eight lost Sort 28. None improved the reserved split's 18/20 timing matches or 14/20 task passes. We rejected all eight. A next trial should measure time from command to initial motion before fitting a delay, with separate loaded and free-opening validation.

## Reproduction

Run with the real archive installed and a working graphics driver. The first command regenerates wrist evidence from the reviewed object identities. The following commands replay and score the same inputs.

```sh
uv run --locked --extra lerobot-data python -m scripts.ta_wrist_audit
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_contact --output runs/base.csv --contacts runs/base-contacts.csv
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_contact --left-fit --output runs/fit.csv --contacts runs/fit-contacts.csv
```
