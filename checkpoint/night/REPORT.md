# Craftax Classic on unused maps

Returned primary and repeated-sampling trajectories: {'dev': 408, 'locked': 980}. Counts below use one sampling key per map. Each denominator is the number of returned eligible starts for that cell.

**Compute status.** The queue drained after 35 T4 allocation failures. The final two requests, jobs 58 and 59, were cancelled before dispatch. The coordinator reported a nonzero exit from Colab session creation. Job 18 separately failed while returning its archive. The unmatched frozen cases, uncached profile and reserved-map revision remain incomplete. [Device ledger](resource-ledger.json) · [Resume commands](RUN.md)

## Ordinary wooden pickaxe

| Policy | Inputs and training | 32 actions | 64 actions | 128 actions | Mean episode s |
|---|---|---|---|---|---|
| B1 | RGB, goal, previous action · 714 updates | 38/50 | 39/50 | 40/50 | 0.20 |
| B2 | same + recurrent memory · 740 cumulative updates | 29/50 | 31/50 | 38/50 | 0.25 |
| B3 | B1 + pixel wood count · 256 head updates | 42/50 | 43/50 | 44/50 | 0.11 |
| B2-count | B2 + count · 256 head updates | 30/50 | 32/50 | 37/50 | 0.25 |
| PPO | local symbolic state, survival reward · 1B environment frames | pending | pending | pending | — |
| B4 (37) | RGB + count + generated plan · LoRA 480 updates, h0 | 33/40 | 33/40 | 35/40 | 24.04 |
| M (37) | same + generated thought · LoRA 480 updates, 3/3/1 tokens | 33/40 | 33/40 | 33/40 | 15.25 |
| B4 (91) | RGB + count + generated plan · LoRA 480 updates, h0 | pending | pending | pending | — |
| M (91) | same + generated thought · LoRA 480 updates, 3/3/1 tokens | pending | pending | pending | — |

Giving the original CNN the wood readout raised ordinary completion from 40/50 to 44/50. The paired 95% map-bootstrap interval for the eight-percentage-point gain is +2 to +16 points. The corresponding GRU change was −2 points (−14 to +10). The stronger effect was on the clear S2 route, where B3 reached 19/20 and B1 reached 0/20. Both scored 0/20 at the barrier. [Inventory-control comparisons](tables/count-paired.csv)

Elapsed times include evaluator work and startup. The T4 rollout cache can favor the second policy on the same map. Use the uncached serial/overlap subset for deployment timing. The game advances on each executed action.

## Controlled wooden tasks

| Policy | Zero | Three | One, empty | One, table | Clear | Barrier | Open | Dead end |
|---|---|---|---|---|---|---|---|---|
| B1 | 14/20 | 19/20 | 16/20 | 16/20 | 0/20 | 0/20 | 5/20 | 0/20 |
| B2 | 12/20 | 18/20 | 14/20 | 8/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| B3 | 13/20 | 20/20 | 16/20 | 16/20 | 19/20 | 0/20 | 5/20 | 0/20 |
| B2-count | 11/20 | 15/20 | 11/20 | 10/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| PPO | pending | pending | pending | pending | pending | pending | pending | pending |
| B4 (37) | pending | pending | pending | pending | pending | pending | pending | pending |
| M (37) | pending | pending | pending | pending | pending | pending | pending | pending |
| B4 (91) | pending | pending | pending | pending | pending | pending | pending | pending |
| M (91) | pending | pending | pending | pending | pending | pending | pending | pending |

All 530 attempted starts were retained. Each custom pair shares a native map, nuisance state, previous NOOP and transition random stream. S1 edits a 5×5 grass patch with three trees. S2 begins with two wood and an enclosed visible tree. Its L-shaped water barrier increases the teacher route from five to eight actions. S3 has a second passage and a mirrored or rotated layout. The teacher takes eight actions on the open route and twelve around the dead end. Entry, visibility of the obstructing tile, retreat, subsequent collection and final crafting are recorded separately. CPU policies B1 and B3 have one previous action of history. B2 carries GRU state. The language arms refresh the current image and carry the initial plan and previous move.

On the 20 locked S3 dead ends, the GRU saw the obstructing location on 14 maps, entered the direct corridor on nine and returned to the mouth after exposure on four. It acquired wood after retreat on zero. The original CNN saw the obstruction and entered the corridor on 15 maps and returned on zero. This identifies where recovery broke down; the remaining starts provide no evidence that the agent ignored a visible dead end.

The S1 inventory and table combinations appeared in adaptation on earlier maps, including previous NOOP after placement. S2/S3 use familiar Craftax movement and collision in constructed layouts. New maps and longer teacher routes support a layout-transfer test. They do not establish a new mechanic.

## Stone progress

| Policy | Wood tool | Stone mined | Craft-ready | Stone tool by 256 |
|---|---|---|---|---|
| B1 | 17/20 | 12/20 | 6/20 | 4/20 |
| B2 | 10/20 | 5/20 | 4/20 | 4/20 |
| stone-CNN | 15/20 | 10/20 | 3/20 | 2/20 |

B1 and B2 were trained with wooden and stone goals. The separate late-wood-defer CNN adds 128 updates on stone demonstrations. The language adaptation was trained for wood.

![Native milestones](tables/milestones.png)

## What the planner changes

On exactly the same ordinary maps: B1 32/40, B2 33/40, B3 36/40, B4 (37) 35/40, M (37) 33/40. Relative to h0, thought generation gained 0 completions and lost 2.

![Paired map comparisons](tables/planner-differences.png)

| Family | Comparison | Base maps | Difference (percentage points) | 95% map-bootstrap interval |
|---|---|---|---|---|
| S0 | M37 minus B437 | 40 | -5.0 | -12.5 to +0.0 |
| S0 | M37 minus B2 | 40 | +0.0 | -17.5 to +17.5 |

Two independently fitted adapter/projection pairs share the pretrained model and base CNN. The within-family difference averages variants on each map before resampling maps. A zero-width interval can occur when all observed differences agree.

On pilot barrier map 430000 both M37 and B437 wrote “collect wood; place table; craft wooden pickaxe.” M37 produced “collect wood” on its first two dispatches and used DO twice, then RIGHT on the one-token dispatch. The teacher opens with UP around the barrier. B437 alternated RIGHT and DO. Both exhausted 128 actions. On the matching clear layout both crafted in five actions. The stage was appropriate, but the planner and action interface failed to select the first detour move.

## Reader and inference audit

Across 100,761 observations, the HUD template returned unknown on 2,187. Disagreements with the evaluator contract (exact count at 0–3, unknown above three): 0. Only the pixel-derived value entered the readout arms.

An independent CPU replay of the old warm-up found that changing the inventory scalar from weakly typed to explicit int32 triggered a new JAX step compilation taking 7.18 s. Repeating the signature took 1.77 ms. This reproduces a mechanism for large stalls. The historical T4 stall did not record its compiler signature. The current runner warms three steps from a restored state per family. The timing CSV reports component durations including their synchronization. Explicit CUDA barrier time, when measured, is included in the enclosing preprocessing and vision durations. Other synchronous transfers are charged to their producing component.

| Ordinary controller | Episodes | Mean startup s | Typical median ms | Typical p95 ms | Worst wait ms | Thought calls | Tokens |
|---|---|---|---|---|---|---|---|
| B1 | 50 | 0.000 | 4.6 | 5.4 | 2151.2 | 0 | 0 |
| B2 | 50 | 0.000 | 4.5 | 5.5 | 175.0 | 0 | 0 |
| B3 | 50 | 0.000 | 4.5 | 5.4 | 111.0 | 0 | 0 |
| B2-count | 50 | 0.000 | 4.6 | 5.7 | 208.8 | 0 | 0 |
| B4 (37) | 40 | 1.928 | 842.3 | 1200.6 | 8356.5 | 0 | 0 |
| M (37) | 40 | 0.567 | 493.9 | 942.8 | 1313.6 | 1011 | 2387 |

Exact teacher move agreement on visited frames. These counterfactual actions were scored at dispatch. Multiple moves can reach the same milestone.

| Family | Adapter | Thought dispatches | Gained vs h0 | Lost vs h0 | Gained vs CNN | Lost vs CNN |
|---|---|---|---|---|---|---|
| S0 | M (37) | 1011 | 13 | 14 | 35 | 14 |

Returned T4 worker ledgers sum to 0.708 device-hours including setup. Job 18 failed returning its archive and ledger, so its exact additional GPU time is unknown. Its development maps and profiling commands were resubmitted in shards. No RTX 5090 use. The initial pilot-based forecast including shard overhead was 10.30 T4-hours. VM episode-wall time sums to 0.146 hours, exclusive of warm-up, data generation and fitting.

## Public reference

The released 512-wide PPO-RNN has a broad survival objective and one billion environment frames of training. It reads local symbolic state with explicit inventory. The pinned release reports 18.78 first-life reward over 256 environments. The matched tool-completion denominator is independent of that metric.

Public rollout pending. The pinned release metadata and compatible restore function were retrieved. The VM could not fetch the two Orbax data blobs from the Hugging Face storage CDN. Their SHA-256 digests begin 25bead7246dc and f2e86dd7454e. No public trajectory or native reproduction is available for comparison.

The reset audit found different initial RGB views on all 50 S2 pairs and identical initial views on all 50 S3 pairs. A policy cannot distinguish the two S3 paths from the start frame alone. The route diagnostics count dead-end exposure only once the obstructing location enters the local field of view. All 530 states matched their manifest hashes. The symbolic input was verified as 1,345 float32 values. [Reset audit](validation.json)

## Outstanding locked trajectories

| Setting | Controller | Returned | Declared |
|---|---|---|---|
| S0 | B4 (37) | 40 | 50 |
| S0 | M (37) | 40 | 50 |
| S0 | B4 (91) | 0 | 50 |
| S0 | M (91) | 0 | 50 |
| S1 | B4 (37) | 0 | 80 |
| S1 | M (37) | 0 | 80 |
| S1 | B4 (91) | 0 | 80 |
| S1 | M (91) | 0 | 80 |
| S2 | B4 (37) | 0 | 40 |
| S2 | M (37) | 0 | 40 |
| S2 | B4 (91) | 0 | 40 |
| S2 | M (91) | 0 | 40 |
| S3 | B4 (37) | 0 | 40 |
| S3 | M (37) | 0 | 40 |
| S3 | B4 (91) | 0 | 40 |
| S3 | M (91) | 0 | 40 |

Shards that failed to start or return data have no measured outcome. The table uses all returned maps for each arm. [Queue outcomes and device ledgers](resource-ledger.json)

**Current decision.** Use h0 as the simpler language-controller reference and retain the count-conditioned CNN as the ordinary-task baseline. On the returned matched maps extra tokens added no net completions. Keep the 3/3/1 schedule experimental until route-grounded adaptation improves reserved-map outcomes. The revision trainer is implemented; its checkpoint and confirmation scores are pending.

## Artifacts

[Raw episode index](tables/episodes.csv) · [All completion curves](tables/completion.csv) · [Paired custom effects](tables/custom-paired.csv) · [Route diagnostics](tables/routes.csv) · [Replay selection and sources](replays/index.json) · [Model manifest](manifest.json) · [Frozen protocol](protocol.md) · [Run commands](RUN.md)
