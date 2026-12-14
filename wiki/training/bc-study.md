# SO-101 behaviour cloning study

**First decision** — does adding the last issued command improve stable red-cube pickup on both tasks? The [first GPU comparison](../../experiments/chunk-bc.md) used five-action execution and a historical A0 control. A1 improved Stack pickup. A0 retained the highest Lift pickup count. The full deterministic and variational ACT comparisons remain open. Keep separate actors for Lift and Stack. Use the console prompt to choose one.

[VM commands](runbook.md) · [Measured results](bc-results.md) · [Training settings](../../configs/training.yaml) · [Scoring](../evaluation/README.md)

The [follow-up study](../../experiments/mixed-bc-plan.md) adds real demonstrations with edit masks and two matched linear arm heads. `measured_relative` adds the current measured pose to the five arm outputs, while `linear_absolute` directly predicts those targets. Both use an absolute continuous gripper. The original `relative` and `hybrid` modes retain the previous issued command as their arm reference.

## Why these experiments

The previous GPU run reached 13 pickups by step 300 per 100 development episodes on each task. Lift completed once and Stack never completed. In the previous held-out analysis, repeating the last gripper target had about 0 and 0.16 percentage points of error during Lift hold and Stack carry. Using measured opening gave 7.11 and 18.84 points. A grasped cube can physically block the jaws. Their position alone leaves the intended closing pressure ambiguous.

At validation starts, at least one joint exceeded its first-step slew limit in 87.4% of Lift and 95% of Stack proposals. A low average chunk error can still produce a poor first executable action. The prior camera swaps raised Lift closure L1 from 0.0725 to 0.1170 with front swaps and left it at 0.0725 with wrist swaps. These teacher-forced probes motivate wrist supervision. Only closed-loop comparisons can establish whether it helps.

| Evidence | Decision and qualification |
|---|---|
| [Zhao et al., ACT](https://arxiv.org/abs/2304.13705), [LeRobot ACT](https://huggingface.co/docs/lerobot/act) | Predict chunks of commanded position targets from measured joints and spatial RGB. Separate the effect of posterior training from fusion, history and normalization. Their bimanual results do not set a success expectation for this arm. |
| [Feng et al., action spaces](https://arxiv.org/abs/2602.23408), [LeRobot representations](https://huggingface.co/docs/lerobot/action_representations) | Use one fixed chunk reference to avoid accumulating sequential errors. The last issued target and the per-offset slew scale are hypotheses specific to this project. |
| [Wen et al., keyframes](https://proceedings.mlr.press/v139/wen21d.html), [proprioception study](https://arxiv.org/abs/2509.18644) | History may let an actor imitate persistence. Look for failure to initiate motion and compare command swaps, transition windows and direction on moving joints. |
| [Chi et al., Diffusion Policy](https://arxiv.org/abs/2303.04137) | Separate prediction length from replanning frequency. Test responsiveness on each fixed checkpoint before training a different predictor. |
| [Mandlekar et al., RoboMimic](https://proceedings.mlr.press/v164/mandlekar22a.html), [SO-101 data scaling](https://arxiv.org/abs/2610.37170), [validation loss study](https://arxiv.org/abs/2611.00283) | Track operator provenance, collect missing recoveries and select checkpoints in simulation. Dataset size, controller and task distributions differ across these studies. |
| [James et al., auxiliary supervision](https://arxiv.org/abs/1707.02267), [ACT backbone](https://github.com/tonyzhaozh/act/blob/main/detr/models/backbone.py) | Compare visual localization losses and frozen early layers separately. Keep privileged labels outside the inference API. |
| [Ross et al., DAgger](https://proceedings.mlr.press/v15/ross11a.html), [MimicGen](https://arxiv.org/abs/2310.17596) | Let the learner reach difficult states, label an expert suffix and verify assisted motion. This selective collection process does not implement full online DAgger. |

## Policy boundary

The [course announcement, §§4.2–4.5](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf) and [console specification, §§3.2–3.4](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_details/track1_realworld_details.pdf) guide the following interpretation. The deployable actor receives two 640 × 480 uint8 RGB views, the prompt and six right-arm measurements. Its only additional state is its own causal memory. The output is five joint positions in degrees and continuous gripper opening in percentage points at 30 Hz. The handout does not explicitly address auxiliary labels. Document their use, leave them disabled by default and retain a matched comparison with zero auxiliary weights. Simulator poses, contacts, phase, rewards, success, future actions and seeds never enter the deployed network.

### Deterministic chunk actor

```text
front + wrist at t−5,t → resize 192 × 144 → shared ResNet-18 → 4 × 5 × 6 spatial tokens
                                                                + learned time/view/position
measured joints at t−5,t + optional command at t−1 → state token ─────┤
30 learned action queries → 3 decoder layers attending to memory ←────┘
                          → 30 × 6 tanh → absolute targets → queue or ensemble
                          → joint bounds and slew limiter → one issued command
```

The [actor](../../src/so101/policy/actor.py) uses 192 channels, six heads, feed-forward width 768 and dropout 0.1. The first measurement pads missing history and initializes the previous target. Every call advances observation history and saves the command actually issued after limiting. Reset clears history, the queue and overlapping plans.

Let $p_t=u_{t-1}$, $s_j$ be the per-step slew limit, and $b_j=u_j^{max}-u_j^{min}$. The absolute baseline uses $2(u-u^{min})/b-1$. For A2 and offsets $0\le k<30$,

$$D_{k,j}=\min((k+1)s_j,b_j),\qquad
r^*_{t,k,j}=\frac{u_{t+k,j}-p_{t,j}}{D_{k,j}},\qquad
\hat u_{t+k,j}=p_{t,j}+D_{k,j}\tanh z_{t,k,j}.$$

[ActionCodec](../../src/so101/policy/chunks.py) applies the equivalent scale $2D/b$ in normalized absolute coordinates. Reconstruct the **entire** plan using that one anchor before queueing. Later proposals still need sequential limiting relative to the latest issued command. Hybrid uses absolute gripper targets. Mask padded future actions, then average L1 over joints and valid offsets for each start. Average those per-start losses.

### Reduced ACT reference

```text
current RGB → shared ResNet-18 → 2D sine/cosine position + camera embeddings ─┐
current measured joints → training-split standardization → state token ──────┤
B0 constant zero or B1 sampled style → projection → style token ─────────────┘
     → 3-layer fusion encoder → 3-layer decoder with 30 queries
     → standardized absolute commands → inverse transform → shared execution

B1 training only
[CLS, measured joints, valid future targets] → 3-layer masked posterior encoder
     → μ, log variance → 32-dimensional reparameterized sample
```

Fit each joint's state and target statistics on training rows only. B0 always uses zero style. B1 optimizes masked standardized L1 plus $10 D_{KL}(q_\phi(z|q_t,A_t)\Vert\mathcal N(0,I))$, summed across latent dimensions and averaged over examples. Both evaluate with zero style. The [posterior](../../src/so101/trainer/heads.py) and auxiliary heads are present in resumable training state only. Watch training KL, variance and reconstruction alongside zero-style validation. Persistently near-zero KL and unit variance suggest collapse. Try one matched run at weight 1. This implementation uses shorter chunks, smaller transformers and two single-arm cameras compared with common ACT configurations.

## Data and optimization

Use [lerobot-v3-bc-v1](../data/README.md#curated-simulation-demonstrations) unchanged. Group all parent resets at split seed 42 before exclusions. The trainer records rejected parents and their assignments. Initialization, sampling and augmentation seeds change together across 42, 43 and 44.

| Source | Train / validation | Interpretation |
|---|---:|---|
| Lift | 31 / 9 | Training has 14 holds from simulated continuation of the last target and 17 height-only episodes. Mask missing futures. |
| Timed Stack | 40 / 10 | Training has 32 operator-derived and eight simulator-assisted continuations. Validation has three assisted episodes. |
| Unrestricted Stack | 40 / 10 | Separate comparison only. The same parents occur in timed Stack. |

Start with 50% uniform and 50% phase-balanced sampling within episodes. Keyframe sampling uses 40% uniform, 40% phase-balanced and 20% within five steps of transitions. Include ≥2 pp gripper moves, grasp, pickup, support and release. Older Lift rows lacking pickup ticks use 15 consecutive grasped frames above 2 cm as a sampling proxy. Scoring uses physics ticks. Apply independent per-view gain and bias shared over time. The stronger experiment adds wider exposure, noise and JPEG compression. Preserve geometric calibration.

Use AdamW, head LR 0.0003, backbone LR 0.00003, weight decay 0.0001, gradient norm limit 1, batches of 32 and two workers. Run up to 20 epochs. Evaluate at 1, 5, 10, 15 and 20. Abort on nonfinite loss or gradient. Stop at 15 when pickup by 300 was zero at both 10 and 15 and grasp did not improve. The regularization comparison freezes BatchNorm statistics and the stem through ResNet layer 2.

## Experiment order

| ID | Conditioning and targets | Decision |
|---|---|---|
| A0 | Historical two-frame actor, no target history, absolute | Reproduce and sweep execution on the VM. Retrain A0 for a matched current-code control if needed. |
| A1 | Full previous command, absolute | Test the contribution of intent. |
| A2 | Full previous command, relative | Check initiation, limiter frequency and grip loss against A1. |
| A3 / hybrid | Gripper history only, absolute / full history, relative arm and absolute grip | Trigger A3 for approach stalls, hybrid for release regressions. |
| B0 / B1 | Current observations, standardized absolute targets, deterministic / CVAE | Hold the chosen execution setting constant. Independently sweep overlapping plans for both actors. |

Execute 5, 3 or 1 at 6, 10 or 30 queries/s. Ensembling queries at every step. For $n\le30$ retained plans ordered oldest to newest, use offset $n-1-i$ in plan $i$ and normalized weight $\exp(-0.01i)$. All terms predict one physical tick. Compare latency, jitter, clipping, hold and release. Prefer a setting that can meet the 33.3 ms control period on the target host.

If stalls dominate, try keyframes or A3. For approach misses try front localization. For grasp errors try wrist localization. For lost grips try A2 or shorter queues. For interrupted holds test ensembling. When pickup succeeds but placement fails, test alignment and placement corrections. Isolate overfitting via the frozen backbone. Escalate spatial resolution to 320 × 240 with stride-16 features only if localization still limits performance.

### Optional visual supervision

[Aligned labels](../../src/so101/data/supervision.py) start from the settled reset and use diagnostics from transition $t-1$ for observation $t$. Convert face-frame origins to collision centers with the rotated 15 mm local offset. Use calibrated front distortion and wrist forward kinematics from the measured arm. A local RGB color check approximates visibility and can miss occluded or poorly lit cubes. Mask invalid projections. The front predicts red and, for Stack, green. The wrist predicts red. Convolutional heatmaps and spatial softmax yield normalized image centers. The grasp classifier uses fused features. Stack displacement uses current visual features and predicted coordinates, with horizontal displacement scaled by 0.166 m.

$$L=L_{BC}+0.1L_{front}+0.1L_{wrist}+0.05L_{grasp}+0.1L_{alignment}.$$

Use L1 for coordinates and alignment, binary cross entropy for grasp. Omit green and alignment terms on Lift. Compare against identical training with these coefficients zero. Keep the original demonstration collection through A and B. Then collect [targeted interventions](../data/README.md#targeted-interventions) only where rollouts show missing recovery behaviour.

## Promotion

Use the [fixed protocol](../evaluation/README.md#bc-study-protocol). First aim for 30/100 stable pickups by 300. Repeat the two strongest candidates on seeds 43 and 44. Require median pickup of at least 70/100 across all three training seeds in the original study. Report course height, project hold and Stack completion separately, aiming above 50/100 for each. Confirm finalists on unseen resets, freeze the selected actor and evaluate the reserved test set once. Keep any later real-arm work separate.
