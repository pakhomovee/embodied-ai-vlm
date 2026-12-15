# One policy for Lift, Stack and Sort

**Design decision.** Train one task-conditioned transformer with balanced sampling across the three tasks. Predict 30 actions per active arm, execute the first five and replan. The [existing checkpoints](README.md) predate this design.

## Model at a glance

~~~text
RGB history → shared ResNet-18 → spatial tokens ───┐
Joint history → shared MLP → arm tokens ──────────┼→ fusion encoder (2 layers)
Prompt → learned task token ──────────────────────┘          │
                                                       fused memory
                                                            ↓
Step + arm + task queries ────────────────────────→ transformer decoder (3 layers)
                                                            │
                                      ┌─────────────────────┴─────────────────┐
                              5 linear arm offsets                    1 gripper logit
                                      ↓                                       ↓
                            Add current measurement                 OPEN/CLOSE controller
                                      ↓                                       ↓
                             Joint and slew limits                   Jaw opening target
~~~

Use width 192 and six attention heads throughout. Map the console prompt to a learned Lift, Stack or Sort embedding. Include it once as a memory token and add it to every action query.

| Task | RGB views | Measured state | Console target order |
|---|---|---|---|
| Lift, Stack | Front, right wrist (called `wrist` by the console) | 6 right-arm values | Right |
| Sort | Front, left wrist, right wrist | 6 values per arm | Left, then right |

Each arm contributes five joint positions and measured jaw opening. Mask absent cameras and arms in attention, including decoder self-attention. Exclude inactive arms from the loss and console output. Single-arm inference can omit those tokens and queries entirely.

## Two synchronized input streams

Sample both streams at $t-15,t-10,t-5,t$, covering half a second at 30 Hz. Repeat the first observation for missing history after reset. Use the same learned time embedding for both streams at each timestamp.

| Stream | Encoding | Lift / Stack tokens | Sort tokens |
|---|---|---:|---:|
| Vision | Shared pretrained ResNet-18, 192 × 144 RGB, stride 16, 9 × 12 grid per image. Add spatial, camera and time embeddings. | 864 | 1,296 |
| Proprioception | Shared MLP per arm and timestamp. Encode measured joint positions, finite-difference velocities, jaw opening and previous binary gripper intent. Add arm and time embeddings. | 4 | 8 |
| Task | One learned task token | 1 | 1 |
| **Active memory tokens** | **192 channels each** | **869** | **1,305** |

Use A3-style conditioning. The actor sees the last OPEN/CLOSE decision available at each timestamp. Previous arm commands stay outside the network. The adapter retains the last issued target for slew limiting.

The fusion encoder takes the concatenated tokens and returns the same shape after two layers of self-attention. For Sort, the decoder attends to a $1305 \times 192$ memory. Its 60 queries combine 30 future step embeddings with two arm identities and the task embedding. Self-attention spans both arms so each can coordinate with the other.

## Action decoding

Share both output heads across arms. For [R1 measured-relative prediction](../../src/so101/policy/chunks.py), add every predicted arm offset to the **same current measurement**. In reported units, for action $k=1,\ldots,30$,

$$
\hat u_{t+k-1}=u_t^{\mathrm{meas}}+\Delta\hat u_k.
$$

Decode the entire chunk before queueing. Apply joint bounds and slew limits sequentially as each command is issued. The binary head predicts CLOSE versus OPEN. The gripper controller converts that decision into a percentage target using deployable feedback. Simulator contact or carrying flags are unavailable to the deployed controller.

## Calibration randomization

For rounds 11–20 the training profile is **sim2real**. The 2× setting doubles the range of the original joint calibration errors. For each active arm and each of its five joints, independently sample a gain $a$ and an offset $b$ once per episode. If $u$ denotes the console angle and $q$ denotes the physical angle, the map is

$$
q=au+b, \qquad u=(q-b)/a.
$$

| Choice | Round 11–20 setting |
|---|---|
| Nominal calibration | 50 of every 200 student episodes per task use $a=1$, $b=0$ on all arms |
| Randomized calibration | 150 of 200 use uniform gains in [0.96, 1.04] and offsets in [−4°, +4°] |
| Reset | Transform the home pose and clamp it at the mechanical stops. If contact pushes a measured joint outside the feasible command range, anchor the slew limiter to the nearest feasible target and preserve the actual observation. |
| Commands and labels | Transform issued commands to physical angles. Convert teacher targets back to console units after enforcing joint and slew limits. |
| Observations | Apply the inverse map to measured angles, then add sensor noise to the policy input. Keep calibration parameters hidden from the policy. |
| Gripper | Keep binary intent and jaw travel in percent. Apply a separate feedback bias to the jaw sensor. |

These are experimental ranges. The round-10 sweep on the current 45-second environments scored 291/300 at nominal calibration, 290/300 at 1×, 292/300 at 1.5× and 280/300 at 2×. On the 284 identical starting layouts, Stack fell from 85/89 at 1× to 76/89 at 2×. The wider range targets that weakness.

## Domain randomization profiles

Select a profile with `--profile` in [BC generation](../../scripts/generate_multitask_bc.py) and [DAgger training](../../scripts/train_multitask.py). The trainer accepts a separate `--validation-profile`. The standalone simulator retains its course defaults.

| Profile | Purpose |
|---|---|
| `course` | Course specimens and placement sampling, nominal sensor settings and dynamics |
| `legacy` | Original mixed 1× joint calibration, appearance and camera mounts for comparable round-10 validation |
| `visual_dr` | Expanded appearance, imaging, camera poses and intrinsics with nominal joints and dynamics |
| `sim2real` | Expanded visuals, 2× calibration and randomized physics and control |
| `stress` | Evaluation with up to ±5% and ±5° joint errors, 1.5× wider selected lighting, imaging and dynamics ranges, and JPEG quality down to 55 |

The [episode settings](../../src/so101/data/expert_bc.py) and [domain sampler](../../src/so101/data/domain.py) use separate random streams. During collection, joint calibration, visuals and physics each have 50 nominal assignments per aligned block of 200 seeds. Their permutations are independent. An episode can have nominal joints and perturbed cameras. Cube dimensions remain 3 cm, red and green retain their roles, and task scoring, target zones, kinematics and policy interfaces remain fixed.

### Visual randomization

| Parameter | Range on randomized episodes |
|---|---|
| Ambient and directional light | ±30% and ±40% before a warm-to-daylight RGB tint approximating 3500–6500 K |
| Direction and shadows | Rotate the light by up to 30°. Use 0–30% unshadowed fill and shadow map scale 2–10 to vary contrast and edge filtering. |
| Table and tape | RGB multiplier 0.8–1.12 with a further ±5% per channel. Table roughness 0.65–1 and specular 0.02–0.20. |
| Robot | Color ±6% per channel, roughness 0.7–1 and specular 0.01–0.15 |
| Cubes | Course specimens, randomized markings, pigment multiplier 0.8–1.15 per channel and optional fine or end grain |
| Front and wrist mounts | Front ±8 mm and ±2° per component. Wrists ±2 mm and ±1.5° per component. Rotations use rotation vectors. |
| Focal length | ±2%, independently for front and wrist camera groups. Use the resulting geometry for projection, distortion and visibility labels. |
| Exposure and white balance | Per camera ±20% exposure and ±10% per color channel |
| Blur and compression | Each enabled independently with probability 0.5 per camera. Gaussian blur σ 0.35–0.8 model pixels and JPEG quality 70–95. |
| Sensor noise | Gaussian noise with σ sampled between 0 and 3 on the 8-bit scale |

Keep parameters fixed across an episode. Generate fresh sensor noise from the seed and control step. Apply image effects at 192 × 144 after rendering. The same stored frame receives the same corruption in overlapping histories. Training uses direct 192 × 144 rendering for student collection and 640 × 480 rendering followed by area resizing for validation.

### Physics and control

| Parameter | Range on randomized episodes |
|---|---|
| Jaw, cube and table friction | Independent multipliers 0.85–1.15. Keep static and dynamic coefficients paired within each material. |
| Cube mass | ±15% via density, with unchanged size and collision geometry |
| Motor stiffness and damping | Independent multipliers 0.9–1.1 applied to both arm and gripper drives |
| Mounting position | ±2 mm independently in tabletop X and Y for each arm |
| Joint measurement noise | Gaussian σ 0–0.15° per episode, redrawn at each observed step |
| Jaw feedback | Independent constant bias of ±1 percentage point per active arm |
| Command latency | Uniformly zero or one 30 Hz control period, fixed per episode |

The delayed drive acknowledges the current clipped target while executing the preceding target. At reset it holds the starting position for the first delayed step. The [replay code](../../src/so101/expert/branches.py) restores the pending target, physical trajectory and task bookkeeping before every teacher branch. The [collector](../../src/so101/trainer/parallel.py) verifies the domain settings, branch state, first teacher action and phase. Episode metadata records the sampled domain, seed, spawn, calibration, camera offsets and signal parameters. Raw DAgger commands are the acknowledged commands. Noise samples can be regenerated from the episode seed and step.

## Round 11–15 continuation

Resume the round-10 actor and AdamW state with a fresh correction buffer. Keep 1,000 audited BC episodes per task and skip further BC epochs. Existing demonstrations retain their original physical trajectories and calibration. Apply seeded camera effects on read to their visually randomized subset. New BC generation uses the full selected profile.

Each round collects 200 complete student trajectories per task, with the task deadline of 1,350 commands. Run five blocks of 150 optimizer updates with batch size 64. Use a constant head learning rate of $10^{-5}$ and a backbone rate of $10^{-6}$. Round 11 draws 32 current corrections and 32 BC samples per update. Subsequent rounds draw 32 current corrections, 16 corrections from earlier continuation rounds and 16 BC samples. [Sampling](../training/streamed-sampling.md) gives extra weight to failed episodes and recovery windows.

Compare checkpoints on 100 fixed validation seeds per task with the legacy profile and current success criteria. This measures retention. Evaluate robustness separately with matched randomized profiles.

## Round 16–20 continuation

Continue the same schedule from round 15 with the full AdamW state, BC data and corrections dating back to round 11. The [handoff guide](../training/multitask-handoff.md) links the release and documents measured results and replay requirements.

## Training loss

Use the same temporal weights for arm regression and gripper classification in behavior cloning and DAgger. Action 1 is the first command issued from the new plan. Actions 1–5 receive the most weight because the controller executes them before replanning.

| Prediction horizon | Loss weight |
|---|---:|
| Actions 1–5 | 4× |
| Actions 6–10 | 2× |
| Actions 11–30 | 1× |

For each active arm and action, compute mean L1 over the five **decoded** arm targets in the same normalized coordinates as the expert labels, before command limiting. Use binary cross-entropy with logits for expert gripper intent. Apply the following reduction separately to each loss, where $m_{r,k}$ marks a valid action for arm $r$.

$$
L_{\mathrm{head}} =
\frac{\sum_{r,k} m_{r,k} w_k \ell_{r,k}}
     {\sum_{r,k} m_{r,k} w_k}.
$$

Exclude padding and inactive arms from both sums. Average valid windows equally. A complete single-arm chunk has weight 50, of which the first five actions contribute 20 (40%). A complete Sort chunk has weight 100.

$$
L = L_{\mathrm{arm}} + \lambda_g L_{\mathrm{gripper}}
  + \lambda_p L_{\mathrm{localization}} + \lambda_c L_{\mathrm{grasp}}.
$$

Train auxiliary heads for object localization in front and wrist views and current grasp state where labels are available. These losses use observation-time labels and receive no future-action weighting. The continuation uses $\lambda_g=0.05$, $\lambda_p=0.1$ and $\lambda_c=0.05$.
