# First Lift and Stack training failure analysis

> Historical single-command experiment. The [current runbook](training/runbook.md) uses verified LeRobot v3 replays, action chunks and separate evaluation seeds. The pickup experiment below remains a diagnostic.

The first behavior cloning (BC) and PPO runs exposed an early manipulation failure. Lift BC occasionally acquired and held the red cube. Its selected PPO successor failed before contact on the same successful seed. Both Stack policies failed to grasp red in the three paired diagnostic replays. The lower final center distance on one Stack seed came from moving the green cube across the table.

## Run and evidence

The four `v3-cu126-s42` runs were recorded at revision `7a22eeb99d7fae4ae3e0aa7c0c9990452e6384c0`. Each task used 40 training and 10 validation demonstrations, 20 BC epochs, and a PPO warm start from BC `best.pt`. PPO used two environments and collected 256 transitions per update for 50 updates. The final tests evaluated the selected BC and PPO actors on the same 100 seeds (`500000` through `500099`) and the same resolved environment for each task. The cutoff was 390 control actions at 30 Hz, or 13 seconds of simulated time. [Training settings](../configs/training.yaml) · [Evaluation entry point](../scripts/evaluate_policy.py)

`so101-training-logs.tgz` contains all four runs’ configurations, demonstration splits, metric streams, 60 intermediate validation reports, and four final test reports. `replay-diagnostics-nhI9jy.tar.gz` contains eight fresh runs from the selected actors, with per-step commands, measured joint states, object poses, and scorer diagnostics. Each replay report matches the corresponding original test result, and the reset metadata matches within each BC/PPO pair. The three Stack seeds were selected after the tests to inspect different kinds of timeout. Use the full 100-seed reports for success rates.

## Held-out results

| Metric | BC | PPO |
|---|---:|---:|
| Lift · crossed 5 cm with a grasp by action 300 | 3/100 | 0/100 |
| Lift · crossed 5 cm with a grasp at any point in the episode | 4/100 | 0/100 |
| Lift · completed the three-second hold | 1/100 | 0/100 |
| Stack · completed a stable stack | 0/100 | 0/100 |
| Stack · median final horizontal center distance | 72.7 mm | 72.9 mm |

The Lift scorer measures the lowest transformed collision corner above the tabletop. The full task requires an opposing-jaw grasp, at least 5 cm of clearance, and three continuous seconds within the configured movement bounds. In Stack, the red cube must rest on green within 5 mm of its horizontal center, the arm must be clear of both cubes, and the stack must remain stable for 0.5 s. A decrease in center distance on its own says little about the grasp, transport, or release stages. [Lift scorer](../src/so101/simulator/lift_env.py) · [Stack scorer](../src/so101/simulator/stack_env.py)

## Lift failed at approach and grasp after PPO

**BC on seed `500035`.** The moving jaw first contacted red at 1.07 s. The scorer detected the opposing-jaw grasp at 2.30 s, and both jaws remained in contact through completion. The cube first cleared 5 cm at 5.50 s. One speed interruption reset the hold timer. The episode ended successfully at 9.15 s with roughly 80 mm of underside clearance. This run shows that the actor and simulated gripper can perform the full task on at least one held-out start.

**PPO on seed `500035`.** The arm moved but recorded zero jaw contacts during all 390 actions. By about 3 s the gripper was near the target opening it would keep for the rest of the episode, about 66%. The cube remained on the table. The lost success on this seed came from an approach and acquisition failure before any hold could begin.

**Other BC trials.** Seed `500056` reached 5 cm and held for 2.72 s before timeout. The trace summary records drift and speed interruptions. Two other trials crossed 5 cm at some point, one after action 300. Across the 100 PPO test seeds the actor registered zero height crossings. Each of the ten PPO validation reports also recorded zero crossings on the fixed 12-seed validation set.

The 50 eligible Lift demos were collected under the earlier height-only stopping rule. They supply approach, grasp, and lift examples, with zero verified three-second holds. That gap can matter once the actor reaches a stable pickup. The replay on `500035` places the observed PPO failure earlier, at reaching the cube and closing around it. [Lift data coverage](training/runbook.md#lift-hold-coverage)

## Stack failed to acquire the red cube

All six diagnostic Stack rollouts timed out. The scorer’s persistent `had_red_grasp` flag stayed false in all of them. The step traces also show zero force-bearing jaw contacts on red at the sampled control steps and no meaningful red underside clearance above the table.

| Seed | BC trace | PPO trace |
|---|---|---|
| `500005` | Red shifted 5.4 mm and green shifted 21.8 mm across the table. The resulting final center distance was 36.9 mm. | Red stayed in place and green shifted about 5 mm. Final distance was 65.3 mm. |
| `500013` | The arm moved with the gripper open. Both cubes stayed in place. | The arm closed the gripper away from red. Both cubes stayed in place. The two policies ended at the same 72.0 mm separation. |
| `500084` | The arm moved, and both cubes stayed in place. Final distance was 73.4 mm. | Green shifted 40.5 mm while red stayed in place. The shift reduced the final distance to 40.6 mm. |

On PPO seed `500084`, the episode records continuous arm–cube contact from about 2.3 s through timeout. At about 3.5 s the measured gripper reached 100% open while the applied command was already about 2% open. That gap persisted through the final frame. The trace is consistent with contact obstructing closure. The specific contact pair requires additional simulator logging or camera footage. [Gripper target and measured state](../src/so101/actuator/joints.py) · [Stack contact checks](../src/so101/simulator/stack_env.py)

Across all 100 Stack test seeds, both policies timed out and 68 paired episodes had final center distances within 1 mm of each other. The full reports record terminal geometry. The six detailed traces show the failures before transport or release on those selected seeds. In the demo set, **48 of 50** successful Stack recordings supported a grasped red cube at least 2 cm above the table for 15 consecutive recorded control steps by action 390, while only **17 of 50** completed the full stack by then. The current demos provide pickup examples across many starts and a smaller set of placements that fit the benchmark deadline.

## PPO updates and checkpoint selection

| Training signal | Lift PPO | Stack PPO |
|---|---:|---:|
| Collected transitions | 12,800 | 12,800 |
| Completed training episodes | 32 timeouts | 32 timeouts |
| Successful training episodes | 0 | 0 |
| Updates hitting the approximate KL cutoff of 0.02 | 50/50 | 50/50 |
| Median logged approximate KL | 0.039 | 0.061 |
| Selected checkpoint | Update 5 | Update 5 |

Zero successful training episodes means PPO saw no terminal success reward during either run. The logs show the approximate KL of the minibatch that triggered early stopping. The update loop can detect an overshoot only after an earlier optimizer step has already changed the policy. The logs lack minibatch counts, so the exact amount of optimization completed on each update remains unknown. These measurements justify checking update size in the next pilot. They cannot isolate which change in the policy caused an individual missed grasp. [PPO optimizer and logging](../src/so101/trainer/ppo.py#L88) · [Task reward](../src/so101/trainer/task.py#L71)

All BC epochs scored zero full successes on the fixed 12 validation seeds. The validation NLL tie-break therefore chose **Lift epoch 12** and **Stack epoch 8**. Those NLL minima indicate how well the actor fit held-out demonstrations and offer limited information about recovery during closed-loop control. For PPO, the initialized BC actor was outside the candidate set. Update 5 was the first evaluated PPO actor, scored zero, and survived every later tie because the selector requires a strict improvement. The checkpoint rule explains why the final test used update 5. The remaining zero-success validations show why a selection change alone would leave the underlying learning issue unresolved. [BC validation and selection](../src/so101/trainer/bc.py#L79) · [PPO checkpoint selection](../src/so101/trainer/ppo.py#L155)

## Next experiment

The original BC runs trained the ResNet-18 encoder from random weights on 40 training demos per task. The next BC runs default to ImageNet-1K initialization and fine-tuning, with the input normalization saved in the checkpoint. To isolate the effect of this change, compare pretrained and scratch runs with identical pickup sampling and development seeds. `bc.pretrained_encoder=false` selects the scratch variant. [Actor training](../src/so101/trainer/bc.py) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

1. **Train a Stack pickup BC variant.** Increase sampling from approach, closure, and initial lift in the existing trajectories. Use the same two views and joint-target interface. Measure a pickup when opposing jaws hold red with at least 2 cm of underside clearance for 0.5 continuous seconds. Log first contact, first grasp, pickup time, peak red height, pre-pickup green displacement, and sustained target-to-measured gripper error.
2. **Compare five BC epochs with the original checkpoint on 20 fresh seeds.** Use 14/20 pickups as a first gate, then confirm on 100 fresh seeds. If the policy still misses red or closes in free space, add expert corrections starting from those policy-generated situations. For Lift, extend or recollect verified hold trajectories. For full Stack, collect faster transport, release, and dwell demonstrations that fit 390 actions.
3. **Use reliable pickup as the entry criterion for PPO.** Score BC as the update-zero candidate, lower the actor learning rate initially, and log the realized KL and the optimizer steps completed. Compare the early PPO checkpoints against BC on matched seeds and track the pickup rate alongside full task success.

### Run the Stack pickup BC comparison

The original seed-42 split gave 38 training prefixes and 10 validation prefixes using 30 Hz diagnostics. The current `bc.pickup_only=true` setting requires a physics-confirmed pickup by action 300 and includes the action containing the confirmation tick. After [command verification and replay](training/runbook.md#verify-commands-and-observations), the local split yielded 22 training prefixes and 7 validation prefixes. BC balances early approach with final approach, closure and lift within each prefix. The split is assigned before trimming, and `dataset.json` records how many steps each episode contributes. Checkpoint selection uses the physics-tick pickup rate by action 300, with offline validation likelihood as the tie-break. Full-task validation still uses the normal Stack scorer.

From the GPU VM repository root, run the five-epoch candidate and score the original actor on the same development seeds.

```bash
run=runs/stack-pickup-bc-imagenet-s42
.venv/bin/python scripts/train_bc.py --task stack --device cuda --seed 42 \
  --data dataset/lerobot-v3/sim/stack --output "$run" \
  bc.architecture=single bc.pickup_only=true bc.epochs=5 bc.evaluation_episodes=20 bc.evaluation_seed_start=600000 &&
.venv/bin/python scripts/evaluate_policy.py --device cuda \
  --checkpoint runs/stack-bc-v3-cu126-s42/best.pt \
  --episodes 20 --seed-start 600000 --output "$run/baseline.json"
```

Compare `pickup_rate_by_300` in `baseline.json` and the candidate validation reports. Also check `first_contact_s`, `first_grasp_s`, `first_pickup_s`, `peak_red_height_m`, and `pre_pickup_green_displacement_m` in the per-seed records. Confirm a candidate that reaches the first gate on 100 fresh seeds before advancing to PPO.

## Material for an independent analysis

| Archive | What it contains | What it supports |
|---|---|---|
| `so101-training-logs.tgz` | 76 JSON or JSONL files. Run configuration, demonstration splits, metrics, and validation and test reports. | Verify evaluation settings, checkpoint selection, learning curves, and paired outcomes. |
| `replay-diagnostics-nhI9jy.tar.gz` | 24 JSON or JSONL files. Eight evaluation reports, eight episode metadata files, and eight per-step traces. | Inspect the action targets, joint tracking, object motion, and the stage at which each replay failed. |

Both archives are trace and report bundles. To let a reviewer run policy inference, create a third bundle on the VM with the four evaluated `best.pt` checkpoints and their accompanying metadata. From the VM repository root in Bash:

```bash
tar -czf /tmp/so101-actor-checkpoints.tgz \
  runs/{lift,stack}-{bc,ppo}-v3-cu126-s42/{best.pt,run.json,dataset.json,test.json}
```

Share that bundle alongside the two diagnostic archives and point the reviewer to revision `7a22eeb99d7fae4ae3e0aa7c0c9990452e6384c0`. The `best.pt` files contain the actor’s weights, task, model settings, and joint-target configuration. The adjacent `dataset.json` supplies the demonstration seed exclusions used by the evaluator. Include PPO `latest.pt` separately if the reviewer also wants to test the actor from the last update. [Actor checkpoint format](../src/so101/policy/actor.py#L49) · [Evaluator arguments](../scripts/evaluate_policy.py#L11)
