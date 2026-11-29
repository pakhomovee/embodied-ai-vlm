# First CPU checkpoint

On the 20 development maps, the teacher completed the ordered task every time. The ordinary pixel player completed it once, as did the uniform random player. Supplying the correct subgoal yielded zero completions in this fit.

## Machine and protocol

The VM ran Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic x86_64, with three available AMD EPYC-Rome logical CPUs (affinity 0–2) and 7.75 GiB visible RAM. JAX used the CPU backend, and OpenBLAS used one thread. The system interpreter was Python 3.14.4. The project-local environment used it because 3.12 was absent and the standalone interpreter download was blocked. Craftax 1.7.0, JAX and jaxlib 0.12.1, NumPy 2.5.5 and all other package pins installed unchanged. The dependency check passed. [Requirements](craftax_pilot/requirements.txt)

On seed 1000, DOWN changed the 63×63 RGB frame while both achievement flags stayed false. DO then set the wood flag alone. Continuing the teacher episode produced LEFT, UP, UP, UP, DO and a successful drink on turn 7. The seven pre-action frames and final frame matched the supplied replay pixel for pixel. [First frame](craftax_pilot/vm_results/smoke/reset.png) · [After DOWN](craftax_pilot/vm_results/smoke/DOWN.png) · [Smoke scores](craftax_pilot/vm_results/smoke/smoke.json) · [Teacher GIF](craftax_pilot/vm_results/teacher/replay.gif)

Training seeds 0–99 yielded 100 successful teacher demonstrations and 1,100 decisions. Every regenerated RGB frame, action, phase, seed and turn index matched the supplied arrays. Both classifiers were fitted afresh. All policies used evaluation seeds 1000–1019 and a 48-action limit. Reserve new seeds for final evaluation. [Regenerated training data and fits](craftax_pilot/vm_results/train/) · [Original pilot logs](craftax_pilot/results/)

| Method and raw logs | Wood first | Completed both |
|---|---:|---:|
| [Scripted teacher (full map)](craftax_pilot/vm_results/teacher/) | 20/20 | 20/20 |
| [Uniform random](craftax_pilot/vm_results/random/) | 11/20 | 1/20 |
| [Pixel imitation](craftax_pilot/vm_results/rgb/) | 6/20 | 1/20 |
| [Pixel imitation + simulator-supplied subgoal](craftax_pilot/vm_results/subgoal/) | 5/20 | 0/20 |

Wood first counts episodes that collected wood before any drink, including those that later timed out. Completed both requires a subsequent drink. Every per-seed outcome, episode length and action sequence matched the supplied pilot despite the Python change.

## One failure on seed 1000

The pixel player moved LEFT, then UP. From turns 3 through 39 it pressed DO 37 times at position (row 31, column 31), facing **grass** to the north. It moved UP on turns 40 and 41 and pressed DO facing water on turn 42. The episode ended water-first with no wood. Facing and tile labels were recorded after each decision from the pre-step state. [Failure GIF](craftax_pilot/vm_results/rgb/replay.gif) · [First repeated DO](craftax_pilot/vm_results/rgb/turn_003.png) · [Turn log](craftax_pilot/vm_results/rgb/turns.jsonl) · [Episode scores](craftax_pilot/vm_results/rgb/episodes.csv)

One possible explanation is that similar-looking frames plus the same previous action kept producing the same prediction. The run shows the repeated choice and its consequence. It does not establish which input feature drove the classifier.

**Recommended next experiment.** Test just “collect wood” with the current pixel player on the same 20 development maps for up to 48 actions. Score three successive events using the simulator offline — standing beside a tree, facing it, and pressing DO while facing it. Report the number of maps reaching each event, plus steps to collection. The first large drop identifies whether to work on approach, orientation or interaction before investing in the planner.

## Hosted inference

Ten teacher frames were selected with sampling seed 42 from the regenerated archive. The manifest records their order, previous actions and native RGB hashes. Both adapters send the same 189×189 PNG content and prompt for each selected frame. [Matched frame manifest](craftax_pilot/vm_results/matched_frames.csv)

| Provider and requested model | A · median / first call / valid replies | B · seed 1000, up to 12 actions | Reason |
|---|---|---|---|
| OpenAI · gpt-4.1-mini | not run | not run | OPENAI_API_KEY absent |
| DeepSeek · deepseek-flash, thinking disabled | not run | not run | DEEPSEEK_API_KEY absent |

Zero hosted requests were made. Model availability, image acceptance, returned model names, latency and live play remain unverified for both providers. No model was substituted. The README gives separate commands for each of the four runs. [Benchmark commands and timing definitions](README.md#hosted-benchmarks)

Offline adapter checks confirmed that both providers receive identical image and text payloads for all ten manifest entries. With local response fixtures, a valid DOWN advanced the live game, and a subsequent invalid reply or timeout stopped it after one applied action. These checks used no provider service.
