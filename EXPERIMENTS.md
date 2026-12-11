# Craftax Classic experiments across branches

The project uses Craftax Classic to study how agents learn crafting tasks, how visual and language inputs affect decisions, and how to train or evaluate vision-language agents. This report summarizes recorded experiments and their evaluation settings.

## What each branch contributed

- **`main`** reproduced the wood-then-water pilot with a scripted teacher, random actions and pixel imitation. It then extended the benchmark to wooden and stone pickaxes using all 17 native actions. The crafting studies tested memory, demonstration order, instruction-specific policies, inventory readouts and SmolVLM planning. Matched scenes varied inventory, table placement or route layout to distinguish correct decisions from eventual task completion. [Pilot](results.md) · [Crafting experiments](checkpoint/CONTINUATION.md) · [Locked-map evaluation](checkpoint/night/REPORT.md)
- **`codex/ppo-baseline`** added a reproducible pixel-only PPO suite for wooden and stone pickaxes and swords. Plain PPO uses sparse achievement rewards. Assisted runs add intermediate rewards and initialize the two pickaxe policies from demonstrations. The suite includes checkpoint selection on development maps and a separate final evaluation. [Suite](https://github.com/pakhomovee/embodied-ai-vlm/blob/986a4cb/ppo_baseline/README.md) · [Run handoff](https://github.com/pakhomovee/embodied-ai-vlm/blob/72baf95/TEAM_HANDOFF.md)
- **`codex/grpo-training`** built online training for Qwen3.5-0.8B with asynchronous GRPO and optional per-turn credit. It also added a separate short-block A2C trainer that can update before games end, recent reasoning history across updates and tools for matched checkpoint evaluation. [Training handoff](https://github.com/pakhomovee/embodied-ai-vlm/blob/72baf95/TEAM_HANDOFF.md)
- **`craftax-rl`** explored reward design and an achievement curriculum. In the offline reasoning audit, DeepSeek extracted factual claims from recorded Qwen3-VL-8B thoughts and the simulator verified them. In the online curriculum, ordinary games were mixed with restored practice scenes that prompted a specific achievement and rewarded its completion. [Reward audit](https://github.com/pakhomovee/embodied-ai-vlm/blob/6fab3a2/deepseek-rewards/README.md) · [Curriculum log](https://github.com/pakhomovee/embodied-ai-vlm/blob/6fab3a2/shareddoc.md)
- **`internvl-craftax-eval`** packaged an InternVL3.5-8B inference server, replay viewer and simulator-labeled benchmark covering perception and one-step mechanics from screenshots or stated facts. A separate experiment compares free decoding against decoding constrained to the 17 legal actions. [Scene benchmark](https://github.com/pakhomovee/embodied-ai-vlm/blob/c87bf0d/benchmarks/craftax_understanding/README.md) · [Action interface](https://github.com/pakhomovee/embodied-ai-vlm/blob/c87bf0d/README.md#evaluate-the-action-interface)

## Recorded outcomes

| Branch | Experiment | Outcome | Evaluation setting |
| --- | --- | --- | --- |
| `main` | Wood first, then water | Scripted teacher **20/20**, pixel imitation **1/20**, random **1/20** | Same 20 development maps, 48-action cap |
| `main` | Stone-pickaxe demonstration order | Deferring the last wood pickup until after mining improved completion from **2/20 to 6/20** | Same 20 development maps and matched fine-tuning budgets |
| `main` | Pixel-derived wood count | CNN wooden-pickaxe completion improved from **40/50 to 44/50** | Same 50 locked ordinary maps, 128-action cap |
| `main` | SmolVLM thought generation | Extra thought tokens achieved **33/40**, compared with **35/40** for the same language controller using its pre-generation state | Same 40 returned locked maps, one adapter |
| `codex/ppo-baseline` | Assisted PPO, four crafting goals | Wooden pickaxe **20/20**, stone pickaxe **19/20**, wooden sword **20/20**, stone sword **3/20** | Best development checkpoint scores. Final archive remained unverified |
| `codex/grpo-training` | Short-block A2C and reasoning history | GPU updates verified. Frozen v60 with history off scored **0/16** on wooden pickaxes | 64-action cap. The history-on arm ran out of memory and matched learning gains remain unverified |
| `craftax-rl` | Simulator-verified reasoning reward | Across **648 turns in 11 games**, the reward added **+4.50** in bonuses and **−11.70** in penalties | Retrospective scoring on untuned Qwen3-VL-8B trajectories |
| `craftax-rl` | Prompted achievement curriculum | First verified mixed optimizer batch used **91 fresh decisions**, including **43 from 12 practice scenes** | Confirms training on scene data. Improvement on unaided games remains unverified |
| `internvl-craftax-eval` | Scene understanding and action decoding | **108 scenes** (36 development, 72 test) and **16 fixed action contexts**. The branch includes inputs and scoring code. No model scorecard was found in the snapshot | One-step probes and fixed-context generations |

The table compares outcomes within each protocol. Success counts across branches use different map sets, action limits and training conditions. Replay scores, dataset sizes and verified optimizer updates measure different outcomes from in-game crafting success.
