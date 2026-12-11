# CrafterDojo

Pretrained model experiment for Craftax-Classic. The CPU smoke test loaded all six checkpoints. VPT-base unlocked 22/22 achievements in one episode, and Steve-1 collected a sapling in 12 steps.

| Model | Checkpoint size | Input | Target | Architecture |
| --- | ---: | --- | --- | --- |
| CrafterVPT (tiny / base / large) | 13 / 63 / 257 MB | History of `144×144×3` RGB `uint8` frames | Predict the expert's next action among 17 discrete actions | IMPALA ResNet + Transformer-XL |
| CrafterCLIP | 634 MB | RGB clips in `B×T×3×144×144` layout and text up to 77 tokens | Align clips and captions in a shared 512-dimensional embedding space | MineCLIP with a ViT-B/16 image encoder, CLIP text encoder, and temporal attention pooling |
| CrafterSteve-1 policy | 65 MB | Same pixel input as VPT plus a 512-dimensional visual goal | Follow an instruction by selecting among the same 17 actions | CrafterVPT-base with LoRA and goal conditioning |
| CrafterSteve-1 prior | 9 MB | 512-dimensional CrafterCLIP text embedding | Generate a 512-dimensional visual goal for the policy | MLP-based conditional VAE |

**Data.** CrafterPlay contains expert gameplay trajectories. CrafterCaption annotates six-frame clips from those trajectories with action descriptions. Harvard Dataverse hosts both, with a 10-episode sample. [Dataset downloads](https://github.com/frechele/CrafterDojo#datasets)

**Text demo.** Pass your own prompt via `'runner.eval.instruction=collect a sapling'`. The demo uses the pretrained weights and CLIP tokenizer. [Installation and verification](INSTALLATION.md)

## Hierarchical planners

DEP and H-DEP use the same pretrained CrafterSteve-1 checkpoint for low-level control. The planner runs at inference time and breaks a final goal such as obtaining an iron pickaxe into subgoals such as collecting wood, placing a crafting table, and crafting tools.

1. **Plan.** DEP sends the target item, current inventory, and nearby objects to an LLM. It parses the response into ordered `mine`, `place`, and `craft` subgoals. H-DEP builds its plan from a knowledge graph of recipes and prerequisites.
2. **Execute.** The shared controller maps mining and placement skills to prompts such as “collect wood” and calls `steve1.set_goal()`. CrafterCLIP and the Steve-1 prior turn the prompt into a goal embedding. Steve-1 uses the game frames and that embedding to select actions. For crafting, the controller checks resources and nearby stations, delegates missing gathering or placement steps to Steve-1, and issues the craft action once ready.
3. **Check progress.** The agent checks inventory and environment state for subgoal completion, skips subgoals that are already satisfied, and detects timeouts. It advances the plan on success and reports failures to the planner. DEP can request a revised plan with the updated inventory.

The code is in `upstream/src/crafterdojo/agent/deps/`. The planners live in `planner.py` and `knowledge_graph.py`, and the shared execution loop is in `controller.py` and `agent.py`. The evaluator in `eval.py` wires the selected planner to Steve-1. In `upstream/config/runner/deps/`, `llm.yaml` defaults to `gpt-oss-120b` on a local OpenAI-compatible endpoint, and `oracle_v2.yaml` selects the staged heuristic planner.

### Performance

The CrafterDojo paper reports these success rates for agents starting with an empty inventory. The budget is 300 steps for each iron tool and 500 for diamond. The three DEP variants and H-DEP use C-Steve-1 as their controller.

| Agent | Iron pickaxe | Iron sword | Diamond |
| --- | ---: | ---: | ---: |
| C-Steve-1 with the final goal only | 0% | 0% | 1% |
| DEP with gpt-oss-120b | 26% | 32% | 5% |
| DEP with Qwen3.5-9B | 37% | 31% | 1% |
| DEP with Qwen3.5-27B | 22% | 41% | 7% |
| H-DEP with the heuristic planner | **44%** | **46%** | **7%** |

Source is the CrafterDojo paper, Table 4 and Appendix I.4.
