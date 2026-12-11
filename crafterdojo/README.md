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
