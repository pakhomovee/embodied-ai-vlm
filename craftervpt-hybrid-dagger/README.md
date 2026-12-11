# Craftax hybrid encoder and DAgger

This experiment distills CrafterVPT Tiny into a spatial CNN and scalar encoder, while fine-tuning Tiny's Transformer-XL and action head. It accumulates teacher-labelled student rollouts in a replay buffer and trains using action-distribution KL.

The experiment uses its own Python 3.12 uv environment. On the local machine, its packages were copied from the existing CrafterDojo environment because PyPI was unavailable. Run `uv sync` with network access to set up dependencies. Run `uv run train.py` to train with the hardcoded settings. Training requires the teacher-forced and student-rollout datasets from `../craftervpt-state-adapter/artifacts` and Tiny weights from the existing CrafterDojo setup.

Training and evaluation are in progress.
