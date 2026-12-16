"""Compose versioned repository settings without changing the working directory."""
from pathlib import Path

from hydra import compose, initialize_config_dir


CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def compose_run(name, overrides=()):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        return compose(config_name=name, overrides=list(overrides))
