"""One TA submission. Read the selected TOML file at each episode reset."""
from dataclasses import dataclass
from importlib import import_module
import os
from pathlib import Path
import sys
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

MODULES = {"lift": "lift", "luca": "luca", "pi05": "pi05"}


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"
    alignment: str | None = None


def DummyPolicy(config):
    path = Path(os.environ.get("SO101_TEAM_CONFIG", HERE / "policy.toml")).expanduser()
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    name = os.environ.get("SO101_TEAM_POLICY") or settings["policy"]
    alignment = settings.get("alignment")
    config.alignment = os.getenv("SO101_ALIGNMENT") or (
        str((path.parent / Path(alignment).expanduser()).resolve()) if alignment else None
    )
    if name == "stanley":
        from console.team.mt82 import Policy
        options = settings["mt"]
        if options["joint_offsets"] not in ("calibrated", "none"):
            raise ValueError("Unknown MT joint_offsets value")
        return Policy(config, options)
    if name in ("jonas", "jonas_manual"):
        file = settings.get("jonas", {}).get("manual_profile")
        manual = (path.parent / Path(file).expanduser()).resolve() if file else None
        if name == "jonas_manual":
            from console.team.jonas_manual import ManualPolicy
            return ManualPolicy(config, manual)
        from console.team.jonas_policy import DummyPolicy as JonasPolicy
        return JonasPolicy(config, manual_profile=manual)
    if name not in MODULES:
        raise ValueError(f"Unknown team policy {name!r}")
    module = import_module("console.team." + MODULES[name])
    if name == "pi05":
        offsets = settings["pi05"]["joint_offsets"]
        if offsets not in ("calibrated", "none"):
            raise ValueError("Unknown pi05 joint_offsets value")
        return module.DummyPolicy(config, joint_offsets=offsets,
                                  use_station_profile=settings["pi05"].get("use_station_profile", True))
    return module.DummyPolicy(config)
