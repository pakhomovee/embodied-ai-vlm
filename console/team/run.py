"""List team policies or open the TA console with a calibrated policy."""
import argparse
import os
from pathlib import Path
import sys
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONSOLE = ROOT / "guidance/track1_robot_console/scripts/robot_console.py"
POLICIES = {
    "lift": ("Home CPU trajectory", "Lift, Stack"),
    "luca": ("Luca scripted RGB controller", "Lift, Stack, Sort"),
    "jonas_manual": ("Jonas manual calibration panel", "Lift = right, Sort = left"),
    "jonas": ("Jonas CPU wrist-refined controller", "Lift, Stack, Sort"),
    "stanley": ("Stanley MT-06 round 82 ensemble", "Lift, Stack, Sort"),
    "pi05": ("Stanley π0.5 LoRA motor keyframes (CUDA)", "Lift, Stack, Sort"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--config", type=Path, default=Path(os.environ.get("SO101_TEAM_CONFIG", HERE / "policy.toml")))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--alignment", type=Path, default=os.getenv("SO101_ALIGNMENT"))
    parser.add_argument("--console", type=Path, default=CONSOLE)
    argv = sys.argv[1:]
    if argv and argv[0] in POLICIES:
        argv = ["--policy", *argv]
    args, console_args = parser.parse_known_args(argv)
    if args.list:
        for key, (label, tasks) in POLICIES.items():
            print(f"{key:8} {label:45} {tasks}")
        return
    config = args.config.expanduser().resolve()
    with config.open("rb") as stream:
        settings = tomllib.load(stream)
    name = args.policy or settings["policy"]
    native_pi = name == "pi05" and settings["pi05"].get("use_station_profile", True) is False
    if not args.alignment and settings.get("alignment"):
        args.alignment = config.parent / Path(settings["alignment"]).expanduser()
    if not native_pi and (not args.alignment or not args.alignment.expanduser().is_file()):
        parser.error("Pass --alignment with the exported station or task NPZ.")
    if "--normalized" in console_args:
        parser.error("Team launcher uses degree-mode callbacks.")
    env = os.environ.copy()
    paths = [str(ROOT), str(ROOT / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if args.alignment and not native_pi:
        env["SO101_ALIGNMENT"] = str(args.alignment.expanduser().resolve())
    env.pop("SO101_SCAN", None)
    env["SO101_TEAM_CONFIG"] = str(config)
    if args.policy:
        env["SO101_TEAM_POLICY"] = args.policy
    else:
        env.pop("SO101_TEAM_POLICY", None)
    command = [sys.executable, str(args.console.resolve()), str(HERE / "dummy_eval.py"),
               "--no-normalized", *console_args]
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
