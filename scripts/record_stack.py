"""Record or replay a Stack episode."""
from so101.data.teleop_recorder import run_cli
from so101.simulator.stack_env import StackEnv


def main():
    run_cli(StackEnv)


if __name__ == "__main__":
    main()
