"""Record or replay a dual-arm Sort episode."""
from so101.data.teleop_recorder import run_cli
from so101.simulator.sort_env import SortEnv


if __name__ == "__main__":
    run_cli(SortEnv)
