"""Record or replay a Lift episode."""
from so101.data.teleop_recorder import run_cli, reference_actions
from so101.simulator.lift_env import LiftEnv


def main():
    run_cli(LiftEnv)


if __name__ == "__main__":
    main()
