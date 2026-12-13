from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppo-rnn-goal-shared"))

from policies.residual import GoalPolicy
from training import run_experiment

ROUNDS = 141

if __name__ == "__main__":
    run_experiment(HERE, GoalPolicy, ROUNDS)
