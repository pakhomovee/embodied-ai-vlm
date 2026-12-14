"""Launch the local PPO-RNN v4 gameplay player."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ppo-rnn-goal-shared"))

from policies.film import GoalPolicy
from player import serve

CHECKPOINTS = (HERE / "results/1993588/best.msgpack", HERE / "artifacts/best.msgpack")

if __name__ == "__main__":
    serve(GoalPolicy, HERE, CHECKPOINTS, version=4, port=8769)
