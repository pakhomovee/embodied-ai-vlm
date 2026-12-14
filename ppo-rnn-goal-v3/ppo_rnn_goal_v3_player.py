"""Launch the local PPO-RNN v3 gameplay player."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ppo-rnn-goal-shared"))

from policy import GoalPolicy
from player import serve

CHECKPOINTS = (HERE / "artifacts/1993546/best.msgpack", HERE / "artifacts/best.msgpack")

if __name__ == "__main__":
    serve(GoalPolicy, HERE, CHECKPOINTS, version=3, port=8768)
