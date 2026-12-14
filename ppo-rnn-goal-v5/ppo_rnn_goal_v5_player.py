"""Launch the local PPO-RNN v5 gameplay player."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ppo-rnn-goal-shared"))

from policies.residual import GoalPolicy
from player import serve

RUN = HERE / "results/1993589"
CHECKPOINTS = (RUN / "best.msgpack", HERE / "artifacts/best.msgpack", RUN / "latest.msgpack")

if __name__ == "__main__":
    serve(GoalPolicy, HERE, CHECKPOINTS, version=5, port=8770)
