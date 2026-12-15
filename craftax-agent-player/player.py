"""Launch a registered agent in the Craftax player."""
from importlib import import_module
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppo-rnn-goal-shared"))
from player import serve

# Select a registered agent here. Add a module under agents/ for another policy.
AGENT = "v7"
AGENTS = {"v7": "agents.v7"}
PORT = 8769

if __name__ == "__main__":
    agent = import_module(AGENTS[AGENT])
    serve(agent.POLICY, HERE, agent.CHECKPOINTS, version=agent.VERSION, port=PORT)
