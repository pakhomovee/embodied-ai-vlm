"""Configuration for the goal-conditioned PPO-RNN v7 agent."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ppo-rnn-goal-v7"))
from direct_film import GoalPolicy

POLICY = GoalPolicy
CHECKPOINTS = (ROOT / "craftax-agent-player/checkpoints/v7-round-260.msgpack",)
VERSION = 7
