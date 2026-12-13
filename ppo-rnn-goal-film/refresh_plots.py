"""Fetch current HPC metrics and refresh both comparison plots."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

DIRECTORY = Path(__file__).resolve().parent
REMOTE = (
    "ullmann4@login1.hpc.uni-potsdam.de:"
    "/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film/runs/1993528/metrics.json"
)
METRICS = DIRECTORY / "metrics-1993528-so-far.json"

with tempfile.NamedTemporaryFile(dir=DIRECTORY, suffix=".json", delete=False) as file:
    temporary = Path(file.name)
try:
    subprocess.run(["scp", "-o", "BatchMode=yes", REMOTE, str(temporary)], check=True)
    temporary.replace(METRICS)
finally:
    temporary.unlink(missing_ok=True)

env = dict(os.environ, MPLBACKEND="Agg")
for script in ("plot_comparison.py", "plot_loss_comparison.py"):
    subprocess.run([sys.executable, str(DIRECTORY / script)], check=True, env=env)
print(f"Updated plots in {DIRECTORY}")
