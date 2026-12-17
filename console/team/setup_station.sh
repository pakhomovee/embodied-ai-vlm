#!/usr/bin/env bash
# Install the five team policies in a dedicated checkout on the Linux CUDA station.
set -euo pipefail

branch=codex/ta-station-policies
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
if [[ $(git branch --show-current) != "$branch" ]]; then
    echo "Use a checkout of $branch. See console/team/STATION_WALKTHROUGH.md." >&2
    exit 1
fi
git pull --ff-only origin "$branch"
if [[ $(uname -s) != Linux ]]; then
    echo "The full physical station setup requires Linux with NVIDIA CUDA." >&2
    exit 1
fi

venv="$root/runs/station-venv"
if [[ ! -x "$venv/bin/python" ]]; then
    "${STATION_PYTHON:-python3.12}" -m venv "$venv"
fi
py="$venv/bin/python"
"$py" -c 'import sys, tkinter; assert sys.version_info[:2] == (3,12), "Use Python 3.12 with Tk"'
# Use a single compatible stack for LeRobot and inference. The upstream π0.5
# training environment pins newer NumPy/OpenCV than the TA console supports.
"$py" -m pip install -e . -r guidance/track1_robot_console/requirements.txt \
    'lerobot[feetech,kinematics]==0.7.0' 'torch==2.9.0' 'torchvision==0.24.0' \
    'huggingface_hub' 'safetensors>=0.4.3,<1' 'sentencepiece>=0.2,<0.3' \
    'scipy>=1.13,<2' 'greenlet>=3,<4'
"$py" -c 'import cv2, tkinter, torch, torchvision, scipy, greenlet, sapien, scservo_sdk, placo; from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig; assert torch.cuda.is_available(), "CUDA unavailable in station-venv"; print("CUDA device:", torch.cuda.get_device_name(0))'
"$py" console/team/prepare_mt82.py

release="$root/runs/pi05-keyframes"
"$py" - "$release" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download("StanleyYang/so101-pi05-lora-keyframes",
                  revision="af94611ec10758d24e3b5c120500b71e7043bb86", local_dir=sys.argv[1])
PY
(
    cd "$release"
    sha256sum -c SHA256SUMS
    if [[ -z "${PI05_BASE:-}" ]]; then
        "$py" - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("lerobot/pi05_base", "model.safetensors",
                revision="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0", local_dir="runs/pi05/base")
PY
        # The release verifies the base weights and fetches its SentencePiece tokenizer.
        bash scripts/pi05/download.sh
    else
        "$py" -c 'from pathlib import Path; import os; from scripts.pi05.model import verify_base; verify_base(Path(os.environ["PI05_BASE"]))'
    fi
)
# Load the actual weights without opening cameras, serial ports or the GUI.
PYTHONPATH="$root:$root/src:$root/guidance/track1_robot_console/scripts" PI05_RELEASE="$release" "$py" - <<'PY'
import os
from console.team import jonas_policy, lift, luca, mt82, pi05
from console.team.dummy_eval import DummyPolicyConfig
from scripts.lift_reset_path import jaws

jaws()
mt82.load()
policy = pi05.DummyPolicy(DummyPolicyConfig(), use_station_profile=False)
from scripts.pi05.keyframes.policy import adapter, backbone, directional_inputs
from pathlib import Path
release = Path(os.environ["PI05_RELEASE"])
real = release / "runs/pi05"
base = Path(os.environ.get("PI05_BASE", real / "base"))
backbone(base)
for task in ("lift", "stack", "sort"):
    model, stats = adapter(base, policy.policy.models, real, task)
    directional_inputs(policy.policy.models / task / "best.safetensors")
    del model
    adapter.cache_clear()
print("Loaded round 82, π0.5 base and three task adapters.")
PY
if [[ ! -e runs/station.toml ]]; then
    sed 's/^policy = "stanley"$/policy = "pi05"/' console/team/policy.toml > runs/station.toml
fi
echo "Setup complete. Follow console/team/STATION_WALKTHROUGH.md from step 1."
