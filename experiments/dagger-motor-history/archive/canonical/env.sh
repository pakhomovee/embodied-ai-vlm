# Source while in the dagger3 directory.
export RUN_CODE="$PWD"
export RUN_DATA="$STORAGE/so101-dagger3-capped-expert-r9"
export D1_PY="$HOME/embodied-ai-vlm/.venv/bin/python"
export R82="$HOME/embodied-ai-vlm/runs/overnight-20261217/train/checkpoints/round-82.pt"
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SO101_CONSOLE=1 SO101_CPU_MESH="$PWD/mesh" SO101_FORK_REPLAY=1
export SO101_ROBUST_EXPERT=1 SO101_HIGH_CLEARANCE=1 SO101_UNWEDGE=1
export SO101_GROUP_CAPTURE=1 SO101_RENDER_TIMEOUT=60 SO101_HEAVY_REPLAY=1
# Keep training and both rendering entry points disabled while the GPU is reserved.
if [[ -e "$RUN_DATA/STOP" || ! -d "$RUN_DATA" ]]; then
    export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/dev/null VK_DRIVER_FILES=/dev/null
    unset SO101_RENDER_DEVICE
else
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
    export CUDA_VISIBLE_DEVICES=0 SO101_RENDER_DEVICE=cuda:0
fi

require_run_enabled() {
    if [[ -e "$RUN_DATA/STOP" || ! -d "$RUN_DATA" || -z "$CUDA_VISIBLE_DEVICES" ]]; then
        echo "GPU work is on hold. No simulation or training started." >&2
        exit 75
    fi
}
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Preserve the concurrency of the parent run.
export STREAMS=6 WORKERS=5
