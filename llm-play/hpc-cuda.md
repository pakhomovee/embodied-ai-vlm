# CUDA setup on the HPC cluster

Findings from getting Ollama to use the GPUs on the University of Potsdam cluster. The job itself is described in [README.md](README.md) and [run_on_hpc.sh](run_on_hpc.sh).

## Hardware and driver

- GPU partition: `gpu`, with `n-hpc-ga[1-4]` (Tesla V100-PCIE-16GB) and `n-hpc-gz6` (A100-SXM4-40GB).
- NVIDIA driver on these nodes: 535 (CUDA 12.2 runtime).
- Driver updates are an administrator decision, so users cannot change the driver.

## What does not work

- `ollama/ollama:latest` (0.40.22) ships a CUDA 13 build that requires driver 550 or newer. On driver 535 it logs `NVIDIA driver too old` and silently falls back to the CPU. A 300 s request timeout then kills the run.
- Using `--nv` does not fix this. `nvidia-smi` works inside the container, so the GPU is visible; the problem is the library version.

## What works

- `ollama/ollama:0.11.11`, which still ships a CUDA 12 build. It selects `library=cuda variant=v12` on driver 535.
- The image is pulled once to `/work/ullmann4/ollama/ollama-0.11.11.sif` with `apptainer pull`.
- The model store is `/work/ullmann4/ollama/models` (`OLLAMA_MODELS`), which holds `qwen3:8b`.

## Running

- Run the server with `apptainer exec --nv <sif> ollama serve`. It listens on port 11434 by default.
- Run the job with `sbatch run_on_hpc.sh` from a clone in `/work`, not from `$HOME`.
- Set `no_proxy=127.0.0.1,localhost` (and `NO_PROXY`). Otherwise the cluster HTTP proxy intercepts the local API checks, and the job times out waiting for the server.
- Set `APPTAINER_CACHEDIR=/work/ullmann4/.apptainer-cache` and `APPTAINER_TMPDIR=/work/ullmann4/.apptainer-tmp` to keep the home quota free.
- The `underlay of /etc/localtime required more than 50 bind mounts` warning from Apptainer is harmless.

## Verifying the GPU is used

Check `runs/ollama-<jobid>.log` for these lines:

- `inference compute ... library=cuda variant=v12 ... name="Tesla V100-PCIE-16GB"`
- `using device CUDA0 (Tesla V100-PCIE-16GB)`
- `offloaded 37/37 layers to GPU`

If the log says `library=cpu` or `driver too old`, the job is running on the CPU.

Job 1989126 (V100, 0.11.11) showed all three lines. Job 1989118 (0.40.22) showed the driver error.
