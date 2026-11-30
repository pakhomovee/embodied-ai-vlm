# Run the Craftax experiment on your RTX 4090 VM

Use a terminal on the Linux GPU VM. The refreshed Git bundle contains commit `ba2b552`, which supports the RTX 4090. The bundle includes the frozen inputs and five completed GPU returns. The GPU VM needs internet access for Python packages and the pinned Hugging Face model.

## 1. Copy the refreshed bundle to the GPU VM

Run these commands **on the 4090 VM**. Replace `SOURCE_VM` with the SSH alias or login and address you use to access the original project VM. Use a persistent directory with space for the checkout, Python environment, model cache and results.

```bash
mkdir -p ~/craftax-transfer
cd ~/craftax-transfer
scp SOURCE_VM:/root/workspaces/embodied-ai/.runtime/embodied-ai-manual.bundle .
echo '230a8b9e6258d87bc35d9491f3129b5d2ce2ca92434542c7d091dc52868d9fdc  embodied-ai-manual.bundle' | sha256sum -c -
```

If the machines cannot SSH to each other, download the same file from the project VM to your laptop and upload it to `~/craftax-transfer/` on the 4090 VM. Verify the checksum there.

## 2. Clone once, or update the checkout you already have

For a fresh checkout, run:

```bash
cd ~/craftax-transfer
git clone ./embodied-ai-manual.bundle craftax-manual
cd craftax-manual
```

If you already cloned the earlier bundle, use your existing checkout instead. Adjust the first path if you cloned elsewhere.

```bash
cd ~/craftax-transfer/craftax-manual
git fetch ~/craftax-transfer/embodied-ai-manual.bundle refs/heads/main
git merge --ff-only FETCH_HEAD
```

Run `git rev-parse --short=7 HEAD` in the checkout. It should print `ba2b552`.

## 3. Check CUDA and start the experiment on the RTX 4090

Use the VM’s Python environment with CUDA-enabled PyTorch and matching torchvision installed. Run from inside `craftax-manual`:

```bash
set -e
nvidia-smi --query-gpu=name --format=csv,noheader
python -m pip install craftax==1.7.0 transformers==4.57.6 flax==0.12.12 accelerate matplotlib
python -c 'import torch, torchvision; assert torch.cuda.is_available(), "CUDA unavailable"; gpu=torch.cuda.get_device_name(0); print(gpu); assert "RTX 4090" in gpu, "Select the 4090 with CUDA_VISIBLE_DEVICES"'
python -m checkpoint.night.manual --plan
python -u -m checkpoint.night.manual
```

One command runs 36 shards sequentially on the same GPU, then fits and evaluates the revision. Use a persistent terminal session such as tmux if you expect to disconnect from SSH. The plan includes 20 locked evaluation shards, 12 development shards, three schedule comparisons and one timing profile. On completion the runner prints the archive path. The archive retains the existing filename `manual-t4-results.tar.gz`; the ledgers record the actual RTX 4090 device.

If the run stops, return to the same checkout and Python environment and rerun `python -u -m checkpoint.night.manual`. It reuses completed shards and saved episodes. Run one copy at a time.

## 4. Bring the result back to the VM

Copy **`craftax-manual/manual-t4-results.tar.gz`** back. This archive contains the raw episodes, timing profiles, GPU ledgers, revision weights and decision, and matched CPU controls.

From the checkout on the 4090 VM:

```bash
scp manual-t4-results.tar.gz SOURCE_VM:/root/workspaces/embodied-ai/
```

If you transferred through your laptop in step 1, use the reverse route for the results.

## 5. Rebuild the report on the VM

Run on the **original project VM**, where the updated report code is already installed:

```bash
set -e
cd /root/workspaces/embodied-ai
gzip -t manual-t4-results.tar.gz
tar -xzf manual-t4-results.tar.gz
.venv/bin/python -m checkpoint.night.analysis
.venv/bin/python -m checkpoint.night.replays
.venv/bin/python -m checkpoint.night.report
```

Open `/root/workspaces/embodied-ai/checkpoint/night/REPORT.md` for the results. The episode index is `checkpoint/night/tables/episodes.csv`.

## Optional separate task — public PPO baseline

If you also want to complete the public PPO comparison, fetch its weights on the internet-connected machine. From the parent of `craftax-manual`, run:

```bash
set -e
cd craftax-manual
python -m checkpoint.night.public
tar -czf public-ppo-weights.tar.gz .runtime/night-public
```

Return `public-ppo-weights.tar.gz` to the same VM directory as the T4 archive. On the VM, run the commands below, then repeat the three Python report-building commands in step 5.

```bash
set -e
cd /root/workspaces/embodied-ai
tar -xzf public-ppo-weights.tar.gz
.runtime/night-env/bin/python -m checkpoint.night.public --native
.runtime/night-env/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split dev --methods PPO
.runtime/night-env/bin/python -m checkpoint.night.runner --out checkpoint/night/results --split locked --methods PPO
```

## Updating the existing RTX 4090 checkout after the fcntl error

For a checkout already at `d9c060a`, copy only the small update bundle from the original VM. On the 4090 VM, use your original project VM’s SSH login for `SOURCE_VM`:

```bash
cd /root/autodl-tmp/craftax-transfer/craftax-manual
scp SOURCE_VM:/root/instructions/craftax-4090-fix.bundle ../
git fetch ../craftax-4090-fix.bundle refs/heads/main
git merge --ff-only FETCH_HEAD
/root/miniconda3/bin/python -u -m checkpoint.night.manual
```
