# Training

The trainer package is reserved for fitting policies. The implemented compute selector reads [compute.yaml](../../configs/compute.yaml). Training entry point, optimizer and model settings are pending.

| Hydra key | Meaning |
|---|---|
| `priority` | Ordered PyTorch devices to try. The supported names are cuda, mps and cpu. A dependency-light environment without torch returns cpu. |
