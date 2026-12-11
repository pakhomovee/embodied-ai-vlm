# SO-101 manipulation

Start with the [project wiki](wiki/README.md) for the simulation specification, proposed architecture, and course references.

For interactive quality review, open the [path-traced Lift viewer](wiki/simulation/interactive-review.md).

## Simulation smoke test

On macOS, install MoltenVK with Homebrew and point the Vulkan loader at its driver manifest for the current shell:

```sh
brew install molten-vk
export VK_ICD_FILENAMES="$(brew --prefix)/etc/vulkan/icd.d/MoltenVK_icd.json"
```

From the repository root, run the tests:

```sh
uv run --locked python -m unittest discover -s tests -v
```

`uv` sets up the Python 3.12 environment from `uv.lock`. The test loads the bundled SO-101 model, steps physics, and captures a 640 × 480 wrist-camera frame using SAPIEN's offscreen renderer.
