# InternVL3 8B on Apple Silicon

Run image prompts with the [4-bit MLX checkpoint](https://huggingface.co/mlx-community/InternVL3-8B-MLX-4bit).
The 4.9 GB checkpoint includes the BF16 vision encoder and 4-bit language-model weights.

```sh
(cd internvl3-mac && uv sync --locked)
(cd internvl3-mac && uv run hf download mlx-community/InternVL3-8B-MLX-4bit \
  --revision b770bfb7da4c9fd85fd47d878d0d64d6c5c5a2c3 --local-dir models)
(cd internvl3-mac && uv run run.py)
(cd internvl3-mac && uv run run.py --image /path/to/frame.png --prompt "Describe this frame.")
```

The smoke test asks for the color of a generated circle (expected answer: blue).
Both commands report peak MLX memory.

On an M1 Pro with 16 GiB of unified memory, the smoke test returned `Blue`
using 5.17 GiB peak MLX memory and took 10.33 seconds including model load.

## Gameplay window

Run `(cd internvl3-mac && uv run window.py)` from the repository root. Use the slider to select a frame,
then type a question and press Enter. The 24 images in `sample_images/` cover
the first 12 seconds of the local CrafterDojo Craftax-Classic VPT episode.

## Conclusion 

This model does not understand the images at all. 
