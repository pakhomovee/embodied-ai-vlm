# SO-101 Track 1

From the repository root, start the desktop launcher with:

```sh
uv run --locked python app.py
```

This requires uv, Python 3.12 with Tk support, and a Vulkan driver. On macOS, install MoltenVK with `brew install molten-vk`.

Edit `arm_speed_multiplier` in [configs/motion.json](configs/motion.json) to set the commanded arm speed for both the simulator and the real robot. Use `1.0` for the original speed or `1.5` for 50% faster commands. Start a new run after editing.
