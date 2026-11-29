"""Reset diagnostics and pixel-derived wood counts for the wooden-tool checkpoint."""

import numpy as np
from PIL import Image


def wood_tile(image):
    return image.crop((35, 49, 42, 56))


def augmented(image):
    canvas = Image.new("RGB", (63, 91))
    canvas.paste(image)
    canvas.paste(wood_tile(image).resize((28, 28), Image.Resampling.NEAREST), (17, 63))
    return canvas


def read_count(image, templates):
    tile = np.asarray(wood_tile(image), np.float32)
    distances = np.mean((templates - tile) ** 2, axis=(1, 2, 3))
    return int(distances.argmin())


def audit():
    import jax
    from transformers import AutoProcessor
    from craftax.craftax_env import make_craftax_env_from_name
    from .bc import ROOT
    from .paired_decision import with_wood
    from .tasks import image_of

    proc = AutoProcessor.from_pretrained(".runtime/smol")
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    _, state = env.reset(jax.random.key(2000), env.default_params)
    render = jax.jit(env.get_obs)
    templates = np.stack(
        [
            np.asarray(wood_tile(image_of(render(with_wood(state, i)))))
            for i in range(10)
        ]
    )
    np.save(ROOT / "metrics/wood-templates.npy", templates)
    path = ROOT / "metrics/perception-inputs"
    for i, fn in enumerate(("032.png", "040.png")):
        frame = Image.open(path / fn)
        for mode, image in [("screen", frame), ("crop", augmented(frame))]:
            batch = proc.image_processor([image], return_tensors="np")
            # The final view is the global image. Exclude processor padding.
            views = batch["pixel_values"][0]
            mask = batch["pixel_attention_mask"][0, -1]
            y, x = np.where(mask)
            pixels = (
                np.clip((views[-1].transpose(1, 2, 0) * 0.5 + 0.5) * 255, 0, 255)
                .round()
                .astype(np.uint8)
            )
            Image.fromarray(pixels).crop(
                (x.min(), y.min(), x.max() + 1, y.max() + 1)
            ).save(ROOT / f"metrics/wood-{mode}-{i}.png")
            print(
                fn, mode, views.shape, read_count(frame, templates.astype(np.float32))
            )


if __name__ == "__main__":
    audit()
