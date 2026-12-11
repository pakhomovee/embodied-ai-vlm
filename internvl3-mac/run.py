"""Run InternVL3 with a local image or a reproducible smoke-test image."""

import argparse
from pathlib import Path

import mlx.core as mx
from PIL import Image, ImageDraw
from mlx_vlm import generate, load

MODEL_DIR = Path(__file__).resolve().parent / "models"


def ask_image(model, processor, image, question, max_tokens=64, *, context=None):
    messages = [{"role": "user", "content": f"<image>\n{question}"}]
    if context:
        messages.insert(0, {"role": "system", "content": context})
    prompt = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return generate(
        model,
        processor,
        prompt,
        image=[image],
        max_tokens=max_tokens,
        temperature=0.0,
    ).text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Local image to analyze")
    parser.add_argument("--prompt", help="Question about the image")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    if args.image is None:
        image = Image.new("RGB", (448, 448), "white")
        ImageDraw.Draw(image).ellipse((80, 80, 368, 368), fill="blue")
        default_prompt = "What color is the circle? Answer in one word."
    else:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
        default_prompt = "Describe this image."

    model, processor = load(MODEL_DIR, trust_remote_code=False)
    question = args.prompt if args.prompt is not None else default_prompt
    print(ask_image(model, processor, image, question, args.max_tokens))
    print(f"MLX peak memory = {mx.get_peak_memory() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
