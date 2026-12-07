"""The token stream of one game: chat markers, text, image placeholders, and their 3D positions.

The stream is append-only and follows Qwen3.5's chat template with thinking on:

    <|im_start|>system\n{rules}<|im_end|>\n                                   (system prompt)
    <|im_start|>user\n{text}<|vision_start|>{324 x image_pad}<|vision_end|><|im_end|>\n
    <|im_start|>assistant\n<think>\n{generated thinking ... </think>\n\n{"action": ...}<|im_end|>}\n   (one round)
    ...
"""
import io

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer

USER_PREFIX = "<|im_start|>user\n"
USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n"


class Chat:
    def __init__(self, model_dir):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.images = AutoImageProcessor.from_pretrained(model_dir)
        ids = self.tok.convert_tokens_to_ids
        self.im_start, self.im_end = ids("<|im_start|>"), ids("<|im_end|>")
        self.image_pad, self.vision_start, self.vision_end = ids("<|image_pad|>"), ids("<|vision_start|>"), ids("<|vision_end|>")
        self.think_end = ids("</think>")
        self.newline = self.encode("\n")
        self.forced_think_end = self.encode("\n</think>\n\n")
        self.merge = self.images.merge_size

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def system(self, text):
        return self.encode("<|im_start|>system\n" + text.strip() + "<|im_end|>\n")

    def image(self, png):
        """PNG bytes -> (pixel_values [patches, 1536], grid_thw [1, 3])."""
        out = self.images(images=Image.open(io.BytesIO(png)).convert("RGB"), return_tensors="pt")
        return out["pixel_values"], out["image_grid_thw"]

    def user(self, text, png):
        """One user message with its frame, ending in the assistant's generation prompt."""
        pixels, grid = self.image(png)
        n = int(grid.prod()) // self.merge ** 2
        ids = (self.encode(USER_PREFIX + text.lstrip()) + [self.vision_start] + [self.image_pad] * n
               + [self.vision_end] + self.encode(USER_SUFFIX))
        return ids, pixels, grid

    def round_end(self, last_sampled):
        """Tokens that close a reply: the template's newline, plus <|im_end|> if the reply cap stopped the model."""
        return self.newline if last_sampled == self.im_end else [self.im_end] + self.newline


def positions(ids, image_pad, grid_hw, start=0):
    """Qwen3.5 M-RoPE positions for a token stream: (pos [3, N] int64, the next free position).

    Text tokens advance all three components by one. An image's tokens share the time component p and spread over
    height p + row and width p + col; the image advances the position by max(rows, cols). Every image in a stream has
    the same merged grid (`grid_hw` = (rows, cols)), and the stream never starts or ends inside an image.
    """
    ids = torch.as_tensor(ids, dtype=torch.long)
    rows, cols = grid_hw
    is_img = ids == image_pad
    adv = (~is_img).long()
    within = None
    if is_img.any():
        # Index of each image token within its own image (images are contiguous runs of rows*cols tokens).
        run_start = is_img & ~torch.cat([torch.zeros(1, dtype=torch.bool), is_img[:-1]])
        first = torch.where(run_start, torch.arange(len(ids)), torch.zeros_like(ids))
        within = torch.arange(len(ids)) - torch.cummax(first, 0).values
        adv = torch.where(is_img & (within == rows * cols - 1), torch.full_like(adv, max(rows, cols)), adv)
    base = torch.cumsum(adv, 0) - adv + start
    pos = base.expand(3, -1).clone()
    if within is not None:
        pos[1, is_img] += within[is_img] // cols
        pos[2, is_img] += within[is_img] % cols
    return pos, start + int(adv.sum())
