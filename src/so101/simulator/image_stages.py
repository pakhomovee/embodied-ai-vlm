"""One acquisition with explicit RGB boundaries for offline camera diagnostics."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageStages:
    raw_camera: dict[str, np.ndarray]
    console_image: dict[str, np.ndarray]
    policy_input: dict[str, np.ndarray]


def image_stages(
    images: dict[str, np.ndarray],
    *,
    prepare_bgr: Callable | None = None,
    task: str | None = None,
    policy_size: tuple[int, int] = (192, 144),
    adapter: Callable | None = None,
) -> ImageStages:
    """Raw means native sensor RGB before console processing. Size is (width, height).

    prepare_bgr follows Controller.prepare_frame(role, frame, task_name).
    The default policy adapter is area-resized CHW uint8, before normalization.
    A custom adapter receives a copy of the complete RGB dictionary.
    """
    raw = {}
    console = {}
    for role, rgb in images.items():
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid native RGB for {role}")
        raw[role] = rgb.copy()
        if prepare_bgr is None:
            console[role] = rgb.copy()
        else:
            bgr = prepare_bgr(role, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), task)
            if bgr.shape != rgb.shape or bgr.dtype != np.uint8:
                raise ValueError(f"Invalid console frame for {role}")
            console[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if adapter is None:
        policy = {
            k: cv2.resize(v, policy_size, interpolation=cv2.INTER_AREA)
            .transpose(2, 0, 1)
            .copy()
            for k, v in console.items()
        }
    else:
        policy = adapter({k: v.copy() for k, v in console.items()})
    return ImageStages(raw, console, policy)
