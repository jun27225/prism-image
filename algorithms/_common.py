"""Shared helpers for the algorithm modules (no GUI code in here).

Conventions used everywhere in PRISM (same as the lab sessions):
    * Images are NumPy arrays of dtype uint8 with values 0..255.
    * Grayscale / binary images are 2-D  (H, W).  Binary images store 0 and 255.
    * RGB images are 3-D (H, W, 3).
    * Arithmetic is always done in a WIDER type (int32 / float64) and then
      clipped back to 0..255 -> no uint8 wrap-around ("overflow").
"""
from __future__ import annotations

import numpy as np

BORDERS = ("zero", "replicate", "none")


def to_uint8(values: np.ndarray) -> np.ndarray:
    """Clip to [0, 255] and convert to uint8 (truncation, like int() in the labs)."""
    return np.clip(values, 0, 255).astype(np.uint8)


def per_channel(func, image: np.ndarray, *args, **kwargs) -> np.ndarray:
    """Apply a 2-D function to a gray image, or to each channel of an RGB image."""
    if image.ndim == 2:
        return func(image, *args, **kwargs)
    channels = [func(image[:, :, c], *args, **kwargs) for c in range(image.shape[2])]
    return np.stack(channels, axis=2)


def check_odd_size(size: int, minimum: int = 3) -> int:
    size = int(size)
    if size < minimum or size % 2 == 0:
        raise ValueError(f"Window size must be an odd number >= {minimum} (got {size}).")
    return size


def pad_image(gray: np.ndarray, pad: int, border: str = "zero", value: int = 0) -> np.ndarray:
    """Pad a 2-D image by `pad` pixels on each side.

    border = "zero"      -> constant padding (the lab's zero padding; `value` is the constant)
    border = "replicate" -> copy the nearest edge pixel
    border = "none"      -> no padding (output of the filter becomes smaller)
    """
    if border not in BORDERS:
        raise ValueError(f"Unknown border mode '{border}'.")
    if border == "none":
        return gray
    if border == "replicate":
        return np.pad(gray, pad, mode="edge")
    return np.pad(gray, pad, mode="constant", constant_values=value)


def window_views(gray: np.ndarray, size: int, border: str = "zero", value: int = 0):
    """Return a list of size*size shifted views; element k holds, for every output
    pixel, the k-th neighbour of its size x size window.

    This is the vectorised equivalent of the lab's  `neighbor = [img[i-1,j-1], ...]`.
    """
    size = check_odd_size(size)
    pad = size // 2
    h, w = gray.shape
    if border == "none":
        if h < size or w < size:
            raise ValueError(f"Image ({w}x{h}) is smaller than the {size}x{size} window.")
        src, out_h, out_w = gray, h - 2 * pad, w - 2 * pad
    else:
        src, out_h, out_w = pad_image(gray, pad, border, value), h, w
    return [src[u:u + out_h, v:v + out_w] for u in range(size) for v in range(size)]
