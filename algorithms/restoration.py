"""6. IMAGE RESTORATION  (Lab 08)

Salt & pepper noise generation and removal (median filter) + SNR measurement.
"""
from __future__ import annotations

import numpy as np

from .neighborhood import median_filter


def add_salt_pepper(image: np.ndarray, ratio: float = 0.2, rng=None) -> np.ndarray:
    """Damage the image with salt (255) and pepper (0) pixels - exactly as in the lab.

        num = int(ratio * total_pixels)
        salt   : num random positions -> 255
        pepper : num random positions -> 0

    Positions are drawn with np.random.randint, so a few may repeat (like the lab);
    pepper is applied after salt.  For RGB images the whole pixel (all 3 channels)
    becomes white / black.
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("The noise ratio must be between 0 and 1.")
    rng = np.random.default_rng() if rng is None else rng
    noisy = image.copy()
    h, w = image.shape[:2]
    total = h * w
    num = int(ratio * total)
    flat = noisy.reshape(total, -1) if image.ndim == 3 else noisy.reshape(total, 1)
    flat[rng.integers(0, total, num)] = 255     # salt
    flat[rng.integers(0, total, num)] = 0       # pepper
    return noisy


def remove_salt_pepper(image: np.ndarray, size: int = 3, border: str = "zero") -> np.ndarray:
    """Restore the image with a median filter (extremely effective on 0s and 255s)."""
    return median_filter(image, size, border)


def snr(original: np.ndarray, restored: np.ndarray) -> float:
    """SNR = 10 * log10( sum(I^2) / sum((I - K)^2) )  - higher means closer to the original."""
    if original.shape != restored.shape:
        raise ValueError("SNR needs two images of the same size.")
    i = original.astype(np.float64)
    k = restored.astype(np.float64)
    num = np.sum(i * i)
    den = np.sum((i - k) ** 2)
    if den == 0:
        return float("inf")           # identical images
    if num == 0:
        return float("-inf")
    return float(10 * np.log10(num / den))
