"""7. MORPHOLOGICAL OPERATIONS  (Lab 08)

Dilation, erosion, opening and closing with a square structuring element (SE) of ones
(lab: np.ones((5, 5))).  Works on grayscale images (max / min over the SE window) and
therefore also on binary images (0 / 255).

    dilation(A, B) : each pixel = MAX of the window  -> bright regions grow
    erosion (A, B) : each pixel = MIN of the window  -> bright regions shrink
    opening        : dilation(erosion(A))  -> removes small bright specks
    closing        : erosion(dilation(A))  -> fills small dark holes
"""
from __future__ import annotations

import numpy as np

from ._common import check_odd_size, pad_image


def structuring_element(size: int = 5) -> np.ndarray:
    """Square structuring element made of ones."""
    size = check_odd_size(size)
    return np.ones((size, size), dtype=np.uint8)


def _slide(gray: np.ndarray, se: np.ndarray, combine, pad_value: int) -> np.ndarray:
    """Combine (max/min) the pixels under every '1' of the SE for each position."""
    if gray.ndim != 2:
        raise ValueError("Morphology works on a single-channel (grayscale / binary) image.")
    h, w = gray.shape
    k = se.shape[0]
    pad = k // 2
    # outside the image: 0 for dilation (never wins a max), 255 for erosion (never wins a min)
    padded = pad_image(gray, pad, "zero", pad_value)
    out = None
    for u in range(k):
        for v in range(k):
            if not se[u, v]:
                continue
            view = padded[u:u + h, v:v + w]
            out = view.copy() if out is None else combine(out, view, out=out)
    return out


def dilation(gray, se):
    return _slide(gray, se, np.maximum, 0)


def erosion(gray, se):
    return _slide(gray, se, np.minimum, 255)


def opening(gray, se):
    return dilation(erosion(gray, se), se)


def closing(gray, se):
    return erosion(dilation(gray, se), se)
