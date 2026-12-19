"""2. POINT OPERATIONS  (Lab 03)

A point operation changes every pixel using only its OWN value:  y = f(x).
All functions work on gray or RGB uint8 images (each channel is treated separately).
"""
from __future__ import annotations

import numpy as np

from ._common import to_uint8


def _wide(image: np.ndarray) -> np.ndarray:
    """Cast to int32 first so that  200 + 100  does not wrap around to 44."""
    return image.astype(np.int32)


def addition(image: np.ndarray, c: float) -> np.ndarray:
    """y = x + C   (clipped to 255) -> brighter.   Lab: min(pixel + C, 255)."""
    return to_uint8(_wide(image) + c)


def subtraction(image: np.ndarray, c: float) -> np.ndarray:
    """y = x - C   (clipped to 0) -> darker.       Lab: max(pixel - C, 0)."""
    return to_uint8(_wide(image) - c)


def multiplication(image: np.ndarray, c: float) -> np.ndarray:
    """y = x * C   (clipped to 255) -> brighter / more contrast."""
    if c < 0:
        raise ValueError("The multiplication constant must not be negative.")
    return to_uint8(_wide(image) * c)


def division(image: np.ndarray, c: float) -> np.ndarray:
    """y = x / C   -> darker.  Lab: int(pixel / C).  C = 0 is rejected."""
    if c == 0:
        raise ValueError("Division by zero is not allowed.\nChoose a constant C greater than 0.")
    if c < 0:
        raise ValueError("The division constant must be greater than 0.")
    return to_uint8(_wide(image) / c)          # to_uint8 truncates -> int()


def complement(image: np.ndarray) -> np.ndarray:
    """y = 255 - x  -> photographic negative."""
    return to_uint8(255 - _wide(image))


def brightness(image: np.ndarray, delta: int) -> np.ndarray:
    """Brightness adjustment = add a signed offset:  y = x + delta  (clipped to 0..255).

    delta > 0 brightens (addition), delta < 0 darkens (subtraction) - the two
    operations of Lab 03 section 1.1 combined into one slider.
    """
    return to_uint8(_wide(image) + int(delta))
