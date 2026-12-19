"""3. HISTOGRAM PROCESSING  (Lab 04 + Lab 05)

Histogram computation, image blending, weighted blending, histogram stretching.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ._common import to_uint8
from .image_basics import to_gray


# --------------------------------------------------------------- histogram (Lab 04)
def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """Number of pixels at every grey level 0..255  (lab: histogram[intensity] += 1)."""
    if gray.ndim != 2:
        raise ValueError("compute_histogram expects a 2-D image.")
    return np.bincount(gray.ravel(), minlength=256).astype(np.int64)


def channel_histograms(image: np.ndarray):
    """Gray image -> {'Gray': hist};  RGB -> {'R': .., 'G': .., 'B': ..}."""
    if image.ndim == 2:
        return {"Gray": compute_histogram(image)}
    return {name: compute_histogram(image[:, :, c]) for c, name in enumerate("RGB")}


# ----------------------------------------------------------------- blending (Lab 04)
def match_second_image(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Resize img2 to the size of img1 (lab: skimage resize) and give it the same
    number of channels, so that the two can be combined pixel by pixel."""
    if img1.ndim == 2 and img2.ndim == 3:
        img2 = to_gray(img2)
    elif img1.ndim == 3 and img2.ndim == 2:
        img2 = np.stack([img2] * 3, axis=2)
    h, w = img1.shape[:2]
    if img2.shape[:2] != (h, w):
        img2 = np.array(Image.fromarray(img2).resize((w, h), Image.BILINEAR), dtype=np.uint8)
    return img2


def blend(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Image addition:  out = min(img1 + img2, 255)."""
    img2 = match_second_image(img1, img2)
    return to_uint8(img1.astype(np.int32) + img2.astype(np.int32))


def weighted_blend(img1: np.ndarray, img2: np.ndarray, w1: float, w2: float) -> np.ndarray:
    """Control each image's influence:  out = min(w1*img1 + w2*img2, 255)  (lab: 0.6 / 0.4)."""
    if w1 < 0 or w2 < 0:
        raise ValueError("Blending weights must not be negative.")
    img2 = match_second_image(img1, img2)
    return to_uint8(w1 * img1.astype(np.float64) + w2 * img2.astype(np.float64))


# ------------------------------------------------------------ stretching (Lab 05)
def histogram_stretch(image: np.ndarray):
    """Contrast stretching:   new = (p - I_min) * 255 / (I_max - I_min).

    Returns (stretched_image, I_min, I_max).
    For an RGB image I_min / I_max are taken over ALL channels so the colours keep
    their balance.  A flat image (I_max == I_min) cannot be stretched (division by
    zero) and is returned unchanged.
    """
    i_min, i_max = int(image.min()), int(image.max())
    if i_max == i_min:
        return image.copy(), i_min, i_max
    wide = image.astype(np.int32)
    stretched = (wide - i_min) * 255 // (i_max - i_min)      # int(...) like the lab
    return to_uint8(stretched), i_min, i_max
