"""4. NEIGHBOURHOOD OPERATIONS  (Lab 07)

Mean, median, minimum and maximum filters.  Every output pixel is computed from the
size x size window around it (the lab uses 3 x 3).

Border handling (lab: `zero_padding` argument)
    "zero"      : zero padding            -> output has the SAME size as the input
    "replicate" : repeat the edge pixels  -> output has the same size
    "none"      : no padding              -> output is (size-1) pixels smaller
"""
from __future__ import annotations

import numpy as np

from ._common import per_channel, window_views


def _mean(gray, size, border):
    views = window_views(gray, size, border)
    total = np.zeros(views[0].shape, dtype=np.int64)
    for v in views:                       # sum of the neighbourhood (wide type!)
        total += v
    return (total // (size * size)).astype(np.uint8)      # lab: sum(...) // 9


def _median(gray, size, border):
    views = window_views(gray, size, border)
    out = np.empty(views[0].shape, dtype=np.uint8)
    mid = (size * size) // 2              # lab: neighbor.sort(); neighbor[4]
    step = 128                            # process in row blocks to save memory
    for r in range(0, out.shape[0], step):
        block = np.stack([v[r:r + step] for v in views], axis=0)
        block.sort(axis=0)
        out[r:r + step] = block[mid]
    return out


def _minimum(gray, size, border):
    views = window_views(gray, size, border)
    out = views[0].copy()
    for v in views[1:]:
        np.minimum(out, v, out=out)
    return out


def _maximum(gray, size, border):
    views = window_views(gray, size, border)
    out = views[0].copy()
    for v in views[1:]:
        np.maximum(out, v, out=out)
    return out


def mean_filter(image, size=3, border="zero"):
    """Pixel = mean of its neighbourhood (smooths, blurs edges)."""
    return per_channel(_mean, image, size, border)


def median_filter(image, size=3, border="zero"):
    """Pixel = median of its neighbourhood (removes salt & pepper, keeps edges)."""
    return per_channel(_median, image, size, border)


def min_filter(image, size=3, border="zero"):
    """Pixel = minimum of its neighbourhood (removes salt / white noise)."""
    return per_channel(_minimum, image, size, border)


def max_filter(image, size=3, border="zero"):
    """Pixel = maximum of its neighbourhood (removes pepper / black noise)."""
    return per_channel(_maximum, image, size, border)
