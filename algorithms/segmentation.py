"""8. IMAGE SEGMENTATION  (Lab 09 + standard Floyd-Steinberg algorithm)

* Otsu thresholding       - Lab 09 (the lab calls skimage's filters.threshold_otsu; here the
                            algorithm is written out so it can be explained).
* Floyd-Steinberg dither  - NOT in the labs; implemented from the standard algorithm.
"""
from __future__ import annotations

import numpy as np

from .histogram import compute_histogram


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's method: choose T that maximises the between-class variance.

    For every candidate t (0..254):
        w0 = P(pixel <= t)      w1 = 1 - w0           (class probabilities)
        mu0, mu1 = mean grey level of each class
        sigma_b^2(t) = w0 * w1 * (mu0 - mu1)^2
    The best threshold is the t with the largest sigma_b^2.
    """
    if gray.ndim != 2:
        raise ValueError("Otsu thresholding needs a grayscale image.")
    hist = compute_histogram(gray).astype(np.float64)
    prob = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(prob)                       # P(class 0) for each t
    m = np.cumsum(prob * levels)               # cumulative mean up to t
    mt = m[-1]                                 # global mean
    w1 = 1.0 - w0
    valid = (w0 > 1e-12) & (w1 > 1e-12)        # both classes must be non-empty
    sigma_b = np.zeros(256)
    # w0*w1*(mu0-mu1)^2  ==  (mt*w0 - m)^2 / (w0*w1)
    sigma_b[valid] = (mt * w0[valid] - m[valid]) ** 2 / (w0[valid] * w1[valid])
    return int(np.argmax(sigma_b))


def otsu_segmentation(gray: np.ndarray):
    """Returns (T, binary_image) with 255 = bright class, 0 = dark class.

    NOTE (difference from the lab): the lab writes `binary = img >= T`.  Otsu's T is the
    LAST grey level of the dark class (same value skimage returns), so the bright class
    is `img > T`.  The two rules differ only for pixels whose value is exactly T, but
    `>=` breaks on images that contain just two grey levels (everything turns white).
    """
    t = otsu_threshold(gray)
    return t, np.where(gray > t, 255, 0).astype(np.uint8)


def floyd_steinberg(gray: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Floyd-Steinberg error-diffusion dithering -> binary (0 / 255) image.

    Scan left->right, top->bottom.  For every pixel:
        new = 255 if old >= threshold else 0
        err = old - new
    and push the error to the neighbours that are not processed yet:
                      [ pixel ]  7/16
            3/16        5/16     1/16
    """
    if gray.ndim != 2:
        raise ValueError("Floyd-Steinberg dithering needs a grayscale image.")
    if not 1 <= threshold <= 255:
        raise ValueError("Threshold must be between 1 and 255.")
    h, w = gray.shape
    img = gray.astype(np.float64).tolist()          # python lists are fastest for scalar loops
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        row = img[y]
        nxt = img[y + 1] if y + 1 < h else None
        out_row = out[y]
        for x in range(w):
            old = row[x]
            if old >= threshold:
                new = 255.0
                out_row[x] = 255
            else:
                new = 0.0
            err = old - new
            if x + 1 < w:
                row[x + 1] += err * 7 / 16
            if nxt is not None:
                if x > 0:
                    nxt[x - 1] += err * 3 / 16
                nxt[x] += err * 5 / 16
                if x + 1 < w:
                    nxt[x + 1] += err * 1 / 16
    return out
