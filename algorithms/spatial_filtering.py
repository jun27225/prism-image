"""5. SPATIAL FILTERING  (Lab 08)

Convolution with a kernel, average (box) smoothing and Gaussian smoothing.
"""
from __future__ import annotations

import numpy as np

from ._common import check_odd_size, pad_image, per_channel


def check_kernel(kernel) -> np.ndarray:
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 == 0:
        raise ValueError("The kernel must be a square matrix with an odd size (3x3, 5x5 ...).")
    if not np.isfinite(kernel).all():
        raise ValueError("The kernel contains invalid numbers.")
    return kernel


def _separable_parts(kernel):
    """If kernel = outer(col, row) (true for box and Gaussian filters) return (col, row)."""
    u, sv, vt = np.linalg.svd(kernel)
    if sv[0] > 0 and (len(sv) == 1 or sv[1] <= 1e-9 * sv[0]):
        scale = np.sqrt(sv[0])
        return u[:, 0] * scale, vt[0, :] * scale
    return None


def _convolve_gray(gray, kernel, border):
    h, w = gray.shape
    k = kernel.shape[0]
    pad = k // 2
    padded = pad_image(gray.astype(np.float64), pad, border)   # lab: zero padded copy
    parts = _separable_parts(kernel)
    if parts is not None:
        # Speed-up only: kernel = col x row, so  conv2d = (1-D along columns) then (1-D along rows).
        col, row = parts
        tmp = np.zeros((h + 2 * pad, w), dtype=np.float64)
        for v in range(k):
            tmp += row[v] * padded[:, v:v + w]
        out = np.zeros((h, w), dtype=np.float64)
        for u in range(k):
            out += col[u] * tmp[u:u + h, :]
    else:
        out = np.zeros((h, w), dtype=np.float64)
        # out(i,j) = sum_{u,v} kernel[u,v] * padded[i+u, j+v]    (lab: np.sum(n * filter))
        # looping over the kernel (not the pixels) is the vectorised form of the lab loops.
        for u in range(k):
            for v in range(k):
                out += kernel[u, v] * padded[u:u + h, v:v + w]
    # round to nearest and clip: no uint8 wrap-around for sharpening kernels
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def convolve(image: np.ndarray, kernel, border: str = "zero") -> np.ndarray:
    """2-D convolution as taught in the lab (kernel slides over the image, no flip)."""
    kernel = check_kernel(kernel)
    if border == "none":
        border = "zero"
    return per_channel(_convolve_gray, image, kernel, border)


def average_kernel(size: int = 3) -> np.ndarray:
    """Box filter: every weight is 1 / size^2."""
    size = check_odd_size(size)
    return np.ones((size, size)) / (size * size)


def gaussian_kernel(size: int = 3, sigma: float = 1.0, normalize: bool = True) -> np.ndarray:
    """Gaussian kernel:   G(x, y) = 1/(2*pi*sigma^2) * exp(-(x^2 + y^2) / (2*sigma^2))

    x, y run from -m to +m where m = size // 2 (centre of the kernel is (0, 0)).
    With normalize=True the weights are divided by their sum so that they add up to 1
    (brightness is preserved).  normalize=False gives exactly the lab's formula.
    """
    size = check_odd_size(size)
    if sigma <= 0:
        raise ValueError("Sigma must be greater than 0.")
    m = size // 2
    y, x = np.mgrid[-m:m + 1, -m:m + 1]
    kernel = (1.0 / (2 * np.pi * sigma ** 2)) * np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum() if normalize else kernel


def average_smoothing(image, size=3, border="zero"):
    return convolve(image, average_kernel(size), border)


def gaussian_smoothing(image, size=3, sigma=1.0, normalize=True, border="zero"):
    return convolve(image, gaussian_kernel(size, sigma, normalize), border)


# Kernels offered as presets in the GUI's convolution tool
PRESET_KERNELS = {
    "Identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "Box blur 3x3": (np.ones((3, 3)) / 9).tolist(),
    "Gaussian 3x3": (np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16).tolist(),  # lab kernel
    "Sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
}
