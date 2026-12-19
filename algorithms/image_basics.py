"""1. IMAGE BASICS  (Lab 01 + Lab 02)

Loading, saving, binary / grayscale / RGB images and RGB channel extraction.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ._common import to_uint8


# ----------------------------------------------------------------- load / save
def load_image(path: str) -> np.ndarray:
    """Read an image file (like skimage.io.imread) -> uint8 array, gray (H,W) or RGB (H,W,3)."""
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("1", "L"):
                arr = np.array(im.convert("L"), dtype=np.uint8)
            elif im.mode in ("I;16", "I;16L", "I;16B", "I"):
                arr = np.array(im, dtype=np.float64)
                top = arr.max() if arr.max() > 255 else 255
                arr = to_uint8(arr * 255.0 / top)
            else:  # RGB, RGBA, P, CMYK, LA ... -> RGB (transparency dropped)
                arr = np.array(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:  # unreadable / unsupported file
        raise ValueError(f"Could not open this image:\n{exc}") from exc
    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError("The file does not contain a valid image.")
    return arr


def save_image(path: str, image: np.ndarray) -> None:
    """Write a uint8 array to disk (format chosen from the extension)."""
    if image is None:
        raise ValueError("There is no processed image to save yet.")
    image = np.asarray(image)
    if image.dtype == bool:  # lab: "setting True to 255 and False to 0"
        image = image.astype(np.uint8) * 255
    try:
        Image.fromarray(image.astype(np.uint8)).save(path)
    except Exception as exc:
        raise ValueError(f"Could not save the image:\n{exc}") from exc


# ------------------------------------------------------------------- image type
def image_kind(image: np.ndarray) -> str:
    """'RGB', 'Binary' (only 0/255) or 'Grayscale'."""
    if image.ndim == 3:
        return "RGB"
    if np.isin(image, (0, 255)).all():
        return "Binary"
    return "Grayscale"


# ------------------------------------------------------- RGB -> gray conversions
def rgb_to_gray_average(rgb: np.ndarray) -> np.ndarray:
    """Lab 02 channel averaging: gray = int((R + G + B) / 3)."""
    total = rgb.astype(np.int32).sum(axis=2)     # int32 -> no uint8 overflow
    return (total // 3).astype(np.uint8)


def rgb_to_gray_weighted(rgb: np.ndarray) -> np.ndarray:
    """Lab 02 weighted average: gray = 0.3 R + 0.59 G + 0.11 B."""
    gray = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    return to_uint8(gray)


def to_gray(image: np.ndarray, method: str = "weighted") -> np.ndarray:
    """Return a 2-D uint8 image (unchanged if it already is 2-D)."""
    if image.ndim == 2:
        return image
    return rgb_to_gray_average(image) if method == "average" else rgb_to_gray_weighted(image)


def gray_to_binary(gray: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Binary image: 255 where pixel >= threshold else 0 (lab stores 1/0, we store 255/0)."""
    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")
    return np.where(gray >= threshold, 255, 0).astype(np.uint8)


# ------------------------------------------------------------ channel extraction
def extract_channel(rgb: np.ndarray, channel: int) -> np.ndarray:
    """Lab 02: three_color_img[:, :, c] -> 2-D intensity image of one channel."""
    if rgb.ndim != 3:
        raise ValueError("RGB channel extraction needs a colour (RGB) image.\n"
                         "The current image is grayscale/binary and has a single channel.")
    return rgb[:, :, channel].copy()


def tint_channel(rgb: np.ndarray, channel: int) -> np.ndarray:
    """Show one channel in its own colour (like cmap='Reds' / 'Greens' / 'Blues')."""
    chan = extract_channel(rgb, channel)
    out = np.zeros_like(rgb)
    out[:, :, channel] = chan
    return out
