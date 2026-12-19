"""The registry that connects every GUI control to an algorithm.

Each Category (sidebar entry) owns a list of Operations.  An Operation declares its
parameters (`Param`) - the GUI builds the matching sliders / selectors from them - and a
`run(ctx, v)` function that calls the algorithm modules.  Nothing in here draws widgets,
so the whole registry can be tested without a window (see tests/test_registry.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from algorithms import histogram as H
from algorithms import image_basics as B
from algorithms import morphology as M
from algorithms import neighborhood as N
from algorithms import point_ops as P
from algorithms import restoration as R
from algorithms import segmentation as S
from algorithms import spatial_filtering as F


# --------------------------------------------------------------------------- types
@dataclass
class Context:
    """What an operation may look at."""
    source: np.ndarray                      # current input image
    processed: Optional[np.ndarray] = None  # last result
    second: Optional[np.ndarray] = None     # 2nd image for blending
    noisy: Optional[np.ndarray] = None      # last salt&pepper result (for noise removal)


@dataclass
class Result:
    image: np.ndarray
    info: str = ""
    threshold: Optional[int] = None         # draws a red line on the histogram (Otsu)
    noisy: Optional[np.ndarray] = None      # stored in Context.noisy by the window


@dataclass
class Param:
    key: str
    label: str
    kind: str                               # int | float | choice | check | kernel | image
    default: Any = None
    min: float = 0
    max: float = 100
    step: float = 1
    choices: list = field(default_factory=list)      # [(label, value), ...]
    visible_if: Optional[Callable[[dict], bool]] = None
    tip: str = ""


@dataclass
class Operation:
    key: str
    title: str
    desc: str
    formula: str
    lab: str
    params: list
    run: Callable[[Context, dict], Result]
    live: bool = True                       # re-run automatically when a control changes


@dataclass
class Category:
    key: str
    title: str
    blurb: str
    ops: list
    show_hist: bool = False


# --------------------------------------------------------------------------- helpers
def _kind(img):
    return f"{img.shape[1]}x{img.shape[0]} {B.image_kind(img)}"


def _gray_input(ctx: Context):
    """Gray-only algorithms (Otsu, morphology ...) convert RGB input first (lab: as_gray)."""
    if ctx.source.ndim == 3:
        return B.to_gray(ctx.source, "weighted"), " (RGB converted to gray)"
    return ctx.source, ""


SIZES_SMALL = [("3 x 3", 3), ("5 x 5", 5), ("7 x 7", 7)]
BORDER_CHOICES = [("Zero padding (lab)", "zero"), ("Replicate edges", "replicate"),
                  ("No padding (smaller output)", "none")]


def _const(label="Constant C", mx=255, default=100, kind="int", step=1):
    return Param("c", label, kind, default, 0, mx, step)


# --------------------------------------------------------------------------- 1. basics
def _run_type(ctx, v):
    t = v["type"]
    src = ctx.source
    if t == "rgb":
        return Result(src.copy(), f"Original colour image - {_kind(src)}.")
    if t == "avg":
        return Result(B.to_gray(src, "average"), "gray = int((R + G + B) / 3)")
    if t == "weighted":
        return Result(B.to_gray(src, "weighted"), "gray = 0.3 R + 0.59 G + 0.11 B")
    gray = B.to_gray(src, "weighted")
    return Result(B.gray_to_binary(gray, v["thr"]), f"Binary: 255 if gray >= {v['thr']} else 0")


def _run_channel(ctx, v):
    c = v["channel"]
    name = "RGB"[c]
    if v["tint"]:
        return Result(B.tint_channel(ctx.source, c), f"{name} channel shown in its own colour.")
    return Result(B.extract_channel(ctx.source, c), f"{name} channel as a grayscale intensity image.")


BASICS = Category("basics", "Image Basics", "Image types and colour channels.", [
    Operation("type", "Image type", "Convert between RGB, grayscale and binary representations.",
              "gray = (R+G+B)/3   |   0.3R + 0.59G + 0.11B", "Lab 01 / Lab 02",
              [Param("type", "Representation", "choice", "weighted", choices=[
                  ("RGB (original colours)", "rgb"), ("Grayscale - channel average", "avg"),
                  ("Grayscale - weighted average", "weighted"), ("Binary (threshold)", "binary")]),
               Param("thr", "Binary threshold", "int", 128, 0, 255,
                     visible_if=lambda v: v["type"] == "binary")], _run_type),
    Operation("channel", "RGB channel", "Extract the red, green or blue channel of a colour image.",
              "channel = image[:, :, c]", "Lab 02",
              [Param("channel", "Channel", "choice", 0, choices=[("Red", 0), ("Green", 1), ("Blue", 2)]),
               Param("tint", "Show in channel colour", "check", True)], _run_channel),
])


# --------------------------------------------------------------------------- 2. point
def _point(fn, text):
    def run(ctx, v):
        return Result(fn(ctx.source, v["c"]), text(v["c"]))
    return run


POINT = Category("point", "Point Operations", "Each pixel changes using only its own value.", [
    Operation("add", "Addition", "Brightens the image by adding a constant (clipped at 255).",
              "y = min(x + C, 255)", "Lab 03 §1.1", [_const("Constant C", 255, 100)],
              _point(P.addition, lambda c: f"y = min(x + {c}, 255)")),
    Operation("sub", "Subtraction", "Darkens the image by subtracting a constant (clipped at 0).",
              "y = max(x - C, 0)", "Lab 03 §1.1", [_const("Constant C", 255, 50)],
              _point(P.subtraction, lambda c: f"y = max(x - {c}, 0)")),
    Operation("mul", "Multiplication", "Brightens / raises contrast by multiplying by a constant.",
              "y = min(x * C, 255)", "Lab 03 §1.2", [_const("Constant C", 5, 2, "float", 0.1)],
              _point(P.multiplication, lambda c: f"y = min(x * {c:g}, 255)")),
    Operation("div", "Division", "Darkens the image by dividing by a constant (C = 0 is rejected).",
              "y = int(x / C)", "Lab 03 §1.2", [_const("Constant C", 10, 2, "float", 0.1)],
              _point(P.division, lambda c: f"y = int(x / {c:g})")),
    Operation("comp", "Complement", "Photographic negative of the image.",
              "y = 255 - x", "Lab 03 §1.3", [],
              lambda ctx, v: Result(P.complement(ctx.source), "y = 255 - x")),
    Operation("bright", "Brightness", "Brighten (+) or darken (-) with one signed offset.",
              "y = clip(x + delta, 0, 255)", "Lab 03 §1.1",
              [Param("c", "Brightness offset", "int", 40, -255, 255)],
              lambda ctx, v: Result(P.brightness(ctx.source, v["c"]), f"y = clip(x + ({v['c']}), 0, 255)")),
])


# --------------------------------------------------------------------------- 3. histogram
def _need_second(ctx):
    if ctx.second is None:
        raise ValueError("Load a second image first (use the 'Load second image' button).")
    return ctx.second


def _run_hist(ctx, v):
    g = B.to_gray(ctx.source, "weighted")
    h = H.compute_histogram(g)
    mode = int(np.argmax(h))
    return Result(ctx.source.copy(),
                  f"{g.size:,} pixels - min {g.min()}, max {g.max()}, mean {g.mean():.1f}, "
                  f"most frequent level {mode} ({h[mode]:,} px).\nHistograms are drawn below.")


def _run_blend(ctx, v):
    return Result(H.blend(ctx.source, _need_second(ctx)), "out = min(img1 + img2, 255)")


def _run_wblend(ctx, v):
    w1 = v["w1"]
    w2 = round(1 - w1, 4)
    return Result(H.weighted_blend(ctx.source, _need_second(ctx), w1, w2),
                  f"out = min({w1:g} * img1 + {w2:g} * img2, 255)")


def _run_stretch(ctx, v):
    out, lo, hi = H.histogram_stretch(ctx.source)
    if hi == lo:
        return Result(out, "The image has a single intensity: nothing to stretch (I_max = I_min).")
    return Result(out, f"I_min = {lo}, I_max = {hi}  ->  new = (p - {lo}) * 255 / {hi - lo}")


HISTOGRAM = Category("histogram", "Histogram Processing",
                     "Grey-level distribution, blending and contrast stretching.", [
    Operation("hist", "Histogram", "Counts how many pixels have each grey level 0-255.",
              "h[k] = number of pixels with value k", "Lab 04", [], _run_hist),
    Operation("blend", "Blending", "Adds two images pixel by pixel (the second is resized).",
              "out = min(img1 + img2, 255)", "Lab 04", [Param("second", "Second image", "image")], _run_blend),
    Operation("wblend", "Weighted blend", "Controls the influence of each image.",
              "out = w1*img1 + w2*img2     (w2 = 1 - w1)", "Lab 04",
              [Param("w1", "Weight of image 1 (w1)", "float", 0.6, 0, 1, 0.05),
               Param("second", "Second image", "image")], _run_wblend),
    Operation("stretch", "Stretching", "Stretches the used intensity range to the full 0-255.",
              "new = (p - Imin) * 255 / (Imax - Imin)", "Lab 05", [], _run_stretch),
], show_hist=True)


# --------------------------------------------------------------------------- 4. neighbourhood
def _neigh(fn, name, how):
    def run(ctx, v):
        out = fn(ctx.source, v["size"], v["border"])
        return Result(out, f"{name} of every {v['size']}x{v['size']} window - {how}.\n"
                           f"Output size {out.shape[1]}x{out.shape[0]}.")
    return run


_NP = [Param("size", "Window size", "choice", 3, choices=SIZES_SMALL),
       Param("border", "Border handling", "choice", "zero", choices=BORDER_CHOICES)]

NEIGH = Category("neigh", "Neighbourhood Operations", "Each pixel is replaced using its neighbours.", [
    Operation("mean", "Mean", "Average of the window - smooths and blurs.", "p = sum(window) // n²", "Lab 07",
              _NP, _neigh(N.mean_filter, "Mean", "smooths")),
    Operation("median", "Median", "Middle value of the sorted window - removes salt & pepper.",
              "p = sorted(window)[n²//2]", "Lab 07", _NP, _neigh(N.median_filter, "Median", "keeps edges")),
    Operation("min", "Minimum", "Smallest value of the window - removes salt (white) noise.",
              "p = min(window)", "Lab 07", _NP, _neigh(N.min_filter, "Minimum", "erodes bright spots")),
    Operation("max", "Maximum", "Largest value of the window - removes pepper (black) noise.",
              "p = max(window)", "Lab 07", _NP, _neigh(N.max_filter, "Maximum", "dilates bright spots")),
])


# --------------------------------------------------------------------------- 5. spatial
def _run_conv(ctx, v):
    k = np.array(v["kernel"], dtype=float)
    out = F.convolve(ctx.source, k)
    return Result(out, f"Convolved with the {k.shape[0]}x{k.shape[1]} kernel (sum of weights = {k.sum():g}).")


def _run_avg(ctx, v):
    out = F.average_smoothing(ctx.source, v["size"])
    return Result(out, f"Box filter {v['size']}x{v['size']}: every weight = 1/{v['size'] ** 2}.")


def _run_gauss(ctx, v):
    k = F.gaussian_kernel(v["size"], v["sigma"], v["norm"])
    out = F.convolve(ctx.source, k)
    return Result(out, f"Gaussian {v['size']}x{v['size']}, sigma = {v['sigma']:g}; kernel sum = {k.sum():.3f}"
                       + ("" if v["norm"] else " (not normalised: exactly the lab formula)"))


SPATIAL = Category("spatial", "Spatial Filtering", "Sliding a kernel over the image.", [
    Operation("conv", "Convolution", "Slides a 3x3 kernel over the image: out = sum(kernel * window).",
              "out(i,j) = Σ k(u,v) · img(i+u, j+v)", "Lab 08",
              [Param("kernel", "Kernel (editable)", "kernel", "Gaussian 3x3")], _run_conv),
    Operation("avg", "Average smoothing", "Box filter - all weights equal 1/n².",
              "k = ones(n,n) / n²", "Lab 08",
              [Param("size", "Kernel size", "choice", 3, choices=[(f"{s} x {s}", s) for s in (3, 5, 7, 11, 15, 21, 35)])],
              _run_avg),
    Operation("gauss", "Gaussian smoothing", "Weights follow a bell curve - gentler blur than the box.",
              "G(x,y) = e^{-(x²+y²)/2σ²} / 2πσ²", "Lab 08",
              [Param("size", "Kernel size", "choice", 7, choices=[(f"{s} x {s}", s) for s in (3, 5, 7, 9, 11, 15)]),
               Param("sigma", "Sigma (std. deviation)", "float", 2.0, 0.3, 10, 0.1),
               Param("norm", "Normalise kernel (sum = 1)", "check", True)], _run_gauss),
])


# --------------------------------------------------------------------------- 6. restoration
def _run_noise(ctx, v):
    noisy = R.add_salt_pepper(ctx.source, v["ratio"])
    n = int(v["ratio"] * ctx.source.shape[0] * ctx.source.shape[1])
    return Result(noisy, f"{n:,} salt (255) + {n:,} pepper (0) positions drawn at random.\n"
                         f"SNR vs. clean image = {R.snr(ctx.source, noisy):.2f} dB", noisy=noisy)


def _run_denoise(ctx, v):
    damaged = ctx.noisy if ctx.noisy is not None and ctx.noisy.shape == ctx.source.shape else ctx.source
    out = R.remove_salt_pepper(damaged, v["size"], v["border"])
    msg = f"Median filter {v['size']}x{v['size']}."
    if damaged is not ctx.source and out.shape == ctx.source.shape:
        msg += (f"\nSNR before = {R.snr(ctx.source, damaged):.2f} dB, "
                f"after = {R.snr(ctx.source, out):.2f} dB (higher is better)")
    elif damaged is ctx.source:
        msg += "\nNo generated noise found - the median filter was applied to the input image."
    return Result(out, msg)


RESTORE = Category("restore", "Image Restoration", "Damage the image with noise, then recover it.", [
    Operation("noise", "Add noise", "Salt (white) and pepper (black) pixels at random positions.",
              "n = ratio · pixels   (n salt + n pepper)", "Lab 08",
              [Param("ratio", "Noise ratio", "float", 0.2, 0, 0.5, 0.01)], _run_noise, live=False),
    Operation("denoise", "Remove noise", "Median filter on the noisy image (made in 'Add noise').",
              "restored = median(window)", "Lab 08", list(_NP[:1]) + [
                  Param("border", "Border handling", "choice", "replicate",
                        choices=[BORDER_CHOICES[1], BORDER_CHOICES[0]])], _run_denoise),
])


# --------------------------------------------------------------------------- 7. morphology
def _morph(fn, name, what):
    def run(ctx, v):
        gray, note = _gray_input(ctx)
        if v["mode"] == "binary":
            gray = B.gray_to_binary(gray, v["thr"])
        se = M.structuring_element(v["size"])
        out = fn(gray, se)
        return Result(out, f"{name} with a {v['size']}x{v['size']} square element{note}.\n{what}")
    return run


_MP = [Param("size", "Structuring element", "choice", 5,
             choices=[(f"{s} x {s} ones", s) for s in (3, 5, 7, 9, 11, 15)]),
       Param("mode", "Image mode", "choice", "gray", choices=[("Grayscale", "gray"), ("Binary (threshold)", "binary")]),
       Param("thr", "Binary threshold", "int", 128, 0, 255, visible_if=lambda v: v["mode"] == "binary")]

MORPH = Category("morph", "Morphological Operations", "Shape processing with a structuring element.", [
    Operation("dil", "Dilation", "Bright regions grow: pixel = max under the element.", "A ⊕ B = max(window)",
              "Lab 08", _MP, _morph(M.dilation, "Dilation", "Bright areas expand, dark gaps shrink.")),
    Operation("ero", "Erosion", "Bright regions shrink: pixel = min under the element.", "A ⊖ B = min(window)",
              "Lab 08", _MP, _morph(M.erosion, "Erosion", "Bright areas shrink, small bright specks vanish.")),
    Operation("open", "Opening", "Erosion followed by dilation - removes small bright spots.",
              "A ∘ B = (A ⊖ B) ⊕ B", "Lab 08", _MP, _morph(M.opening, "Opening", "Removes small bright noise.")),
    Operation("close", "Closing", "Dilation followed by erosion - fills small dark holes.",
              "A • B = (A ⊕ B) ⊖ B", "Lab 08", _MP, _morph(M.closing, "Closing", "Fills small dark holes.")),
])


# --------------------------------------------------------------------------- 8. segmentation
def _run_otsu(ctx, v):
    gray, note = _gray_input(ctx)
    t, binary = S.otsu_segmentation(gray)
    return Result(binary, f"Otsu threshold T = {t}{note}.\nPixels above T become white (255), the rest black (0).",
                  threshold=t)


def _run_fs(ctx, v):
    gray, note = _gray_input(ctx)
    out = S.floyd_steinberg(gray, v["thr"])
    return Result(out, f"Error diffusion (7/16, 3/16, 5/16, 1/16), threshold {v['thr']}{note}.\n"
                       f"Mean brightness: input {gray.mean():.1f} -> output {out.mean():.1f}")


SEGMENT = Category("segment", "Image Segmentation", "Turn the image into foreground and background.", [
    Operation("otsu", "Otsu threshold", "Automatically finds the T that best separates dark and bright pixels.",
              "T = argmax  w0·w1·(μ0 - μ1)²", "Lab 09", [], _run_otsu),
    Operation("fs", "Floyd-Steinberg", "Binary dithering: the rounding error is pushed to neighbouring pixels.",
              "err = old - new;  right 7/16, below-left 3/16, below 5/16, below-right 1/16", "Standard algorithm",
              [Param("thr", "Threshold", "int", 128, 1, 255)], _run_fs, live=False),
], show_hist=True)


CATEGORIES = [BASICS, POINT, HISTOGRAM, NEIGH, SPATIAL, RESTORE, MORPH, SEGMENT]


def default_values(op: Operation) -> dict:
    out = {}
    for p in op.params:
        if p.kind == "image":
            out[p.key] = None
        elif p.kind == "kernel":
            out[p.key] = F.PRESET_KERNELS[p.default]
        else:
            out[p.key] = p.default
    return out
