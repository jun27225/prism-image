"""Numerical verification of every PRISM algorithm.

Strategy
  1. Hand-computed results on tiny matrices.
  2. The *literal* pixel-loop code copied from the lab PDFs is used as a reference and
     compared with PRISM's vectorised implementation on random images.
  3. Cross-check against scikit-image (only installed for testing, not needed to run PRISM).

Run:  python -m pytest tests -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from algorithms import (histogram as H, image_basics as B, morphology as M,  # noqa: E402
                        neighborhood as N, point_ops as P, restoration as R,
                        segmentation as S, spatial_filtering as F)

rng = np.random.default_rng(42)
GRAY = rng.integers(0, 256, (17, 23), dtype=np.uint8)
RGB = rng.integers(0, 256, (11, 13, 3), dtype=np.uint8)


# ------------------------------------------------------------------ 1. basics
def test_binary_three_digit_roundtrip(tmp_path):
    three = np.array([[0, 0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1, 0]], dtype=np.uint8) * 255
    p = tmp_path / "b.png"
    B.save_image(str(p), three)
    back = B.load_image(str(p))
    assert np.array_equal(back, three) and B.image_kind(back) == "Binary"


def test_rgb_roundtrip_and_kinds(tmp_path):
    p = tmp_path / "c.png"
    B.save_image(str(p), RGB)
    assert np.array_equal(B.load_image(str(p)), RGB)
    assert B.image_kind(RGB) == "RGB" and B.image_kind(GRAY) == "Grayscale"


def test_load_bad_file(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        B.load_image(str(p))


def test_gray_average_matches_lab_loop():
    h, w, _ = RGB.shape
    ref = np.zeros((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            r, g, b = map(int, RGB[i, j])
            ref[i, j] = int((r + g + b) / 3)
    assert np.array_equal(B.rgb_to_gray_average(RGB), ref)


def test_gray_average_no_overflow():
    px = np.full((1, 1, 3), 255, np.uint8)
    assert B.rgb_to_gray_average(px)[0, 0] == 255


def test_gray_weighted_matches_lab():
    ref = (0.3 * RGB[..., 0] + 0.59 * RGB[..., 1] + 0.11 * RGB[..., 2]).astype(np.uint8)
    assert np.array_equal(B.rgb_to_gray_weighted(RGB), ref)


def test_binary_threshold():
    g = np.array([[0, 127, 128, 255]], np.uint8)
    assert B.gray_to_binary(g, 128).tolist() == [[0, 0, 255, 255]]


def test_channel_extraction():
    for c in range(3):
        assert np.array_equal(B.extract_channel(RGB, c), RGB[:, :, c])
        t = B.tint_channel(RGB, c)
        assert np.array_equal(t[:, :, c], RGB[:, :, c])
        assert t[:, :, (c + 1) % 3].sum() == 0
    with pytest.raises(ValueError):
        B.extract_channel(GRAY, 0)


# ------------------------------------------------------------ 2. point operations
def test_point_ops_small_matrix():
    x = np.array([[0, 100, 200, 255]], np.uint8)
    assert P.addition(x, 100).tolist() == [[100, 200, 255, 255]]      # clipped, no wrap
    assert P.subtraction(x, 150).tolist() == [[0, 0, 50, 105]]
    assert P.multiplication(x, 2).tolist() == [[0, 200, 255, 255]]
    assert P.division(x, 2).tolist() == [[0, 50, 100, 127]]           # int(255/2)=127
    assert P.complement(x).tolist() == [[255, 155, 55, 0]]
    assert P.brightness(x, -120).tolist() == [[0, 0, 80, 135]]
    assert P.brightness(x, 60).tolist() == [[60, 160, 255, 255]]


def test_point_ops_match_lab_loops():
    for name, lab in (
        ("addition", lambda p, c: min(p + c, 255)),
        ("subtraction", lambda p, c: max(p - c, 0)),
        ("multiplication", lambda p, c: min(p * c, 255)),
        ("division", lambda p, c: int(max(p / c, 0))),
    ):
        c = 3 if name == "multiplication" else 50 if name != "division" else 2
        ref = np.zeros_like(GRAY)
        for i in range(GRAY.shape[0]):
            for j in range(GRAY.shape[1]):
                ref[i, j] = lab(int(GRAY[i, j]), c)
        assert np.array_equal(getattr(P, name)(GRAY, c), ref), name


def test_point_ops_rgb_and_errors():
    assert P.complement(RGB).shape == RGB.shape
    assert np.array_equal(P.complement(P.complement(RGB)), RGB)
    with pytest.raises(ValueError, match="zero"):
        P.division(GRAY, 0)
    with pytest.raises(ValueError):
        P.multiplication(GRAY, -1)


# ---------------------------------------------------------------- 3. histogram
def test_histogram_matches_lab_loop():
    ref = np.zeros(256, dtype=int)
    for i in range(GRAY.shape[0]):
        for j in range(GRAY.shape[1]):
            ref[GRAY[i, j]] += 1
    h = H.compute_histogram(GRAY)
    assert np.array_equal(h, ref) and h.sum() == GRAY.size


def test_blend_and_weighted_blend():
    a = np.array([[100, 200]], np.uint8)
    b = np.array([[100, 100]], np.uint8)
    assert H.blend(a, b).tolist() == [[200, 255]]
    assert H.weighted_blend(a, b, 0.6, 0.4).tolist() == [[100, 160]]
    with pytest.raises(ValueError):
        H.weighted_blend(a, b, -0.1, 0.5)


def test_blend_matches_lab_loop_rgb():
    img2 = rng.integers(0, 256, RGB.shape, dtype=np.uint8)
    ref = np.zeros_like(RGB)
    for i in range(RGB.shape[0]):
        for j in range(RGB.shape[1]):
            for c in range(3):
                ref[i][j][c] = min(0.6 * int(RGB[i][j][c]) + 0.4 * int(img2[i][j][c]), 255)
    assert np.array_equal(H.weighted_blend(RGB, img2, 0.6, 0.4), ref)


def test_blend_resizes_second_image():
    small = rng.integers(0, 256, (5, 7), dtype=np.uint8)
    out = H.blend(GRAY, small)
    assert out.shape == GRAY.shape
    assert H.blend(RGB, small).shape == RGB.shape            # gray -> rgb
    assert H.blend(GRAY, RGB).shape == GRAY.shape            # rgb -> gray


def test_stretch_matches_lab_function():
    img = rng.integers(60, 140, (9, 9), dtype=np.uint8)
    i_min, i_max = img.min(), img.max()
    ref = np.zeros_like(img)
    for i in range(9):
        for j in range(9):
            ref[i][j] = min(max(int((int(img[i][j]) - int(i_min)) * 255 / (int(i_max) - int(i_min))), 0), 255)
    out, lo, hi = H.histogram_stretch(img)
    assert np.array_equal(out, ref) and (lo, hi) == (i_min, i_max)
    assert out.min() == 0 and out.max() == 255


def test_stretch_flat_image_no_crash():
    flat = np.full((4, 4), 90, np.uint8)
    out, lo, hi = H.histogram_stretch(flat)
    assert np.array_equal(out, flat) and lo == hi == 90


# ------------------------------------------------------------ 4. neighbourhood
def lab_neighbour(image, fn, zero_padding):
    """Literal copy of the lab 07 loops (3x3)."""
    height, width = image.shape
    if zero_padding:
        padded = np.zeros((height + 2, width + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = image
        unf, filt = padded, np.zeros((height, width), dtype=np.uint8)
        rows, cols = height + 1, width + 1
    else:
        unf, filt = image, np.zeros((height - 2, width - 2), dtype=np.uint8)
        rows, cols = height - 1, width - 1
    for i in range(1, rows):
        for j in range(1, cols):
            nb = [unf[i - 1, j - 1], unf[i - 1, j], unf[i - 1, j + 1],
                  unf[i, j - 1], unf[i, j], unf[i, j + 1],
                  unf[i + 1, j - 1], unf[i + 1, j], unf[i + 1, j + 1]]
            filt[i - 1, j - 1] = fn(nb)
    return filt


LAB_FN = {
    "mean": lambda nb: sum(map(int, nb)) // 9,
    "median": lambda nb: sorted(nb)[4],
    "min": min,
    "max": max,
}
NB = {"mean": N.mean_filter, "median": N.median_filter, "min": N.min_filter, "max": N.max_filter}


@pytest.mark.parametrize("name", list(NB))
@pytest.mark.parametrize("zero", [True, False])
def test_neighbourhood_matches_lab_loops(name, zero):
    out = NB[name](GRAY, 3, "zero" if zero else "none")
    assert np.array_equal(out, lab_neighbour(GRAY, LAB_FN[name], zero))


def test_neighbourhood_known_values():
    x = np.array([[1, 2, 3], [4, 50, 6], [7, 8, 9]], np.uint8)
    assert N.median_filter(x, 3, "none").tolist() == [[6]]       # sorted 1,2,3,4,6,7,8,9,50
    assert N.mean_filter(x, 3, "none").tolist() == [[10]]        # 90 // 9
    assert N.min_filter(x, 3, "none").tolist() == [[1]]
    assert N.max_filter(x, 3, "none").tolist() == [[50]]
    assert N.mean_filter(x, 3, "none").shape == (1, 1)


def test_neighbourhood_sizes_borders_rgb_errors():
    assert N.median_filter(GRAY, 5, "zero").shape == GRAY.shape
    assert N.median_filter(GRAY, 5, "none").shape == (13, 19)
    assert N.mean_filter(RGB, 3).shape == RGB.shape
    ref = np.stack([N.median_filter(RGB[:, :, c], 3) for c in range(3)], axis=2)
    assert np.array_equal(N.median_filter(RGB, 3), ref)
    flat = np.full((5, 5), 77, np.uint8)
    assert (N.mean_filter(flat, 3, "replicate") == 77).all()    # replicate keeps flat images flat
    with pytest.raises(ValueError):
        N.mean_filter(GRAY, 4)
    with pytest.raises(ValueError):
        N.mean_filter(np.zeros((2, 2), np.uint8), 3, "none")


# ------------------------------------------------------------ 5. spatial filtering
def lab_convolve(image, filt):
    h, w = image.shape
    k = filt.shape[0]
    pad = k // 2
    padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float32)
    padded[pad:pad + h, pad:pad + w] = image
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(padded[i:i + k, j:j + k] * filt)
    return out


def test_convolution_known_values():
    x = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], np.uint8)
    ident = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    assert np.array_equal(F.convolve(x, ident), x)
    avg = F.convolve(x, F.average_kernel(3))
    assert avg[1, 1] == 50 and avg[0, 0] == round((10 + 20 + 40 + 50) / 9)   # zero padding


@pytest.mark.parametrize("kernel", [F.average_kernel(3), F.average_kernel(7),
                                    F.gaussian_kernel(3, 1.0), F.gaussian_kernel(7, 2.0),
                                    F.gaussian_kernel(7, 2.0, normalize=False)])
def test_convolution_matches_lab(kernel):
    ref = lab_convolve(GRAY, kernel)
    out = F.convolve(GRAY, kernel).astype(np.float64)
    assert np.abs(out - np.clip(ref, 0, 255)).max() <= 1.0          # lab truncates, we round


def test_gaussian_formula_and_normalisation():
    k = F.gaussian_kernel(7, 2, normalize=False)
    m = 3
    ref = np.zeros((7, 7), np.float32)
    for x in range(-m, m + 1):                                      # lab 'gauusian_filter'
        for y in range(-m, m + 1):
            ref[x + m, y + m] = (1 / (2 * np.pi * 2 ** 2)) * np.exp(-(x ** 2 + y ** 2) / (2 * 2 ** 2))
    assert np.allclose(k, ref, atol=1e-7)
    assert np.isclose(F.gaussian_kernel(7, 2).sum(), 1.0)
    assert np.allclose(F.gaussian_kernel(3, 0.85)[1], F.gaussian_kernel(3, 0.85)[1][::-1])


def test_smoothing_preserves_flat_and_reduces_variance():
    flat = np.full((20, 20), 100, np.uint8)
    out = F.average_smoothing(flat, 3)
    assert (out[1:-1, 1:-1] == 100).all()
    assert F.gaussian_smoothing(GRAY, 5, 1.5).std() < GRAY.std()
    assert F.average_smoothing(RGB, 3).shape == RGB.shape


def test_convolution_clips_instead_of_wrapping():
    sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    spot = np.zeros((5, 5), np.uint8)
    spot[2, 2] = 200
    out = F.convolve(spot, sharp)
    assert out[2, 2] == 255 and out[2, 1] == 0                      # 1000 -> 255 , -200 -> 0


def test_kernel_validation():
    with pytest.raises(ValueError):
        F.convolve(GRAY, np.ones((2, 2)))
    with pytest.raises(ValueError):
        F.convolve(GRAY, np.ones((3, 4)))
    with pytest.raises(ValueError):
        F.gaussian_kernel(3, 0)
    with pytest.raises(ValueError):
        F.average_kernel(4)


# ------------------------------------------------------------ 6. restoration
def test_salt_pepper_generation():
    img = np.full((100, 100), 128, np.uint8)
    noisy = R.add_salt_pepper(img, 0.2, np.random.default_rng(1))
    assert set(np.unique(noisy)) <= {0, 128, 255}
    frac = (noisy != 128).mean()
    assert 0.25 < frac < 0.40                                       # ~ 1-(0.8)^2 minus duplicates
    assert (img == 128).all()                                       # input not modified
    assert np.array_equal(R.add_salt_pepper(img, 0), img)
    assert (R.add_salt_pepper(img, 1.0, np.random.default_rng(1)) != 128).mean() > 0.5
    rgb = R.add_salt_pepper(np.full((50, 50, 3), 100, np.uint8), 0.1, np.random.default_rng(2))
    changed = (rgb != 100).any(axis=2)
    assert (rgb[changed].min(axis=1) == rgb[changed].max(axis=1)).all()  # whole pixel white/black
    with pytest.raises(ValueError):
        R.add_salt_pepper(img, 1.5)


def test_noise_removal_and_snr():
    from skimage import data
    clean = data.camera()
    noisy = R.add_salt_pepper(clean, 0.05, np.random.default_rng(3))
    restored = R.remove_salt_pepper(noisy, 3)
    assert R.snr(clean, restored) > R.snr(clean, noisy) + 5
    ref = np.sum(clean.astype(np.float32) ** 2) / np.sum((clean.astype(np.float32) - restored.astype(np.float32)) ** 2)
    assert np.isclose(R.snr(clean, restored), 10 * np.log10(ref), rtol=1e-4)
    assert R.snr(clean, clean) == float("inf")
    tiny = np.array([[10, 10, 10], [10, 255, 10], [10, 10, 10]], np.uint8)
    assert R.remove_salt_pepper(tiny, 3, "replicate")[1, 1] == 10


# ------------------------------------------------------------ 7. morphology
def test_morphology_known_values():
    img = np.zeros((7, 7), np.uint8)
    img[3, 3] = 255                                  # single bright pixel
    se = M.structuring_element(3)
    dil = M.dilation(img, se)
    assert (dil[2:5, 2:5] == 255).all() and dil.sum() == 9 * 255
    assert M.erosion(img, se).sum() == 0              # speck disappears
    assert M.opening(img, se).sum() == 0              # opening removes small bright spots
    block = np.zeros((9, 9), np.uint8)
    block[2:7, 2:7] = 255
    assert M.erosion(block, se)[3:6, 3:6].min() == 255 and M.erosion(block, se).sum() == 9 * 255
    hole = block.copy()
    hole[4, 4] = 0
    assert M.closing(hole, se)[4, 4] == 255           # closing fills small dark holes
    assert np.array_equal(M.opening(block, se), block)
    border = np.full((5, 5), 255, np.uint8)
    assert np.array_equal(M.erosion(border, se), border)   # image border does not erode


def test_morphology_matches_skimage():
    from skimage import data, morphology as sk
    img = data.camera()
    bw = (data.camera() > 120).astype(np.uint8) * 255
    for size in (3, 5, 7):
        se = np.ones((size, size), np.uint8)
        mine = M.structuring_element(size)
        for name in ("dilation", "erosion", "opening", "closing"):
            for im in (img, bw):
                assert np.array_equal(getattr(M, name)(im, mine), getattr(sk, name)(im, se)), (name, size)


def test_morphology_errors():
    with pytest.raises(ValueError):
        M.structuring_element(4)
    with pytest.raises(ValueError):
        M.dilation(RGB, M.structuring_element(3))


# ------------------------------------------------------------ 8. segmentation
def test_otsu_matches_skimage_on_many_images():
    from skimage import data, filters
    imgs = [data.camera(), data.coins(), data.moon(), data.page(), data.text(),
            B.rgb_to_gray_weighted(data.astronaut()), B.rgb_to_gray_weighted(data.coffee()),
            GRAY, (np.clip(data.camera() // 3 + 40, 0, 255)).astype(np.uint8)]
    for im in imgs:
        assert S.otsu_threshold(im) == filters.threshold_otsu(im)


def test_otsu_bimodal_and_binary_output():
    img = np.concatenate([np.full(500, 40), np.full(500, 200)]).reshape(25, 40).astype(np.uint8)
    t, binary = S.otsu_segmentation(img)
    assert 40 <= t < 200 and set(np.unique(binary)) == {0, 255}
    assert (binary[img == 200] == 255).all() and (binary[img == 40] == 0).all()
    flat = np.full((5, 5), 9, np.uint8)
    t, b = S.otsu_segmentation(flat)                                 # must not crash
    assert b.shape == flat.shape


def test_floyd_steinberg():
    assert (S.floyd_steinberg(np.zeros((8, 8), np.uint8)) == 0).all()
    assert (S.floyd_steinberg(np.full((8, 8), 255, np.uint8)) == 255).all()
    mid = np.full((64, 64), 128, np.uint8)
    out = S.floyd_steinberg(mid)
    assert set(np.unique(out)) <= {0, 255}
    assert abs(out.mean() - 128) < 4                                  # average brightness preserved
    ramp = np.tile(np.linspace(0, 255, 256).astype(np.uint8), (32, 1))
    d = S.floyd_steinberg(ramp)
    assert abs(d.astype(float).mean() - ramp.astype(float).mean()) < 3
    assert d[:, :32].mean() < d[:, 224:].mean()                       # dark side sparser than bright side
    # hand check on 1 row: 0.5 grey, threshold 128 -> error diffused right only (7/16)
    row = np.array([[100, 100]], np.uint8)
    assert S.floyd_steinberg(row).tolist() == [[0, 255]]              # 100 -> 0 (err 100); 100+43.75=143.75 -> 255
    with pytest.raises(ValueError):
        S.floyd_steinberg(RGB)
