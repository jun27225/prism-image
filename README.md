# PRISM – Image Processing Lab

Desktop image-processing studio for the CS303 university project (PySide6 + NumPy + Pillow + Matplotlib).
It implements **exactly** the 8 required topics – nothing else:

| # | Category | Operations |
|---|----------|-----------|
| 1 | Image Basics | load / display / save, binary · grayscale · RGB, RGB channel extraction |
| 2 | Point Operations | addition, subtraction, multiplication, division, complement, brightness |
| 3 | Histogram Processing | histogram, blending, weighted blending, histogram stretching |
| 4 | Neighbourhood Operations | mean, median, minimum, maximum filters |
| 5 | Spatial Filtering | convolution, average smoothing, Gaussian smoothing |
| 6 | Image Restoration | salt & pepper noise generation and removal (+ SNR) |
| 7 | Morphological Operations | dilation, erosion, opening, closing |
| 8 | Image Segmentation | Otsu thresholding, Floyd–Steinberg dithering |

## Install

Python 3.10+ (developed and tested on Python 3.13, Windows 11).

```powershell
cd PRISM
py -3.13 -m pip install -r requirements.txt
```

(`pytest` and `scikit-image` in requirements.txt are only used by the tests.)

## Run

```powershell
py -3.13 main.py                      # start empty, then Open Image (Ctrl+O)
py -3.13 main.py samples\camera_gray.png   # start with an image
```

## Using the app

1. **Open Image** (toolbar, `Ctrl+O`). The original stays visible on the left; the result appears on the right.
2. Pick one of the 8 categories in the sidebar, then an operation tab. The panel shows the formula,
   the lab it comes from and the parameters of that operation.
3. Most operations update automatically when you move a slider; the heavier ones
   (add noise, Floyd–Steinberg) use the **Apply** button.
4. **Use as input** (on the processed card) feeds the result into the next operation, e.g.
   *Otsu → Opening*. **Reset to original** goes back to the loaded image.
5. **Save Image** (`Ctrl+S`) writes the processed image (PNG / JPEG / BMP / TIFF).
6. The histogram panel appears for *Histogram Processing* and *Image Segmentation* (the red line is Otsu's T).

Error messages (division by zero, no second image for blending, RGB channel on a gray image,
invalid kernel text, unreadable file …) are shown in the panel or in a dialog – the app never crashes on them.

## Project layout

```
PRISM/
├─ main.py                  entry point
├─ algorithms/              pure NumPy – NO GUI code, one module per category
│  ├─ image_basics.py  point_ops.py  histogram.py  neighborhood.py
│  └─ spatial_filtering.py  restoration.py  morphology.py  segmentation.py
├─ gui/                     PySide6 only
│  ├─ operations.py         registry: every control ↔ algorithm call (declarative)
│  ├─ control_panel.py      builds sliders/selectors from the registry
│  ├─ main_window.py  widgets.py  theme.py
├─ tests/                   test_algorithms.py (numerical) · test_gui.py (drives every operation)
├─ samples/                 test images
└─ docs/                    REQUIREMENTS_CHECKLIST.md · DISCUSSION_GUIDE.md
```

## Tests

```powershell
py -3.13 -m pytest tests -v        # 54 tests + 1 screenshot test (set PRISM_VISIBLE=1 to run it), ~70 s
```

* `test_algorithms.py` – hand-computed small matrices, the **literal lab loops** as reference, and
  cross-checks against scikit-image (Otsu, morphology).
* `test_gui.py` – opens the real window, loads gray / RGB / binary images and runs **all 27 operations**,
  checks validation messages, save/reload, chaining, and writes screenshots to `tests/screenshots/`.

## Important notes / deviations (also in the discussion guide)

* The lab code uses pure-Python pixel loops. PRISM computes the **same formulas** with NumPy
  slicing so big images stay interactive; tests compare both on random images.
* Lab 06 was not in the supplied material. Floyd–Steinberg is not in any lab (standard algorithm used).

## Screenshots

| | |
|---|---|
| ![Weighted blend](docs/screenshots/01-histogram_weighted_blend.webp) | ![Erosion (binary)](docs/screenshots/02-morphology_erosion.webp) |
| ![Complement](docs/screenshots/03-point_complement.webp) | ![Subtraction](docs/screenshots/04-point_subtraction.webp) |
| ![Opening](docs/screenshots/05-morphology_opening.webp) | ![Floyd–Steinberg](docs/screenshots/06-segmentation_floyd_steinberg.webp) |
