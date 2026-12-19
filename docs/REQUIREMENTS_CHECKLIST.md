# PRISM – Requirements checklist

Source of truth: the project-requirements image (15 marks: GUI 5 · techniques 5 · discussion 5).
Lab material supplied: **Lab 01, 02, 03, 04, 05, 07, 08, 09** (PDF). **Lab 06 was not supplied** – nothing
required by the image was missing without it (see "Missing / assumptions").

Status legend – **Unit** = numerical test in `tests/test_algorithms.py`; **GUI** = driven through the real
window in `tests/test_gui.py` (gray, RGB and binary input images, all 27 operations).
Last full run: **54 passed, 1 skipped** (the skipped one only saves screenshots and needs `PRISM_VISIBLE=1`).

| # | Required technique | Lab | PRISM module → GUI location | Unit | GUI | How it was verified |
|---|---|---|---|---|---|---|
| 1 | Loading / displaying / saving images | 01, 02 | `image_basics.load_image/save_image` → toolbar **Open / Save**, image cards | ✅ | ✅ | PNG round-trip for binary, gray and RGB; corrupted file → warning dialog (no crash); save without extension → `.png` |
| 2 | Binary / grayscale / RGB images | 01, 02 | `image_kind`, `rgb_to_gray_average`, `rgb_to_gray_weighted`, `gray_to_binary` → *Image Basics ▸ Image type* | ✅ | ✅ | Average and weighted conversion compared with the lab's literal pixel loop; no uint8 overflow (255,255,255 → 255); threshold edge cases |
| 3 | RGB channel extraction | 02 | `extract_channel`, `tint_channel` → *Image Basics ▸ RGB channel* | ✅ | ✅ | Each channel equals `img[:,:,c]`; gray input gives a clear error message |
| 4 | Addition | 03 | `point_ops.addition` → *Point ▸ Addition* | ✅ | ✅ | Hand matrix `[0,100,200,255]+100` → clipped; equals lab loop |
| 5 | Subtraction | 03 | `subtraction` → *Point ▸ Subtraction* | ✅ | ✅ | clipped at 0; equals lab loop |
| 6 | Multiplication | 03 | `multiplication` → *Point ▸ Multiplication* | ✅ | ✅ | clipped at 255; negative constant rejected |
| 7 | Division | 03 | `division` → *Point ▸ Division* | ✅ | ✅ | `int(x/C)`; **C = 0 shows "Division by zero is not allowed"** |
| 8 | Complement | 03 | `complement` → *Point ▸ Complement* | ✅ | ✅ | `255-x`; applying twice returns the original; saved file checked |
| 9 | Brightness adjustment | 03 | `brightness` → *Point ▸ Brightness* (−255…+255) | ✅ | ✅ | signed add with clipping both ends |
| 10 | Histogram computation | 04 | `histogram.compute_histogram` → *Histogram ▸ Histogram* + histogram panel | ✅ | ✅ | equals the lab's `histogram[intensity] += 1` loop; sum = pixel count; RGB shows 3 channel curves |
| 11 | Image blending | 04 | `blend` → *Histogram ▸ Blending* | ✅ | ✅ | `min(a+b,255)`; second image resized/converted (gray↔RGB); missing 2nd image → message |
| 12 | Weighted blending | 04 | `weighted_blend` → *Histogram ▸ Weighted blend* | ✅ | ✅ | equals lab's 0.6/0.4 triple loop on RGB |
| 13 | Histogram stretching | 05 | `histogram_stretch` → *Histogram ▸ Stretching* | ✅ | ✅ | equals the lab function; flat image (I_max = I_min) handled without division by zero |
| 14 | Mean filter | 07 | `neighborhood.mean_filter` → *Neighbourhood ▸ Mean* | ✅ | ✅ | equals lab loops for zero-padding (same size) and no-padding (size−2) |
| 15 | Median filter | 07 | `median_filter` → *Neighbourhood ▸ Median* | ✅ | ✅ | same as above; known 3×3 example |
| 16 | Minimum filter | 07 | `min_filter` → *Neighbourhood ▸ Minimum* | ✅ | ✅ | same as above |
| 17 | Maximum filter | 07 | `max_filter` → *Neighbourhood ▸ Maximum* | ✅ | ✅ | same as above |
| 18 | Convolution | 08 | `spatial_filtering.convolve` → *Spatial ▸ Convolution* (presets + editable 3×3 grid) | ✅ | ✅ | identity kernel = input; hand value for a zero-padded corner; sharpen clips instead of wrapping; invalid kernel text → message |
| 19 | Average smoothing | 08 | `average_kernel`, `average_smoothing` → *Spatial ▸ Average smoothing* (3…35) | ✅ | ✅ | within ±1 grey level of the lab's float32 loop for 3×3 and 7×7; flat image stays flat |
| 20 | Gaussian smoothing | 08 | `gaussian_kernel`, `gaussian_smoothing` → *Spatial ▸ Gaussian smoothing* | ✅ | ✅ | kernel equals the lab's `gauusian_filter` formula (atol 1e-7); output within ±1 of lab loop |
| 21 | Salt & pepper noise generation | 08 | `restoration.add_salt_pepper` → *Restoration ▸ Add noise* | ✅ | ✅ | only 0/255 are introduced; ratio 0 → unchanged; input not modified; RGB pixels turn fully white/black |
| 22 | Salt & pepper noise removal | 08 | `remove_salt_pepper` (median) + `snr` → *Restoration ▸ Remove noise* | ✅ | ✅ | SNR improves by > 5 dB on the camera image; SNR matches the lab formula; GUI chain *Add → Remove* improves SNR |
| 23 | Dilation | 08 | `morphology.dilation` → *Morphology ▸ Dilation* | ✅ | ✅ | hand example (single pixel → 3×3 block); **identical to `skimage.morphology.dilation`** for SE 3/5/7 on gray and binary images |
| 24 | Erosion | 08 | `erosion` | ✅ | ✅ | hand example; identical to skimage; image border does not erode |
| 25 | Opening | 08 | `opening` | ✅ | ✅ | removes a 1-px speck; identical to skimage |
| 26 | Closing | 08 | `closing` | ✅ | ✅ | fills a 1-px hole; identical to skimage |
| 27 | Otsu thresholding | 09 | `segmentation.otsu_threshold/otsu_segmentation` → *Segmentation ▸ Otsu* + red T line on histogram | ✅ | ✅ | **same T as `skimage.filters.threshold_otsu` on 9 different images**; bimodal hand example; single-level image does not crash |
| 28 | Floyd–Steinberg dithering | *not in labs* | `segmentation.floyd_steinberg` → *Segmentation ▸ Floyd–Steinberg* | ✅ | ✅ | output only 0/255; mean brightness preserved (±4); 2-pixel hand example `[100,100] → [0,255]`; gradient ramp gets denser white to the right |
| 29 | Functional, presentable GUI | – | `gui/*` | – | ✅ | all controls reach an algorithm (27/27 operations run on 3 image types); screenshots in `tests/screenshots/` reviewed; real launch of `main.py` verified |
| 30 | Original + processed side by side | – | two `ImageCard`s | – | ✅ | both always visible; *Use as input* / *Reset to original* for chaining |

### Explicitly excluded (as instructed)
Image solarization (Lab 03 §1.4), standalone background/image subtraction (Lab 04), Canny edge detection (Lab 09).
No AI, database, authentication or external API exists in the code.

### Missing / assumptions / unverified
* **Lab 06 PDF was not supplied.** All eight required topics are covered by Labs 01–05 and 07–09, so no feature depended on it.
* **Lab source code files were not supplied** (only PDFs). Algorithms were taken from the code printed in the PDFs.
* The lab calls library functions for Otsu (`filters.threshold_otsu`) and morphology (`morphology.dilation …`). The
  instructions say to follow the labs "including built-in functions where demonstrated", but PRISM writes these
  algorithms out in NumPy (so they can be explained) and *proves* they are identical to the library results (tests above).
* Lab 07's min-filter demo calls `median_filter` by mistake (`min_img = median_filter(salted_img, False)`); PRISM uses the real minimum.
* **Not verified:** no human click-through of the GUI by me – the GUI was verified by automated tests that drive the real
  widgets, by screenshots, and by launching `main.py`. Mouse dragging of sliders and native file dialogs were not exercised
  automatically (the dialog code paths call the same `load_path` / `save_to` functions that are tested).
* Tested only on Windows 11 / Python 3.13 / PySide6 6.12. Performance: 12-megapixel images work, but large kernels
  (e.g. 15×15 Gaussian) take ≈1–3 s and 7×7 median ≈9 s; typical 0.3–2 MP images are near-instant.

### Deliberate differences from the lab code (all documented in the discussion guide)
1. Pixel loops → vectorised NumPy with identical formulas (results compared with the literal loops).
2. Otsu output uses `img > T` (lab: `img >= T`) – the lab rule turns a two-level image completely white.
3. Convolution rounds to nearest and clips to 0–255 (lab: `astype(uint8)` truncation, which can wrap for negative/overflowing sums).
4. Gaussian kernel can be normalised (sum = 1, default); unticking gives the raw lab formula.
5. Extra border modes (replicate edges) next to the lab's zero padding / no padding.
6. Gray-only operations on RGB input first convert with the Lab 02 weighted formula (0.3, 0.59, 0.11).
