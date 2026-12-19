# PRISM – Discussion guide

How to read this: for every technique you get **idea → formula → how PRISM implements it → parameters → what you should see**,
plus the questions an examiner is most likely to ask. File names refer to `algorithms/`.

General conventions (say this first)
* An image is a NumPy array: `(H, W)` for gray/binary, `(H, W, 3)` for RGB, `uint8` = 0…255. Binary images store 0 and 255.
* **Overflow:** `uint8` wraps (`200 + 100 = 44`). Every calculation is done in `int32` / `float64`, then clipped to 0…255 and cast back
  (the lab does the same with `int(pixel)` and `min(…,255)` / `max(…,0)`).
* **Loops vs NumPy:** the lab loops over every pixel in Python (slow). PRISM does the *same arithmetic* on whole arrays
  (e.g. "add the 9 shifted copies of the image" instead of "for i, for j, read 9 neighbours"). Tests compare both on random images.
* **GUI ↔ algorithms separation:** `algorithms/` has no GUI import; `gui/operations.py` lists, for each operation, its parameters and the function to call.

---
## 1. Image basics (Lab 01, 02) – `image_basics.py`
| Topic | Explanation |
|---|---|
| Binary | only 2 values (0 / 255). Made by thresholding: `255 if gray >= T else 0` (parameter: threshold, default 128). |
| Grayscale | 1 channel, 0 = black … 255 = white. From RGB with **average** `int((R+G+B)/3)` or **weighted** `0.3R + 0.59G + 0.11B` (eye is most sensitive to green). |
| RGB | 3 channels. `image[:, :, 0/1/2]` = R/G/B. |
| Channel extraction | the app can show a channel as gray intensity or tinted in its own colour (like `cmap='Reds'`). Gray input → error message (no channels). |
| Load/save | Pillow reads the file → NumPy; RGBA/palette/16-bit are converted to 8-bit RGB/gray. Saving uses the file extension to pick the format. |

*Q: Why cast to int before summing?* `255+255+255` overflows `uint8`; the lab comment says the result "appears as noise".
*Q: Why weighted gray looks better than average?* Green contributes more to perceived brightness.

## 2. Point operations (Lab 03) – `point_ops.py`
A point operation uses only the pixel's own value: `y = f(x)`.
| Operation | Formula | Effect | Parameter |
|---|---|---|---|
| Addition | `y = min(x + C, 255)` | brighter | C 0…255 |
| Subtraction | `y = max(x − C, 0)` | darker | C 0…255 |
| Multiplication | `y = min(x · C, 255)` | brighter, more contrast | C 0…5 |
| Division | `y = int(x / C)` | darker | C > 0 (**C = 0 is rejected: division by zero**) |
| Complement | `y = 255 − x` | negative | – |
| Brightness | `y = clip(x + Δ, 0, 255)` | Δ > 0 brighter, Δ < 0 darker | Δ −255…255 |
*Q: difference between addition and multiplication?* Adding shifts all intensities equally (washes out); multiplying stretches differences (black stays black).
*Q: why clip?* values outside 0…255 are not valid 8-bit pixels; wrapping would make bright pixels dark.

## 3. Histogram processing (Lab 04, 05) – `histogram.py`
* **Histogram** `h[k]` = number of pixels with grey level k (256 bins). Implemented with `np.bincount` (same result as the lab's loop `histogram[intensity] += 1`). Narrow histogram = low contrast; peaks left = dark image. RGB images show three curves.
* **Blending** `out = min(img1 + img2, 255)`. The 2nd image is resized (bilinear) to the 1st and converted gray↔RGB if needed. Bright areas saturate.
* **Weighted blending** `out = w1·img1 + w2·img2` with `w2 = 1 − w1` in the GUI (lab example 0.6 / 0.4). Looks like a cross-fade; w1 = 1 → only image 1.
* **Stretching** `new = (p − I_min) · 255 / (I_max − I_min)`. Finds the darkest/brightest pixel and linearly maps that range onto 0…255. Expected: histogram spreads over the whole axis, contrast rises (use `camera_lowcontrast.png`). If `I_max = I_min` the image is flat → returned unchanged (no division by zero). For RGB, global min/max over all channels keep the colours balanced.
*Q: does stretching create new information?* No – gaps appear between histogram bars (comb shape); it only spreads the existing levels.
*Q: stretching vs equalisation?* Stretching is linear; equalisation (not required) uses the cumulative histogram.

## 4. Neighbourhood operations (Lab 07) – `neighborhood.py`
Each output pixel is computed from its `n×n` window (lab: 3×3; PRISM: 3, 5, 7).
| Filter | Rule | Best for |
|---|---|---|
| Mean | `sum(window) // n²` | smoothing (blurs edges) |
| Median | middle of the sorted window (`sorted[n²//2]`, index 4 for 3×3) | salt & pepper, keeps edges |
| Minimum | smallest value | removes **salt** (white dots); erodes bright areas |
| Maximum | largest value | removes **pepper** (black dots); grows bright areas |
**Border handling** (lab `zero_padding` argument): *zero padding* → same size, border gets darker for mean; *no padding* → output is `n−1` pixels smaller; *replicate edges* (extra) → copies edge pixels.
Implementation: build the `n²` shifted views of the padded image; mean sums them, min/max use `np.minimum/np.maximum`, median stacks and sorts them.
*Q: why does median beat mean on salt & pepper?* An outlier (0 or 255) shifts the mean but never becomes the middle value.
*Q: why does min remove salt?* A white dot (255) is never the smallest in its window unless the whole window is white.

## 5. Spatial filtering (Lab 08) – `spatial_filtering.py`
* **Convolution:** slide a kernel `k` over the zero-padded image: `out(i,j) = Σ_u Σ_v k(u,v) · img(i+u, j+v)` (lab: `np.sum(window * filter)`; the lab does not flip the kernel). Result rounded and clipped to 0…255. PRISM loops over kernel positions (k² shifted additions); box and Gaussian kernels are separable so they use two 1-D passes (same result, faster).
* **Average smoothing:** kernel of ones divided by `n²`. Larger n = stronger blur (3, 7, 35 in the lab).
* **Gaussian smoothing:** `G(x,y) = 1/(2πσ²) · exp(−(x²+y²)/(2σ²))`, x,y from −m…m, m = n//2. Parameters: size n and σ (lab: 7×7, σ = 2). "Normalise" divides by the sum so brightness is preserved (the lab 3×3 kernel `[[1,2,1],[2,4,2],[1,2,1]]/16` is normalised; the raw formula sums to ≈0.85 for 7×7, σ = 2, so the image gets darker).
* Presets in the convolution tool: identity (output = input), box blur, Gaussian 3×3, sharpen (`[[0,−1,0],[−1,5,−1],[0,−1,0]]`, shows why clipping matters).
*Q: Gaussian vs average?* Gaussian weights the centre more → smoother, less blocky blur. *Q: effect of σ?* larger σ → wider bell → stronger blur (for a fixed size, very large σ approaches a box filter).
*Q: convolution vs correlation?* True convolution flips the kernel; for the symmetric kernels used here the results are identical.

## 6. Image restoration (Lab 08) – `restoration.py`
* **Noise model:** salt = white (255) and pepper = black (0) isolated pixels. Lab algorithm: `num = int(ratio · H·W)`; choose `num` random positions → 255, then `num` random positions → 0 (positions can repeat, pepper is applied last). Parameter: ratio (lab 0.2; GUI 0…0.5). Expected: ~2·ratio of the pixels are damaged (a bit less because of repeats). RGB images: whole pixel becomes white/black.
* **Removal:** median filter (3×3 default, 5/7 optional). Expected: noise disappears, small details slightly softened.
* **SNR** `10·log10( Σ I² / Σ (I − K)² )`, I = clean image, K = restored/noisy. Higher = closer to the original. The panel shows the SNR before and after restoration.
* Workflow in the app: *Add noise* → *Remove noise* (works on the generated noisy image; you can change size/border and watch SNR).
*Q: restoration vs enhancement?* Restoration tries to recover the original; enhancement only makes it look nicer.
*Q: what if noise is 50 %?* A 3×3 median fails when more than 4 of 9 pixels are corrupted – use a larger window.

## 7. Morphological operations (Lab 08) – `morphology.py`
Structuring element (SE) B = square of ones (lab 5×5; PRISM 3…15). Works on grayscale (max/min over the window) – on binary images this is the classic set dilation/erosion.
| Operation | Definition | Effect |
|---|---|---|
| Dilation `A ⊕ B` | max under B | bright regions grow, small dark holes disappear |
| Erosion `A ⊖ B` | min under B | bright regions shrink, small bright specks disappear |
| Opening | erosion then dilation | removes small bright noise, keeps the size of big objects |
| Closing | dilation then erosion | fills small dark holes/gaps |
Border: outside pixels count as 0 for dilation and 255 for erosion so the image border is not eaten away (this is what `skimage.morphology` does – outputs are identical, see tests). Modes: *Grayscale* or *Binary* (threshold first). RGB input is converted to gray first (lab uses `as_gray=True`).
*Q: why is opening not the identity?* After erosion removes small objects, dilation cannot bring them back. *Q: is opening idempotent?* Yes – applying it twice changes nothing more.

## 8. Image segmentation (Lab 09 + standard algorithm) – `segmentation.py`
**Otsu thresholding** – find T automatically that best separates dark and bright pixels.
1. histogram → probabilities `p(k)`;
2. for every T: `w0 = Σ_{k≤T} p(k)`, `w1 = 1 − w0`, class means `μ0, μ1`;
3. between-class variance `σ_b²(T) = w0 · w1 · (μ0 − μ1)²`;
4. choose T with the largest `σ_b²` (equivalent to minimising the within-class variance).
Output: white where `img > T`. **Difference from the lab:** the lab writes `img >= T`; but T is the last level of the dark class (same value skimage returns), so `>` is the consistent rule. They differ only for pixels exactly equal to T; `>=` fails on images that have only two grey levels (everything turns white – found by the tests). The histogram panel draws T as a red line. RGB is converted to gray first (the lab warns that Otsu is for grayscale).
*Q: when does Otsu fail?* Unimodal histograms, very different class sizes, uneven illumination.

**Floyd–Steinberg dithering** (not in the labs – standard algorithm). Converts gray → pure black/white while keeping the *impression* of grey levels.
For each pixel scanning left→right, top→bottom: `new = 255 if old ≥ T else 0`; `error = old − new`; add the error to unprocessed neighbours:
```
              [ x ]   7/16
   3/16       5/16    1/16
```
(weights sum to 1 so the average brightness is preserved). Parameter: threshold (default 128). Expected: a halftone-like black/white picture whose mean brightness equals the input's (shown in the info box). Compare with Otsu: Otsu gives hard regions, dithering gives texture that mimics grey.
*Q: why scan order matters?* The error only goes to pixels that have not been quantised yet. *Q: why not just threshold at 128?* Large smooth areas would lose all gradation.

---
## Likely "explain your GUI" questions
* *Where is the logic?* `algorithms/` (pure NumPy); `gui/operations.py` maps every control to a function; `gui/control_panel.py` builds the sliders from that list; `gui/main_window.py` runs operations in a background thread (`QThreadPool`) so big images do not freeze the window.
* *How do you handle errors?* Algorithms raise `ValueError` with a readable message; the window shows it in the red panel (division by zero, missing 2nd image, RGB channel on gray, invalid kernel, window larger than the image, bad file).
* *How did you test?* `python -m pytest tests -v`: tiny matrices computed by hand, the literal lab loops as reference, skimage cross-checks for Otsu/morphology, and a GUI test that executes every operation on gray, RGB and binary images.
