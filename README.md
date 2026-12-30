# Negative_Film_inverse

An end-to-end, calibration-free RAW negative inversion pipeline for **color (C-41)** and **black-and-white silver** camera scans.

It converts camera-scanned RAW negatives directly into calibrated optical density and full-resolution, color-managed sRGB prints—without requiring pre-calibrated scanner profiles, manual border cropping, or per-stock guessing.

## Highlights

- **Stage 1 — Multi-sensor, multi-format preprocessing (`raw_io.py`, `geometry.py`, `preprocess.py`)**
  - Supports **2×2 RGB Bayer** (`ARW`, `NEF`, `CR2`, `CR3`, `DNG`, `ORF`, `RW2`, etc.) and **6×6 Fujifilm X-Trans** (`RAF`), using the visible CFA origin and per-photosite black-floor/saturation censoring.
  - Automatic format detection (`auto`, `135`, `645`, `6x6`, `6x7`, `6x17`/`617`, `4x5`, `generic`), landscape & portrait framing, ±5° deskew, 4-sided holder/aperture detection, adjacent-frame exclusion, perforation awareness, opaque corner-notch and bare light-pad trimming.
  - Per-frame & acquisition-isolated 6-term quadratic flat-field calibration from unexposed film rebate (`-log10(T)` in linear sensor RGB) with visual QA contact sheets (`raw_overlay`, `cropped_upright`, `edge_audit_24`).
  - Automatic clear-base B&W detection (`bw=True`) alongside orange/light-mask C-41 negatives (no hardcoded orange-mask cutoff).
- **Stage 2 — Adaptive inversion & photographic rendering (`optics.py`, `inference.py`, `display.py`, `kernel.cpp`)**
  - **Adaptive roll-level zero-point & slope inference**: blind density-line + Schur-complement roll pooling with zero uncalibrated fixed stock/scanner origin drag.
  - **Generic C-41 dye crosstalk unmixing**: neutral-preserving polynomial correction with `white_led`, `rgb_led`, `status_m`, and `auto` scanner modes (`c41_generic` population average or any bundled film stock).
  - **Two built-in display looks** (identical Stage 1, unmixing, and calibration; exact `max_abs_diff = 0` parity between tiled NumPy and optional C++ OpenMP kernel):
    - **`--look film` (default)**: softer photographic print curve (`contrast = 1.22`), smooth finite-slope exposure through clear film (white balance applied before the neutral `F0` continuation so dark shadow colors never reverse under strong WB), preserved dark shadow chromaticity, subtle print D-max reflectance floor (`0.0035`) with no harsh black-point crush, and a near-base-weighted clear-film exposure safeguard.
    - **`--look v5`**: punchier high-contrast rendering (`contrast = 1.55`, `floor = 0`, black-point veil subtraction) with crisp deep blacks for night flash and a quintic peak-dye near-D-min chroma taper.
  - **OKLab constant-hue highlight rolloff**: smooth desaturation toward display white with monotonic luminance and exact neutral axis.

## Installation

Python 3.10+ is required.

```bash
git clone https://github.com/yfangz22/Negative_Film_inverse.git
cd Negative_Film_inverse
pip install -e .

# Optional: include 16-bit / 32-bit TIFF export support
pip install -e ".[tiff]"
```

### Optional C++ OpenMP acceleration

The renderer runs out of the box in pure tiled NumPy. For faster full-resolution rendering, compile the optional C++ kernel once and point `V5_KERNEL` to it:

```bash
bash scripts/build_kernel.sh
export V5_KERNEL="$PWD/kernel.so"
```

> **Tip for Fujifilm X-Trans repeatability:** Set `OMP_NUM_THREADS=1` when invoking the CLI if you want bit-identical repeat LibRaw X-Trans decodes across runs (frame-level parallelism is handled via `--workers`).

## CLI Usage

Invert a folder of RAW scans (default `--look film`, `--mode roll`, `--format auto`, `--scanner auto`):

```bash
film-invert invert /path/to/raws --out /path/to/prints --strict
```

You can also invoke the package directly with `python -m v5_pipeline ...`.

### Common options

```bash
# Punchier high-contrast v5 look
film-invert invert /path/to/raws --out /path/to/prints_v5 --look v5

# Explicit narrowband RGB LED backlight, 180-degree display rotation, plus 16-bit sRGB TIFFs
film-invert invert /path/to/raws --out /path/to/prints \
  --scanner rgb_led --rotate 180 --tiff --jpeg-quality 92

# Preserve ambient light color (e.g. sunsets, tungsten) using the shared roll anchor
film-invert invert /path/to/raws --out /path/to/prints --wb as_lit

# Fit all batch JPEGs into a total decimal MB budget (fixed full resolution)
film-invert invert /path/to/raws --out /path/to/prints --target-mb 15.0

# Stage 1 only: prepare, audit, and export float32 optical density
film-invert prepare /path/to/raws --out /path/to/prep --format auto
film-invert check /path/to/prep
film-invert export-density /path/to/raws --prep /path/to/prep --out /path/to/densities --fmt npy --scale 1
```

Key flags for `invert`:
- `--look {film,v5}`: display rendering (`film` default, or `v5`).
- `--format {auto,135,645,6x6,6x7,6x17,617,4x5}`: film format hint (`auto` default).
- `--scanner {auto,white_led,rgb_led,status_m}`: backlight spectral model (`auto` default; pass `rgb_led` explicitly when using a white-balanced narrowband RGB LED).
- `--stock NAME`: film profile stem from `v5_pipeline/data/spektrafilm/` (default `c41_generic`).
- `--mode {roll,auto}`: roll-level pooling (default `roll`) or independent per-frame fits (`auto`).
- `--wb {auto,as_lit}`: per-frame adaptive WB (default `auto`) or shared roll anchor (`as_lit`).
- `--bw`: force silver B&W rendering on every frame (clear-base B&W negatives are also detected automatically).
- `--rolls FILE`: optional JSON roll metadata (`rolls` array with `name`, `stems` or `start`/`end`, and optional `scanner`, `stock`, `session`, `rotate`, `rotate_overrides`, `flip_stems`).
- `--rotate {0,90,180,270}` and `--flip`: viewing orientation applied once after rendering.
- `--jpeg-quality N` (default `92`), `--target-mb FLOAT`, `--tiff`, `--workers N` (default `4`), `--no-sheets`, `--strict`.

Each inversion output directory receives:
- One ICC-tagged sRGB JPEG per frame (plus optional 16-bit sRGB TIFF with `--tiff`),
- `sheet.jpg` overview contact sheet,
- `calibration.json` with per-frame calibration, metering, and look metadata,
- `prep/` containing `manifest.json`, `sites.npz`, `review.md`, and Stage 1 QA contact sheets (`raw_overlay_*.jpg`, `cropped_upright_*.jpg`, `edge_audit_24.jpg`).

## Python API

```python
import v5_pipeline as fp

# End-to-end batch inversion (default look="film"; pass look="v5" for punchier contrast)
report = fp.invert_batch("/path/to/raws", "/path/to/prints", workers=4)

# Or run Stage 1 / Stage 2 step-by-step
manifest = fp.load_manifest("/path/to/prints/prep")
model = manifest["frames"]["frame_01"]
grid = fp.survey_grid(fp.load_density("/path/to/raws/frame_01.ARW", model, scale=1))
full_d = fp.load_density("/path/to/raws/frame_01.ARW", model)  # float32 HxWx3, scale=2 (Bayer) or 3 (X-Trans)

fits = fp.infer_roll([grid], scanner="auto", rebate=[model["base_center_dn"]], bw=model["bw"], block=1)
rgb16, meter = fp.render_density(full_d, fits[0], look="film")
```

## Architecture

1. **`raw_io.py`**: Visible-origin Bayer (`2×2`, `scale=2`, AHD) and Fujifilm X-Trans (`6×6` period / `3×3` cell, `scale=3`, native LibRaw demosaic) linear decoding, per-photosite floor/saturation censoring, and TIFF/LibRaw EXIF fallback.
2. **`geometry.py` & `preprocess.py`**: Opposing-rim plateau estimation, 4-sided holder & gate-line consensus, contiguous rebate harvesting, acquisition/session-isolated 6-term & normalized-radial flat-field calibration, single-resample deskewed `-log10(T)` extraction, and border QA.
3. **`optics.py` & `inference.py`**: Population C-41 spectral dye unmixing, blind density-line evidence, and Schur-complement roll pooling (automatically partitioned by B&W/color, roll/session/date, scanner, and stock in `invert.py`).
4. **`display.py` & `kernel.cpp`**: Exposure reconstruction, closed-loop `[p0.1, p50, p90, p99.5]` + clear-film metering, OKLab constant-hue gamut mapping, and bit-identical C++ OpenMP acceleration.

## Credits & Licenses

- **Code (`v5_pipeline/*.py`, `v5_pipeline/kernel.cpp`, `scripts/`)**: Licensed under the **MIT License** (see [LICENSE](LICENSE)).
- **Colorimetry data (`v5_pipeline/data/colorimetry/`)**: Derived from [colour-science](https://github.com/colour-science/colour), licensed under the **BSD-3-Clause License** (see [COLOUR_SCIENCE_LICENSE.txt](v5_pipeline/data/colorimetry/COLOUR_SCIENCE_LICENSE.txt)).
- **Film spectral profiles (`v5_pipeline/data/spektrafilm/`)**: Derived from [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea Volpato, licensed under **CC BY-SA 4.0** (see [SPEKTRAFILM_LICENSE.txt](v5_pipeline/data/spektrafilm/SPEKTRAFILM_LICENSE.txt)).
