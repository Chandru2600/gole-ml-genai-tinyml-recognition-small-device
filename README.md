# Gole ML — TinyML Recognition on a Small Device (Q2)

Shrink the Gole glyph recogniser for small-device deployment: compare
compact configurations, convert the chosen model to float32 and
full-integer int8 TensorFlow Lite, and provide Android and
microcontroller (TensorFlow Lite Micro) benchmark paths — with a strict
separation between host measurements and device measurements.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

## Objective

Recognise one Gole glyph (a decimal pair: main digit + modifier digit)
from a 32x32 grayscale crop, in a model small and integer-friendly
enough for a phone or microcontroller, and measure what quantisation
costs. Method and status detail: `docs/architecture.md`.

**Honest status on device measurement:** no physical-device
measurement exists yet. The Android app (`android/`) is code-complete
but was **never built or run** (no JDK/Android SDK on the authoring
machine, no APK), and the ESP32-S3 firmware (`embedded/`) was **never
compiled, flashed, or run** (no toolchain or board). Every latency or
throughput number produced by the training script is **host-measured**
on the development CPU and labelled as such; host numbers are not
small-device numbers and must not be quoted as such. A tensor-arena
figure in the script output is a calculated estimate, not a
measurement. Device claims require building the app/firmware, running
it on real hardware, and committing the exported log.

## AI assistance disclosure

This repository — code, Android/embedded skeletons, and documentation —
was prepared with AI assistance as part of the eSetu Gole ML
assessment. Sources cited: the official `@gole-number-system/gole-core`
package and GoleStandard fonts (eSetu Solutions,
https://www.esetu.in), the Kaggle Gole Numerals dataset
(https://www.kaggle.com/datasets/revelly/gole-numerals-dataset), and
the official TensorFlow Lite / TensorFlow Lite Micro documentation.
No device results were generated or estimated by AI; unmeasured
quantities are labelled unmeasured.

## Setup

Requires Python 3.10+ and Node.js/npm (for the official Gole package
and fonts). From the repository root:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
npm install @gole-number-system/gole-core
```

`npm install` creates `node_modules/`; the GoleStandard PUA font is
resolved from its `@esetu-solutions/gole-number-system-fonts`
dependency (or set `GOLE_PUA_TTF`). The font file is never bundled
here.

Dataset and fonts (neither is redistributed here):

```bash
python scripts/download_dataset.py   # Kaggle Gole Numerals -> data/
python scripts/download_fonts.py     # alternative: clone the fonts repo
```

The Kaggle download needs your own Kaggle account/API token, or a
manual zip download. Expected layout afterwards:
`data/kaggle/metadata.csv`, `data/kaggle/labels.csv`, and the dataset
image folders under `data/kaggle/`. Do not redistribute the dataset
(see Licence).

Optional Colab route: `notebooks/train_on_colab.ipynb` is an optional
GPU reproduction notebook. It was **not** used for the reported
results and no Colab training is claimed. Android/embedded builds need
their own toolchains (Android Studio / ESP-IDF); see `android/README.md`
and `embedded/README.md`.

## Commands

```bash
python tests/test_core.py        # core tests (no TensorFlow needed;
                                 #   TFLite checks skip if models absent)

python scripts/gen_glyphs.py     # glyph datasets -> data/*.npz
python scripts/train_q2.py       # compact models + float32/int8 TFLite
                                 #   -> models/, results/q2_metrics.json
```

`scripts/train_q2.py` also loads `models/gole_two_head.keras` (the
wider main model) for comparison; see `models/README.md` for the
expected model files and how the Android/embedded copies are made.
Before any device run, fix the Android preprocessing mismatch flagged
in `docs/architecture.md` (training uses ink = 1; the app currently
ships `INVERT = false`).

## Repository structure

```
android/        offline Kotlin TFLite benchmark app (not built/run yet)
docs/           architecture.md (quantisation, host vs device, status)
embedded/       ESP32-S3 TensorFlow Lite Micro firmware (not run yet)
models/         trained model location (README explains provenance)
notebooks/      optional Colab reproduction notebook (not used for results)
results/        metrics JSON from scripts; device-testing research note
scripts/        glyph generation, Q2 training/conversion, downloads
src/            common.py, model.py, gole_adapter.py
tests/          test_core.py + official gole-core test_vectors.json
```

## Results

All numbers below were measured on 2026-12-25 on the development host
(AMD EPYC 9D25, 4 vCPU allocated, Linux x86_64, TensorFlow 2.22.1);
full data in `results/q2_metrics.json`.

### Model comparison (host, measured)

| Configuration | Params | Font-synthetic test pair acc (n=4,200) | Kaggle photo test pair acc (n=256) |
|---|---|---|---|
| Two-head width 0.5 (chosen) | 6,116 | 99.86% | 98.83% |
| 100-way width 1.0 | 16,996 | 98.76% | 98.44% |
| Two-head width 1.0 | 19,700 | 99.00% | 99.61% |

The two-head factorisation (main=tens, modifier=units) beats the
100-way head at one third of the parameters.

### Float32 vs int8 TFLite (host, measured)

Full-integer quantisation (representative data from training split
only): float32 model 31,192 bytes, int8 model **20,544 bytes**
(1.52x smaller). Input and both output tensors verified int8 - genuine
full-integer inference, no float fallback. Same held-out sets:
font test (n=2,000) float32 99.90% vs int8 99.85%; Kaggle photo test
(n=256) both 98.83%. Quantisation cost: 0.05 percentage points.
Note: TFLite lists the modifier output first; deployment code in this
repo accounts for the reversed output order (verified from tensor
names) and inverts input so ink=1 as in training.

### Host benchmark (development CPU, NOT a small device)

500 runs after 50 warm-up, 4 threads, single glyph: float32 mean
0.196 ms / median 0.068 ms / p95 0.141 ms (~5,099 glyphs/s); int8 mean
0.316 ms / median 0.113 ms / p95 0.272 ms (~3,165 glyphs/s). Int8 is
slower on this x86 host (no int8 acceleration path used); the benefit
is size and MCU suitability. Calculated tensor-arena estimate:
42,048 bytes (calculated, not measured).

### Physical-device benchmark (BLOCKED)

No microcontroller, Raspberry Pi or authorised Android device was
available, and no Java/Android SDK exists in the build environment, so
the APK was not built and nothing was measured on a physical device.
Android app code (offline, stored-image + camera benchmark, JSON/CSV
export) and ESP32-S3 TensorFlow Lite Micro firmware with the real
int8 model header and a stored pair-42 test glyph are included and
ready to build/flash. Free cloud-device options were researched in
`results/device_testing_options.md`; all need an account/APK that was
not authorised/available. Host numbers above must not be extrapolated
to a microcontroller.

## Limitations

- No physical-device latency, memory, or accuracy measurement exists
  yet (see Objective). Cloud-device or emulator runs, if ever used,
  must be labelled as such and never as microcontroller results.
- Int8 quantisation may cost accuracy; the float-vs-int8 comparison on
  identical held-out sets is the evidence and must be read from the
  actual metrics file.
- Android preprocessing matches training inversion (ink=1) but does
  not yet do the ink-bounding-box crop/normalisation used in training;
  stored test images are already centred glyphs, camera captures will
  need that step before accuracy claims.
- Trained on printed glyphs only; handwritten Gole is out of scope
  here (see the Q3 repository).

## Licence

Original code in this repository: MIT (see `LICENSE`). The Gole
Number System, GoleStandard fonts, and symbol artwork are governed by
the Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) — keep font files
unmodified and keep the attribution line at the top of this README.
The Kaggle Gole Numerals dataset is not redistributed here; download
it under your own account and do not re-upload it or crops of it.
