# Gole ML — TinyML Recognition on a Small Device (Q2)

## [Gole Studio 1.2 for Android](https://github.com/Chandru2600/gole-ml-genai-tinyml-recognition-small-device/tree/main/studio)

Try the offline Android app with the parcel reader, TinyML benchmark, automatic photo cropping and writing pad. The original benchmark project remains in `android/`. [Installation and source code](https://github.com/Chandru2600/gole-ml-genai-tinyml-recognition-small-device/tree/main/studio).

## Dataset Preview

[10 INT8 glyph examples and a runnable prediction script](sample_dataset/README.md)

## Overview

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
measurement exists yet. In the V2 cycle (2026-12-25) the Android
debug APK **was built** (JDK 17, Gradle 8.7 wrapper, SDK 34;
19,298,771 bytes, SHA-256 in `android/README.md`; 7/7 host unit tests
pass) and the ESP32-S3 firmware **was compiled** (ESP-IDF v5.3.2,
esp-tflite-micro 1.4.4; binary 375,376 bytes). Neither has run on a
physical phone/board, and no emulator run was attempted (no
`/dev/kvm` in the sandbox). Every latency or throughput number here
is **host-measured** on the development CPU and labelled as such;
host numbers are not small-device numbers and must not be quoted as
such. The tensor-arena figure is a calculated estimate, not a
measurement. Device claims require running the app/firmware on real
hardware and committing the exported log.

## Architecture and results

![TinyML deployment flow](assets/architecture.png)

![Float32 vs int8 size and accuracy](assets/q2_quantisation.png)

## AI assistance disclosure

I directed the project development, defined the requirements, reviewed experimental results and guided improvements. I used AI tools (Muse, Meta) to assist with technical decisions, implementation, testing and documentation. Host testing with ChatGPT verified the bundled INT8 model on all 10 stored glyphs.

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
python scripts/make_test_assets.py            # stored/extra glyphs + ESP32 test image
python scripts/make_cross_platform_vectors.py # tests/cross_platform_vectors.json
python scripts/benchmark_host.py              # host latency rerun, raw samples saved
python tests/test_cross_platform.py           # contract tests (no TF needed)
```

`scripts/train_q2.py` optionally loads `models/gole_two_head.keras`
(the wider main model, not bundled; produced by
`notebooks/train_on_colab.ipynb`) for comparison — absent, that config
is recorded as skipped. See `models/README.md`. Every script accepts
`--help` and exits with setup instructions (no traceback) when its
external inputs (dataset/font/TensorFlow) are missing. Full test suite:
`python -m pytest tests -v`. Android preprocessing now matches training
(ink-bbox crop + invert ink=1; V1 mismatch fixed in V2).

## Repository structure

```
android/        offline Kotlin TFLite benchmark app (APK built V2, not run on device)
docs/           architecture.md (quantisation, host vs device, status)
embedded/       ESP32-S3 TensorFlow Lite Micro firmware (compiled V2, not flashed/run)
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
(1.52x smaller, a **34.14% size reduction**). Input and both output tensors verified int8 - genuine
full-integer inference, no float fallback. Same held-out sets:
font test (n=2,000) float32 99.90% vs int8 99.85%; Kaggle photo test
(n=256) both 98.83%. Quantisation cost: 0.05 percentage points.
Note on output order: RAW interpreter order is index 0 = modifier,
index 1 = main; sorting by tensor name (or signature names
output_0/output_1) gives [main, modifier] instead. Deployment code
uses the raw order; metrics entries listing `output_order` use the
sorted order — see `output_order_clarification` in
`results/q2_metrics.json`. Input scale 0.003921568859368563,
zero-point -128, ink=1; outputs scale 0.00390625, zero-point -128.

### Host benchmark (development CPU, NOT a small device)

V1: 500 runs after 50 warm-up, 4 threads, single glyph: float32 mean
0.196 ms / median 0.068 ms / p95 0.141 ms (~5,099 glyphs/s); int8 mean
0.316 ms / median 0.113 ms / p95 0.272 ms (~3,165 glyphs/s).
V2 rerun (raw samples in `results/host_benchmark_raw.json`, shared
sandbox host): 4-thread median float32 0.045 ms vs int8 0.050 ms,
p95 0.306 vs 0.126 ms, mean 0.196 vs 0.189 ms; 1-thread median
0.042 vs 0.052 ms, p95 0.074 vs 0.070 ms. Means are dominated by
scheduling outliers (max 55-62 ms, ~1000x the median; mean/median
ratio 3.8-4.3 at 4 threads; 5-8% of samples >3x median), so the
median is the robust figure and it agrees with V1's direction: int8
is slower on this x86 host. Why: float kernels use mature SIMD FMA
paths, while int8 conv/depthwise on tiny 32x32 tensors pays
requantisation/kernel overhead with no int8 acceleration path in use,
and 4-thread synchronisation dwarfs the tiny ops (1-thread p95 is far
cleaner). The int8 benefit is size (-34.14%) and MCU suitability
(esp-nn int8 SIMD on ESP32-S3) — the latter still unmeasured.
Calculated tensor-arena planning estimate: 42,048 bytes including
model bytes (21,504 bytes activations); calculated, not measured,
and weights are not part of the on-device arena.

### Physical-device benchmark (BLOCKED)

No microcontroller, Raspberry Pi or authorised Android device was
available, so nothing was measured on a physical device. What V2 did
complete: the Android debug APK builds (19,298,771 bytes, SHA-256
`d876174ce3d620c97345bc842bdc9968d0e7b23df8374ad1c7a3cb9046a82c75`,
7/7 host unit tests pass against 20 cross-platform vectors) and the
ESP32-S3 firmware compiles (ESP-IDF v5.3.2, esp-tflite-micro 1.4.4,
binary 375,376 bytes, SHA-256
`d3f32f1278c5e5135b69a97abbe52309e09f78ebcec61c86b33b0e0f6ef1d419`).
No emulator run (no `/dev/kvm`); emulator/host-stub results would not
count as device measurements anyway. Free cloud-device options were
researched in `results/device_testing_options.md`; all need an
account that was not authorised. Host numbers above must not be
extrapolated to a microcontroller. Next step with hardware: install
the APK on any Android phone / flash the firmware to an ESP32-S3
board, run the stored-image benchmark, commit the exported JSON /
serial log with the exact device model.

## Limitations

- No physical-device latency, memory, or accuracy measurement exists
  yet (see Objective). Cloud-device or emulator runs, if ever used,
  must be labelled as such and never as microcontroller results.
- Int8 quantisation may cost accuracy; the float-vs-int8 comparison on
  identical held-out sets is the evidence and must be read from the
  actual metrics file.
- Android preprocessing matches training (ink-bbox crop, square pad,
  resize, invert ink=1) with bilinear resize vs Python LANCZOS, so
  on-device inputs are close to but not pixel-identical to the Python
  reference. Camera captures assume a single glyph filling the frame
  (no scene segmentation).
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
