# Architecture — Q2 TinyML Gole recognition on a small device

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

This document describes the model, the quantisation method, and —
critically — which measurements are host measurements and which would
require a physical device. It contains no measured results; numbers
belong in the Results section of the repository README and in
`results/*.json`, filled from actual runs.

## Model

One Gole glyph at a time: 32x32 grayscale input, ink = 1, background =
0 (`src/common.py:normalise_glyph`, identical in training and host
inference). The network (`src/model.py:build_two_head`) is a compact
CNN with depthwise-separable convolutions and global average pooling,
with two 10-way softmax heads — `main` (tens digit) and `modifier`
(units digit) — because a Gole glyph encodes a decimal pair. The pair
is derived as `10 * main + modifier`. `scripts/train_q2.py` compares a
narrower two-head configuration against a single 100-way-head baseline
(`build_100way`) and the wider main model, then converts the chosen
compact model to TensorFlow Lite.

Training data: glyphs rendered with the official GoleStandard PUA font
(`chr(0xE441 + pair)`) with synthetic variation, plus augmented glyphs
segmented from the Kaggle Gole Numerals dataset's photographed printed
sequences (official page splits kept; see `scripts/gen_glyphs.py`).

## Quantisation method

Conversion is done in `scripts/train_q2.py` with the TensorFlow Lite
converter, producing two files from the same trained compact model:

- `models/gole_tiny_float32.tflite` — plain float32 conversion.
- `models/gole_tiny_int8.tflite` — **full-integer (int8) post-training
  quantisation**: `Optimize.DEFAULT`, supported ops restricted to
  `TFLITE_BUILTINS_INT8`, and int8 inference input/output types, so
  activations as well as weights are int8 and the model can run on
  integer-only kernels (TensorFlow Lite Micro / NNAPI-style delegates)
  without float fallback.

### Representative dataset

Full-integer quantisation needs a representative dataset to calibrate
activation ranges. The script uses the first 1,000 font-rendered
training glyphs (`Xtr[:1000]`, float32, already normalised exactly as
at inference: 32x32, ink = 1) yielded one sample at a time. That is a
calibration set, not training data for the converter, and it must
match the deployment preprocessing or the calibrated ranges will be
wrong on device even if host accuracy looks fine.

Both TFLite files are evaluated in the script on the same held-out
sets (a fixed-seed subset of the font test split and the Kaggle test
split), with int8 inputs quantised using the model's own input
scale/zero-point, so float-vs-int8 accuracy differences are attributable
to quantisation rather than to different test data.

## Host measurements vs device measurements

These are different claims and must never be merged:

- **Host-measured** (what `scripts/train_q2.py` produces): model file
  sizes, parameter counts, held-out accuracy of the Keras/float32/int8
  models, and TFLite interpreter latency/throughput measured on the
  development machine's CPU. Host latency says nothing about latency
  on a phone or microcontroller — different CPU, clock, cache, memory
  bandwidth, and kernels.
- **Calculated estimates**: the tensor-arena figure in the script is an
  arithmetic estimate (model bytes plus largest activation maps), not
  a measured arena. It is a planning number only.
- **Device-measured** (not available at packaging time): latency,
  memory (PSS/arena actually used), and accuracy measured by running
  the model on physical hardware. No such numbers exist in this
  repository until the Android app or the embedded firmware below is
  built, run on a real device/board, and its exported log committed.

Any result quoted from this repo must say which of the three it is.

## Android path (`android/`)

An offline Kotlin benchmark app: loads `gole_int8.tflite` from assets,
reads tensor shapes/dtypes at runtime, benchmarks stored test images
(warmup + timed runs, preprocessing timed separately), can classify a
camera capture, and exports JSON/CSV with device model, Android
version, latency samples, and memory snapshots. Single-threaded CPU,
NNAPI off, as the reproducible baseline.

**Status: code complete, never built, never run.** The authoring
machine had no JDK/Android SDK/Gradle, so there is no APK and no
on-device number from this app. The model asset and test images are
not included (see `android/app/src/main/assets/README.md`); add the
real int8 model (renamed to `gole_int8.tflite`) and stored crops
before building. `results/device_testing_options.md` records free
physical-device testing routes that were researched but not used (no
APK, no authorised account).

**Preprocessing warning (must fix before any device run):** training
uses ink = 1 (dark glyph on light background is inverted in
`normalise_glyph`, after an ink-bounding-box crop and square pad).
The Android app currently ships with `INVERT = false` and plain
resize + luminance/255, i.e. ink near 0 and no bbox crop. That does
not match training. Set `INVERT = true` (and ideally add the same
bbox-crop/pad) in `MainActivity.kt`, record the change, and only then
trust on-device predictions. The same check applies to any stored
test images: they must be prepared with the training preprocessing.

## Embedded path (`embedded/`)

TensorFlow Lite Micro on ESP32-S3 (chosen over Arduino Nano 33 BLE
Sense for SRAM headroom, clock speed with esp-nn kernels, cost and
availability in India; trade-off: external camera needed for live
capture). ESP-IDF firmware runs inference from a stored test array,
with dtype/quantisation-aware input filling, warmup + timed `Invoke`
calls, and serial output of pair, latency, arena usage, and heap.
`embedded/scripts/model_to_header.py` converts a `.tflite` file to a C
array header.

**Status: not compiled, not flashed, not run.** No ESP-IDF toolchain
or board was available; `model_data.h` / `test_image.h` are explicit
placeholders and the tensor-arena size is an unverified estimate to be
shrunk to the measured `arena_used_bytes` after a real run. No latency,
arena, or accuracy figure in this repository comes from this firmware.

## Limitations

- No physical-device measurement exists yet (above). Host numbers are
  labelled host-measured wherever they appear.
- Int8 quantisation can cost accuracy, especially on glyph pairs whose
  modifier mark is small; the float-vs-int8 comparison on identical
  held-out sets is the evidence, and it must be read from the actual
  `results/q2_metrics.json`, not assumed.
- The recogniser is trained on printed glyphs; handwritten Gole is out
  of scope here (see the Q3 repository).
- Camera capture on device is a convenience path; the stored-image
  benchmark is the measurement path, because it removes camera and
  lighting variance from the latency/accuracy claim.

## AI assistance disclosure

This code and documentation were prepared with AI assistance as part of
the eSetu Gole ML assessment. Sources: the official
`@gole-number-system/gole-core` package and GoleStandard fonts
(eSetu Solutions), the Kaggle Gole Numerals dataset, and the official
TensorFlow Lite / TensorFlow Lite Micro documentation. No device
results were generated or estimated by AI; unmeasured quantities are
labelled as such.
