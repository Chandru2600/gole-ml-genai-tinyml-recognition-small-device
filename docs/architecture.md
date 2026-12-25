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
- **Device-measured** (still not available): latency, memory
  (PSS/arena actually used), and accuracy measured by running the model
  on physical hardware. The Android APK now builds and the ESP32-S3
  firmware build was attempted in V2 (see below), but nothing has run
  on a physical phone or board, so no such numbers exist in this
  repository until a real run's exported log is committed. Emulator
  and host-stub runs are neither host benchmarks nor device
  measurements and must be labelled as what they are.

Any result quoted from this repo must say which of the three it is.

## Android path (`android/`)

An offline Kotlin benchmark app: loads `gole_int8.tflite` from assets,
reads tensor shapes/dtypes at runtime, benchmarks stored test images
(warmup + timed runs, preprocessing timed separately), can classify a
camera capture, and exports JSON/CSV with device model, Android
version, latency samples, and memory snapshots. Single-threaded CPU,
NNAPI off, as the reproducible baseline.

**Status (V2, 2026-12-25): debug APK built, host unit tests pass,
never run on a device/emulator.** Temurin JDK 17.0.21.1+2, Gradle 8.7
wrapper, AGP 8.5.2, Kotlin 2.0.20, SDK/build-tools 34, TFLite 2.16.1.
APK 19,298,771 bytes, SHA-256
`d876174ce3d620c97345bc842bdc9968d0e7b23df8374ad1c7a3cb9046a82c75`
(debug-signed, 4-ABI TFLite JNI dominates size). No `/dev/kvm` in the
build sandbox, so no emulator run was attempted.

**Preprocessing (fixed in V2):** the app now matches training —
ink-bbox crop (luminance < 160, pad max(2, 12%)), square pad, resize
32x32 (bilinear vs Python LANCZOS), invert ink=1, quantise with the
tensor scale/zero-point. Pure logic (`GoleLogic.kt`) is unit-tested
against `tests/cross_platform_vectors.json` (20 glyphs, Python
reference). V1 stored test PNGs were blank solid-grey (asset bug);
V2 regenerates real glyphs via `scripts/make_test_assets.py` and
asserts non-blank in tests. Camera path assumes one glyph filling the
frame; no scene segmentation.

**Output-order contract (all platforms):** RAW interpreter output
index 0 = modifier (units, tensor `StatefulPartitionedCall_1:1`),
index 1 = main (tens, `:0`). Sorting by tensor name or using
signature names (`output_0`=main, `output_1`=modifier) reverses this.
Metrics JSON entries listing `output_order` sorted by name therefore
read [main, modifier], while Android/ESP32 code uses raw
[modifier, main]. `pair = 10*main + modifier` either way.

## Embedded path (`embedded/`)

TensorFlow Lite Micro on ESP32-S3 (chosen over Arduino Nano 33 BLE
Sense for SRAM headroom, clock speed with esp-nn kernels, cost and
availability in India; trade-off: external camera needed for live
capture). ESP-IDF firmware runs inference from a stored test array,
with dtype/quantisation-aware input filling, warmup + timed `Invoke`
calls, and serial output of pair, latency, arena usage, and heap.
`embedded/scripts/model_to_header.py` converts a `.tflite` file to a C
array header.

**Status (V2, 2026-12-25): compiled for ESP32-S3, not flashed/run.**
ESP-IDF v5.3.2 + esp-tflite-micro 1.4.4 + esp-nn 1.6.0;
`gole_tflm_benchmark.bin` 375,376 bytes, SHA-256
`d3f32f1278c5e5135b69a97abbe52309e09f78ebcec61c86b33b0e0f6ef1d419`.
Real model header (byte-identical to the int8 .tflite) and real
pair-42 test glyph (V1 array was blank). Resolver registers only the
graph's 6 ops. Host stub test of the firmware logic passes. Arena
remains a 128 KiB starting allocation; `arena_used_bytes` is unknown
until a board run. No latency/arena/accuracy figure comes from this
firmware yet.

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
