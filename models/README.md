# Models

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

The trained model files are included in this repository (V2):
`gole_tiny_float32.tflite` 31,192 bytes and `gole_tiny_int8.tflite`
20,544 bytes (SHA-256
`e59e537d0015eca31c26c9ce32ff4dee31a28c04d5890d23136f934e941d88e0`),
plus `gole_tiny.keras`. Metrics are in `../results/q2_metrics.json`.

## Expected files

Produced by `scripts/train_q2.py` (see below):

- `models/gole_tiny.keras` — the compact two-head recogniser before
  conversion (32x32 grayscale input, ink = 1; `main` + `modifier`
  heads).
- `models/gole_tiny_float32.tflite` — float32 TensorFlow Lite
  conversion of the same model.
- `models/gole_tiny_int8.tflite` — full-integer int8 conversion
  (representative-dataset calibrated; see `docs/architecture.md`).

`scripts/train_q2.py` optionally loads `models/gole_two_head.keras`
(the wider main model) for comparison. That file is **not** bundled
here; produce it with `notebooks/train_on_colab.ipynb` (which saves
`models/gole_two_head.keras`) and copy it in, or config C is recorded
as skipped and the rest of the script still runs. The Android asset copy
(`android/app/src/main/assets/gole_int8.tflite`) and the embedded
header (`embedded/main/model_data.h`) are byte-identical to
`gole_tiny_int8.tflite` (test-verified). Both the APK and the
ESP32-S3 firmware were built in V2; neither has run on hardware —
see `docs/architecture.md`.

Note: model files are not git-ignored in this repository, so
`gole_tiny.keras` and both `.tflite` files are committed directly.

## How to train them yourself

From the repository root, after the setup in the main README
(venv, `pip install -r requirements.txt`,
`npm install @gole-number-system/gole-core`, dataset download):

```bash
python scripts/gen_glyphs.py   # data/font_glyphs.npz + data/kaggle_glyphs.npz
python scripts/train_q2.py     # models/*.tflite + results/q2_metrics.json
```

All latency figures the script writes are **host-measured** on the
machine that ran it, and are labelled as such in the JSON. They are
not small-device measurements.

## Download

The model files are in this repository directly; sizes and SHA-256
checksums are stated above and in `../results/q2_metrics.json`.
