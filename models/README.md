# Models

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

The trained model files are **added by the coordinator**; they are not
committed by the packaging step and no model metrics are stated here.

## Expected files

Produced by `scripts/train_q2.py` (see below):

- `models/gole_tiny.keras` — the compact two-head recogniser before
  conversion (32x32 grayscale input, ink = 1; `main` + `modifier`
  heads).
- `models/gole_tiny_float32.tflite` — float32 TensorFlow Lite
  conversion of the same model.
- `models/gole_tiny_int8.tflite` — full-integer int8 conversion
  (representative-dataset calibrated; see `docs/architecture.md`).

`scripts/train_q2.py` also loads `models/gole_two_head.keras` (the
wider main model from the Q1 training script) for comparison; train it
first or expect that comparison step to fail. For the Android app,
copy the int8 file to
`android/app/src/main/assets/gole_int8.tflite` (the filename the app
loads); for the embedded firmware, convert it with
`embedded/scripts/model_to_header.py`. Neither copy is made
automatically, and neither app has been built or run yet — see
`docs/architecture.md` for the honest status and the preprocessing
warning that must be fixed before any device run.

Note: `models/*.keras` is listed in `.gitignore` (the `.tflite` files
are not), so committing a `.keras` file requires a deliberate
`git add -f` or an ignore-rule change.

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

There is no public download URL for the trained models at packaging
time. If the coordinator publishes one (e.g. a release asset), the URL,
file sizes, and SHA-256 checksums belong in this file next to the exact
training command and data versions that produced them.
