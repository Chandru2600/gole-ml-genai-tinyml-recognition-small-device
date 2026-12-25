"""Generate cross-platform test vectors from the Python reference path.

For every stored Android test glyph and every extra glyph in
tests/cross_platform/extra_images/, this records:
  - source image hash/stats and ground-truth pair (from the filename),
  - the training-normalised 32x32 input (ink=1): stats + SHA-256 of the
    float32 bytes and of the quantised int8 bytes,
  - the int8 model's input/output quantisation scale + zero-point read
    from the actual .tflite file,
  - raw output order (index 0 = modifier, index 1 = main), raw int8
    outputs, dequantised outputs, and expected main/modifier/pair.

Android (Kotlin), ESP32-S3 (C++) and host tests check their
preprocessing/decoding logic against tests/cross_platform_vectors.json
so all three platforms agree on quantisation and output ordering.

Requires TensorFlow. Run from the repository root:
    python scripts/make_cross_platform_vectors.py

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import normalise_glyph  # noqa: E402

MODEL = ROOT / "models" / "gole_tiny_int8.tflite"
OUT = ROOT / "tests" / "cross_platform_vectors.json"
IMAGE_DIRS = [
    ("android_stored", ROOT / "android" / "app" / "src" / "main"
     / "assets" / "test_images"),
    ("extra", ROOT / "tests" / "cross_platform" / "extra_images"),
]


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help="int8 .tflite (default: models/gole_tiny_int8.tflite)")
    parser.add_argument("--out", default=None,
                        help="output JSON (default: tests/cross_platform_vectors.json)")
    args = parser.parse_args(argv)
    model_path = Path(args.model).expanduser() if args.model else MODEL
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    out_path = Path(args.out).expanduser() if args.out else OUT
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    missing = [str(p) for p in [model_path] + [d for _, d in IMAGE_DIRS]
               if not p.exists()]
    if missing:
        print("error: required inputs missing:", file=sys.stderr)
        for path in missing:
            print("-", path, file=sys.stderr)
        print("Fix: the model and glyphs are bundled in this repo; if you "
              "deleted them, restore from version control or regenerate "
              "glyphs with scripts/make_test_assets.py.", file=sys.stderr)
        return 1
    try:
        import tensorflow as tf
    except ImportError:
        print("error: TensorFlow not installed. Fix: "
              "`pip install -r requirements.txt` in your venv.",
              file=sys.stderr)
        return 1
    model_bytes = model_path.read_bytes()
    interp = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    raw_outs = interp.get_output_details()  # RAW order, never sorted here
    in_scale, in_zp = (float(inp["quantization"][0]),
                       int(inp["quantization"][1]))
    assert inp["dtype"] == np.int8, inp["dtype"]
    assert len(raw_outs) == 2
    # Raw order verified 2026-12-25 from tensor names + analyser:
    #   raw index 0: StatefulPartitionedCall_1:1 = modifier (units)
    #   raw index 1: StatefulPartitionedCall_1:0 = main (tens)
    # (Signature output_0/output_1 follow the sorted name order instead:
    #  output_0 = main, output_1 = modifier. Deployment code uses the
    #  raw interpreter index order, so that is what is recorded here.)
    semantics = ["modifier (units)", "main (tens)"]

    cases = []
    for source, directory in IMAGE_DIRS:
        for name in sorted(p.name for p in directory.iterdir()):
            if not name.lower().endswith(".png"):
                continue
            m = re.search(r"pair_(\d\d)", name)
            truth = int(m.group(1)) if m else None
            path = directory / name
            raw = path.read_bytes()
            gray = np.asarray(Image.open(path).convert("L"))
            assert gray.min() < 60 and gray.max() > 200, (
                f"{name} looks blank (min={gray.min()} max={gray.max()}); "
                "regenerate with scripts/make_test_assets.py")
            norm = normalise_glyph(gray).astype(np.float32)  # ink=1
            q = np.clip(np.round(norm / in_scale) + in_zp,
                        -128, 127).astype(np.int8)
            interp.set_tensor(inp["index"], q.reshape(1, 32, 32, 1))
            interp.invoke()
            raw_outputs, deq_outputs = [], []
            for o in raw_outs:
                v = interp.get_tensor(o["index"])[0]
                scale, zp = float(o["quantization"][0]), int(o["quantization"][1])
                raw_outputs.append([int(x) for x in v])
                deq_outputs.append([float(x) for x in (v.astype(np.float32) - zp) * scale])
            modifier = int(np.argmax(deq_outputs[0]))
            main_digit = int(np.argmax(deq_outputs[1]))
            cases.append({
                "id": f"{source}:{name}",
                "source": source,
                "image": path.relative_to(ROOT).as_posix(),
                "image_sha256": sha256(raw),
                "image_shape": list(gray.shape),
                "ground_truth_pair": truth,
                "input_normalised": {
                    "convention": "32x32 float32 in [0,1], ink=1, background=0",
                    "min": float(norm.min()), "max": float(norm.max()),
                    "mean": float(norm.mean()),
                    "ink_pixels_gt_0.5": int((norm > 0.5).sum()),
                    "float32_sha256": sha256(norm.tobytes()),
                    "int8_sha256": sha256(q.tobytes()),
                    "int8_min": int(q.min()), "int8_max": int(q.max()),
                },
                "expected": {
                    "main_digit": main_digit,
                    "modifier_digit": modifier,
                    "pair": main_digit * 10 + modifier,
                    "pair_str": f"{main_digit * 10 + modifier:02d}",
                    "matches_ground_truth": (main_digit * 10 + modifier) == truth,
                },
                "raw_int8_outputs": raw_outputs,
                "dequantised_outputs": deq_outputs,
            })

    doc = {
        "schema": "gole-cross-platform-vectors/v1",
        "generated_by": "scripts/make_cross_platform_vectors.py "
                        "(Python reference, TensorFlow Lite interpreter, host)",
        "model": {
            "path": "models/gole_tiny_int8.tflite",
            "bytes": len(model_bytes),
            "sha256": sha256(model_bytes),
            "input": {
                "name": inp["name"],
                "shape": [int(x) for x in inp["shape"]],
                "dtype": "int8",
                "quantization_scale": in_scale,
                "quantization_zero_point": in_zp,
                "quantise_rule": "q = clip(round(v/scale) + zero_point, -128, 127)",
            },
            "outputs_raw_order": [
                {
                    "raw_index": i,
                    "name": o["name"],
                    "semantics": semantics[i],
                    "shape": [int(x) for x in o["shape"]],
                    "dtype": "int8",
                    "quantization_scale": float(o["quantization"][0]),
                    "quantization_zero_point": int(o["quantization"][1]),
                    "dequantise_rule": "v = (q - zero_point) * scale",
                }
                for i, o in enumerate(raw_outs)
            ],
            "output_order_warning": (
                "RAW interpreter order is [modifier, main]. Sorting outputs "
                "by tensor name (StatefulPartitionedCall_1:0 before :1) or "
                "using signature names (output_0=main, output_1=modifier) "
                "gives [main, modifier] instead. Metrics JSON entries that "
                "list output_order sorted by name use the sorted order; "
                "Android/ESP32 code uses raw index 0=modifier, 1=main. "
                "pair = 10*main + modifier."),
        },
        "preprocessing_reference": (
            "src/common.py:normalise_glyph - grayscale, ink = luminance<160, "
            "ink-bbox crop with pad=max(2, 12% of max side), square pad with "
            "255, resize 32x32 (PIL LANCZOS in Python; bilinear in Kotlin, "
            "so pixel-exact equality is not claimed), invert so ink=1."),
        "cases": cases,
        "summary": {
            "n_cases": len(cases),
            "n_matching_ground_truth": sum(
                c["expected"]["matches_ground_truth"] for c in cases),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"wrote {out_path}: {doc['summary']}")
    for c in cases:
        print(c["id"], "truth", c["ground_truth_pair"],
              "expected", c["expected"]["pair_str"])


    return 0


if __name__ == "__main__":
    raise SystemExit(main())
