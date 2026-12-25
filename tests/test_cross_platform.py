"""Cross-platform contract tests (no TensorFlow required).

Verifies that the Python reference vectors
(tests/cross_platform_vectors.json), the Android Kotlin logic
(GoleLogic.kt), the ESP32-S3 C++ logic (embedded/main/gole_decode.h),
the stored test images and the embedded model/test headers all agree
on: quantisation scale/zero-point, raw output order
(index 0 = modifier, index 1 = main), pair reconstruction, and
non-blank ink=1 test glyphs.

Run from the repository root:
    python tests/test_cross_platform.py
"""
import hashlib
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(_HERE, ".."))


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _vectors():
    return json.loads(_read("tests/cross_platform_vectors.json"))


def test_vector_contract():
    v = _vectors()
    m = v["model"]
    assert m["bytes"] == 20544, m["bytes"]
    assert m["input"]["quantization_zero_point"] == -128
    assert abs(m["input"]["quantization_scale"] - 0.003921568859368563) < 1e-12
    outs = m["outputs_raw_order"]
    assert [o["raw_index"] for o in outs] == [0, 1]
    assert outs[0]["semantics"].startswith("modifier"), outs[0]
    assert outs[1]["semantics"].startswith("main"), outs[1]
    assert outs[0]["name"].endswith(":1") and outs[1]["name"].endswith(":0")
    for o in outs:
        assert o["quantization_scale"] == 0.00390625
        assert o["quantization_zero_point"] == -128
    assert v["summary"]["n_cases"] >= 20
    assert v["summary"]["n_matching_ground_truth"] == v["summary"]["n_cases"]


def test_vector_cases_decode_in_python():
    for c in _vectors()["cases"]:
        deq = c["dequantised_outputs"]
        modifier = max(range(10), key=lambda i: deq[0][i])
        main_digit = max(range(10), key=lambda i: deq[1][i])
        assert main_digit == c["expected"]["main_digit"], c["id"]
        assert modifier == c["expected"]["modifier_digit"], c["id"]
        assert main_digit * 10 + modifier == c["ground_truth_pair"], c["id"]
        # Dequantised outputs must match raw int8 via (q-zp)*scale.
        for raw, vals in zip(c["raw_int8_outputs"], deq):
            for q, val in zip(raw, vals):
                assert abs((q + 128) * 0.00390625 - val) < 1e-9, c["id"]
        inp = c["input_normalised"]
        assert inp["min"] < 0.1 and inp["max"] > 0.9, c["id"]
        assert inp["ink_pixels_gt_0.5"] > 50, c["id"]


def test_stored_images_non_blank_and_match_vectors():
    from PIL import Image
    import numpy as np
    by_image = {c["image"]: c for c in _vectors()["cases"]}
    for rel, case in by_image.items():
        path = os.path.join(ROOT, rel)
        raw = open(path, "rb").read()
        assert hashlib.sha256(raw).hexdigest() == case["image_sha256"], rel
        a = np.asarray(Image.open(path).convert("L"))
        assert a.min() < 60 and a.max() > 200, (rel, a.min(), a.max())
        assert (a < 160).sum() > 100, rel


def test_kotlin_constants_match_vectors():
    kt = _read("android/app/src/main/java/com/esetu/gole/benchmark/GoleLogic.kt")
    assert "EXPECTED_INPUT_SCALE = 0.003921568859368563f" in kt
    assert "EXPECTED_INPUT_ZERO_POINT = -128" in kt
    assert "EXPECTED_OUTPUT_SCALE = 0.00390625f" in kt
    assert "RAW_INDEX_MODIFIER = 0" in kt
    assert "RAW_INDEX_MAIN = 1" in kt
    assert "INK_THRESHOLD = 160f" in kt
    main = _read("android/app/src/main/java/com/esetu/gole/benchmark/MainActivity.kt")
    assert "normaliseLuminance" in main  # ink-bbox preprocessing wired in
    assert "INVERT = false" not in main


def test_esp32_constants_and_headers_match():
    hdr = _read("embedded/main/gole_decode.h")
    assert "kExpectedInputScale = 0.003921568859368563f" in hdr
    assert "kRawIndexModifier = 0" in hdr
    assert "kRawIndexMain = 1" in hdr
    # model_data.h bytes == models/gole_tiny_int8.tflite bytes
    model = open(os.path.join(ROOT, "models/gole_tiny_int8.tflite"), "rb").read()
    header = _read("embedded/main/model_data.h")
    hb = bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", header))
    assert hb == model, (len(hb), len(model))
    assert hashlib.sha256(model).hexdigest() == _vectors()["model"]["sha256"]
    # Android asset model is the same file.
    asset = open(os.path.join(
        ROOT, "android/app/src/main/assets/gole_int8.tflite"), "rb").read()
    assert asset == model
    # test_image.h: real glyph, ink=1, expected 42.
    ti = _read("embedded/main/test_image.h")
    nums = [int(x) for x in re.findall(
        r"\b\d+\b", ti.split("{", 1)[1].split("}")[0])]
    assert len(nums) == 1024
    assert min(nums) < 26 and max(nums) > 229
    assert sum(1 for n in nums if n > 127) > 50
    assert "kTestImageExpectedPair = 42" in ti
    main_cc = _read("embedded/main/main.cc")
    assert "MicroMutableOpResolver<6>" in main_cc
    assert "AllOpsResolver resolver" not in main_cc


def _all_tests():
    return [(n, o) for n, o in sorted(globals().items())
            if n.startswith("test_") and callable(o)]


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in _all_tests():
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:
            failed += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}")
    print(f"RESULT: {passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
