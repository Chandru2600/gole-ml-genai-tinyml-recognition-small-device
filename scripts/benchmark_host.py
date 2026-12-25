"""Rerun the host TFLite latency benchmark with raw samples saved.

Protocol matches the V1 host benchmark (50 warmup + 500 timed single
glyphs) so numbers are comparable, plus a 1-thread run (the Android app
uses 1 thread; host 1-thread is still NOT a device number). Timed
region: set_tensor + invoke, as in scripts/train_q2.py:benchmark.
Raw samples go to results/host_benchmark_raw.json; summary statistics
(mean/median/p95/min/max/std, outlier share >3x median) are printed
and stored alongside.

Host CPU only. Never quote these as small-device latency.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def stats(times_ms):
    t = np.asarray(times_ms)
    median = float(np.median(t))
    return {
        "runs": int(len(t)),
        "mean_ms": float(t.mean()),
        "median_ms": median,
        "p95_ms": float(np.percentile(t, 95)),
        "min_ms": float(t.min()),
        "max_ms": float(t.max()),
        "std_ms": float(t.std()),
        "throughput_per_s_from_mean": float(1000.0 / t.mean()),
        "outliers_gt_3x_median": int((t > 3 * median).sum()),
        "outlier_share_gt_3x_median": float((t > 3 * median).mean()),
        "mean_median_ratio": float(t.mean() / median),
    }


def benchmark(path, X, runs=500, warmup=50, threads=4):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]

    def one(i):
        x = X[i % len(X):i % len(X) + 1]
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        interp.invoke()

    for i in range(warmup):
        one(i)
    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        one(i)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--out", default=None,
                        help="output JSON (default: results/host_benchmark_raw.json)")
    args = parser.parse_args(argv)
    models = {name: ROOT / "models" / fn for name, fn in
              [("float32", "gole_tiny_float32.tflite"),
               ("int8", "gole_tiny_int8.tflite")]}
    missing = [str(p) for p in models.values() if not p.is_file()]
    if missing:
        print("error: model files missing:", file=sys.stderr)
        for path in missing:
            print("-", path, file=sys.stderr)
        print("Fix: restore models/ from version control or retrain with "
              "scripts/train_q2.py (see models/README.md).", file=sys.stderr)
        return 1
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        print("error: TensorFlow not installed. Fix: "
              "`pip install -r requirements.txt` in your venv.",
              file=sys.stderr)
        return 1
    # Deterministic inputs: normalised stored/extra glyphs would need the
    # font; use fixed-seed pseudo-glyphs (benchmark input content does not
    # change dense CNN latency). V1 used font test glyphs; same shapes.
    rng = np.random.default_rng(20261225)
    X = (rng.random((64, 32, 32, 1)) > 0.85).astype(np.float32)
    out = {
        "provenance": "measured on host CPU (not a small device, not an emulator)",
        "host": {"platform": platform.platform(),
                 "processor": platform.processor() or "unknown"},
        "protocol": {"warmup": args.warmup, "runs": args.runs,
                     "timed_region": "set_tensor + invoke, single glyph"},
        "models": {},
    }
    try:
        import tensorflow as tf
        out["host"]["tensorflow"] = tf.__version__
    except Exception:
        pass
    for name, path in models.items():
        out["models"][name] = {"bytes": path.stat().st_size}
        for threads in (4, 1):
            times = benchmark(path, X, runs=args.runs,
                              warmup=args.warmup, threads=threads)
            key = f"threads_{threads}"
            out["models"][name][key] = {"stats": stats(times),
                                        "samples_ms": times}
            print(name, key, json.dumps(out["models"][name][key]["stats"]))
    f = out["models"]["float32"]["bytes"]
    i = out["models"]["int8"]["bytes"]
    out["size"] = {"float32_bytes": f, "int8_bytes": i,
                   "ratio_float_over_int8": f / i,
                   "reduction_percent": 100.0 * (f - i) / f}
    print("size", out["size"])
    dest = Path(args.out).expanduser() if args.out else (
        ROOT / "results" / "host_benchmark_raw.json")
    if not dest.is_absolute():
        dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
