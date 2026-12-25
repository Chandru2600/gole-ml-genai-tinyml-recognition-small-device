"""Q2 TinyML: compare compact configs, convert chosen to float32 and
full-int8 TFLite, evaluate both on same held-out sets, host benchmark.
Host measurements are labelled host-measured; no device claims.

Usage (from anywhere; paths resolve relative to the repository root):
    python scripts/train_q2.py [--data-dir DIR] [--main-model PATH]

Needs <data-dir>/font_glyphs.npz + kaggle_glyphs.npz from
scripts/gen_glyphs.py (--data-dir defaults to $GOLE_DATA_DIR, else
<repo>/data) and TensorFlow. The wider comparison model
models/gole_two_head.keras is optional: if absent (it is produced by
notebooks/train_on_colab.ipynb), config C is recorded as skipped
instead of failing after configs A/B have trained. Missing data exits
with setup instructions, not a traceback. NOTE: rerunning overwrites
models/ and results/q2_metrics.json with your run's numbers.
"""
import argparse, json, os, platform, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import set_seeds
from model import build_two_head, build_100way
# --- helpers kept in this script so it is self-contained in this repo ---
def targets(y):
    return {"main": y // 10, "modifier": y % 10}


def pair_acc(model, X, y):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    return {"pair_acc": float((pred == y).mean()),
            "main_acc": float((mp.argmax(1) == y // 10).mean()),
            "modifier_acc": float((up.argmax(1) == y % 10).mean()),
            "n": int(len(y))}


def augment_copies(X, y, copies=24, seed=7):
    """Shift/noise/brightness copies of small real dataset for fine-tune."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        a = np.roll(X, shift=(rng.integers(-2, 3), rng.integers(-2, 3)),
                    axis=(1, 2))
        a = np.clip(a * rng.uniform(0.8, 1.15) +
                    rng.normal(0, 0.03, a.shape), 0, 1)
        Xs.append(a.astype(np.float32)); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)



# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def train(model, Xtr, ytr, Xv, yv, epochs=14, two_head=True):
    from tensorflow import keras
    yt = targets(ytr) if two_head else ytr
    yvv = targets(yv) if two_head else yv
    hist = model.fit(Xtr, yt, validation_data=(Xv, yvv), epochs=epochs,
                     batch_size=128, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=4,
                         restore_best_weights=True)])
    return hist


def tflite_eval(path, X, y):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outs = interp.get_output_details()
    preds, confs = [], []
    for i in range(len(X)):
        x = X[i:i + 1]
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        else:
            x = x.astype(np.float32)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        probs = []
        for o in outs:
            v = interp.get_tensor(o["index"]).astype(np.float32)
            if o["dtype"] == np.int8:
                scale, zp = o["quantization"]
                v = (v - zp) * scale
            probs.append(v[0])
        if len(probs) == 2:
            m, u = int(probs[0].argmax()), int(probs[1].argmax())
            preds.append(m * 10 + u)
        else:
            preds.append(int(probs[0].argmax()))
    preds = np.array(preds)
    return {"pair_acc": float((preds == y).mean()), "n": int(len(y)),
            "input_dtype": str(inp["dtype"]),
            "output_dtypes": [str(o["dtype"]) for o in outs]}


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
        t0 = time.perf_counter(); one(i)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {"runs": runs, "warmup": warmup, "threads": threads,
            "avg_ms": float(times.mean()), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "throughput_per_s": float(1000 / times.mean()),
            "provenance": "measured on host CPU (not a small device)"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None,
                        help="data directory (default: $GOLE_DATA_DIR or <repo>/data)")
    parser.add_argument("--main-model", default=None,
                        help="optional wider comparison model "
                             "(default: <repo>/models/gole_two_head.keras)")
    args = parser.parse_args(argv)
    raw = args.data_dir or os.environ.get("GOLE_DATA_DIR") or "data"
    data_dir = Path(raw).expanduser()
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    main_model = (Path(args.main_model).expanduser() if args.main_model
                  else ROOT / "models" / "gole_two_head.keras")
    if not main_model.is_absolute():
        main_model = ROOT / main_model
    missing = [data_dir / n for n in ("font_glyphs.npz", "kaggle_glyphs.npz")
               if not (data_dir / n).is_file()]
    if missing:
        print("error: glyph datasets missing:", file=sys.stderr)
        for path in missing:
            print("-", path, file=sys.stderr)
        print("Fix: download the dataset and font (see README Setup), then "
              "run `python scripts/gen_glyphs.py` first.", file=sys.stderr)
        return 1
    try:
        import tensorflow as tf
    except ImportError:
        print("error: TensorFlow not installed. Fix: "
              "`pip install -r requirements.txt` in your venv.",
              file=sys.stderr)
        return 1
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    set_seeds()
    font = np.load(data_dir / "font_glyphs.npz")
    kag = np.load(data_dir / "kaggle_glyphs.npz")
    X, y, s = font["X"], font["y"], font["split"]
    Xtr, ytr, Xv, yv, Xte, yte = (X[s == 0], y[s == 0], X[s == 1],
                                  y[s == 1], X[s == 2], y[s == 2])
    ks = kag["split"]
    results = {"configs": {}}
    # Config A: tiny two-head width 0.5, trained on font synthetic +
    # Kaggle train glyphs (augmented copies), per assessment guidance.
    Xk, yk = kag["X"][ks == "train"], kag["y"][ks == "train"]
    Xa, ya = augment_copies(Xk, yk, copies=12)
    Xall = np.concatenate([Xtr, Xa]); yall = np.concatenate([ytr, ya])
    tiny = build_two_head(width=0.5)
    train(tiny, Xall, yall, Xv, yv, epochs=12)
    results["configs"]["two_head_w0.5"] = {
        "params": int(tiny.count_params()),
        "font_test": pair_acc(tiny, Xte, yte),
        "kaggle_test": pair_acc(tiny, kag["X"][ks == "test"],
                                kag["y"][ks == "test"])}
    tiny.save(ROOT / "models" / "gole_tiny.keras")
    # Config B: 100-way head width 1.0 (comparison)
    m100 = build_100way(width=1.0)
    train(m100, Xall, yall, Xv, yv, epochs=10, two_head=False)
    p = m100.predict(Xte, batch_size=256, verbose=0).argmax(1)
    pk = m100.predict(kag["X"][ks == "test"], batch_size=256,
                      verbose=0).argmax(1)
    results["configs"]["pair100_w1.0"] = {
        "params": int(m100.count_params()),
        "font_test_pair_acc": float((p == yte).mean()),
        "kaggle_test_pair_acc": float((pk == kag["y"][ks == "test"]).mean())}
    # Config C: main two-head width 1.0 (already trained; optional)
    if main_model.is_file():
        main_m = tf.keras.models.load_model(main_model)
        results["configs"]["two_head_w1.0_main"] = {
            "params": int(main_m.count_params()),
            "font_test": pair_acc(main_m, Xte, yte),
            "kaggle_test": pair_acc(main_m, kag["X"][ks == "test"],
                                    kag["y"][ks == "test"])}
    else:
        print(f"note: {main_model} not found; config C skipped "
              "(train it via notebooks/train_on_colab.ipynb)")
        results["configs"]["two_head_w1.0_main"] = {
            "skipped": "models/gole_two_head.keras not present; "
                       "see notebooks/train_on_colab.ipynb"}
    # Convert tiny model: float32 + full int8
    rep = Xtr[:1000]
    def rep_gen():
        for i in range(len(rep)):
            yield [rep[i:i + 1].astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(tiny)
    float_bytes = conv.convert()
    fpath = ROOT / "models" / "gole_tiny_float32.tflite"
    fpath.write_bytes(float_bytes)
    conv = tf.lite.TFLiteConverter.from_keras_model(tiny)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    int8_bytes = conv.convert()
    ipath = ROOT / "models" / "gole_tiny_int8.tflite"
    ipath.write_bytes(int8_bytes)
    # Same held-out sets for float vs int8
    rng = np.random.default_rng(3)
    idx = rng.choice(len(Xte), 2000, replace=False)
    results["tflite"] = {
        "float32_bytes": len(float_bytes), "int8_bytes": len(int8_bytes),
        "compression_ratio": len(float_bytes) / len(int8_bytes),
        "float32_font_test2000": tflite_eval(fpath, Xte[idx], yte[idx]),
        "int8_font_test2000": tflite_eval(ipath, Xte[idx], yte[idx]),
        "float32_kaggle_test": tflite_eval(
            fpath, kag["X"][ks == "test"], kag["y"][ks == "test"]),
        "int8_kaggle_test": tflite_eval(
            ipath, kag["X"][ks == "test"], kag["y"][ks == "test"]),
        "host_benchmark_float32": benchmark(fpath, Xte),
        "host_benchmark_int8": benchmark(ipath, Xte),
        "host": {"cpu": platform.processor() or platform.machine(),
                 "os": platform.platform(), "tensorflow": tf.__version__,
                 "note": "host-measured only; physical device BLOCKED"}}
    # Calculated tensor-arena estimate: largest activations + weights
    results["tflite"]["arena_estimate_bytes_calculated"] = int(
        len(int8_bytes) + 32 * 32 * 12 + 16 * 16 * 24 + 8 * 8 * 48)
    print(json.dumps(results, indent=2))
    with open(ROOT / "results" / "q2_metrics.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
