"""Q2 TinyML: compare compact configs, convert chosen to float32 and
full-int8 TFLite, evaluate both on same held-out sets, host benchmark.
Host measurements are labelled host-measured; no device claims."""
import json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import set_seeds
from model import build_two_head, build_100way
# --- helpers copied from train_main.py so this script is self-contained
# in this repository (identical implementations) ---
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


ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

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
    interp = tf.lite.Interpreter(model_path=path, num_threads=4)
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
    interp = tf.lite.Interpreter(model_path=path, num_threads=threads)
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


def main():
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    set_seeds()
    import tensorflow as tf
    font = np.load(os.path.join(ROOT, "data/font_glyphs.npz"))
    kag = np.load(os.path.join(ROOT, "data/kaggle_glyphs.npz"))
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
    tiny.save(os.path.join(ROOT, "models/gole_tiny.keras"))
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
    # Config C: main two-head width 1.0 (already trained)
    main_m = tf.keras.models.load_model(
        os.path.join(ROOT, "models/gole_two_head.keras"))
    results["configs"]["two_head_w1.0_main"] = {
        "params": int(main_m.count_params()),
        "font_test": pair_acc(main_m, Xte, yte),
        "kaggle_test": pair_acc(main_m, kag["X"][ks == "test"],
                                kag["y"][ks == "test"])}
    # Convert tiny model: float32 + full int8
    rep = Xtr[:1000]
    def rep_gen():
        for i in range(len(rep)):
            yield [rep[i:i + 1].astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(tiny)
    float_bytes = conv.convert()
    fpath = os.path.join(ROOT, "models/gole_tiny_float32.tflite")
    open(fpath, "wb").write(float_bytes)
    conv = tf.lite.TFLiteConverter.from_keras_model(tiny)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    int8_bytes = conv.convert()
    ipath = os.path.join(ROOT, "models/gole_tiny_int8.tflite")
    open(ipath, "wb").write(int8_bytes)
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
        "host": {"cpu": "AMD EPYC 9D25 (4 vCPU allocated)",
                 "os": "Linux x86_64", "tensorflow": tf.__version__,
                 "note": "host-measured only; physical device BLOCKED"}}
    # Calculated tensor-arena estimate: largest activations + weights
    results["tflite"]["arena_estimate_bytes_calculated"] = int(
        len(int8_bytes) + 32 * 32 * 12 + 16 * 16 * 24 + 8 * 8 * 48)
    print(json.dumps(results, indent=2))
    json.dump(results, open(os.path.join(
        ROOT, "results/q2_metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
