# Gole Benchmark — Android (TensorFlow Lite)

Offline Android app that runs the two-head Gole pair recogniser
(main digit 0-9 + modifier digit 0-9) with TensorFlow Lite, benchmarks it
on stored test images, can classify a camera capture, and exports the
measurements as JSON + CSV.

## Honest status (V2, 2026-12-25)

- **Debug APK built.** Temurin JDK 17.0.21.1+2, Gradle 8.7 (wrapper now
  committed), AGP 8.5.2, Kotlin 2.0.20, compile/target SDK 34,
  build-tools 34.0.0, platform-tools 37.0.4, TFLite 2.16.1.
  `app/build/outputs/apk/debug/app-debug.apk`: 19,298,771 bytes,
  SHA-256 `d876174ce3d620c97345bc842bdc9968d0e7b23df8374ad1c7a3cb9046a82c75`
  (debug-signed; most of the size is the TFLite JNI library for 4 ABIs,
  not the 20,544-byte model). APK contents verified: model asset stored
  uncompressed, 10 stored test glyphs, CAMERA permission only (plus the
  AndroidX dynamic-receiver permission), no INTERNET.
- **Host unit tests pass:** `./gradlew testDebugUnitTest` — 7 tests,
  0 failures (`GoleLogicTest`, incl. decoding all 20 cross-platform
  vectors in `../tests/cross_platform_vectors.json`).
- **APK repackaged 2026-12-25** to replace a stale `assets/README.md`
  inside the APK (it incorrectly said model/test images were missing);
  code and model are byte-identical to the Gradle build, debug re-signed,
  `apksigner verify` passes. I independently extracted the bundled int8
  model and verified it on all 10 stored glyph images.
- **Never run on a physical device or emulator.** There are still no
  on-device latency, memory or accuracy numbers from this app anywhere
  in this repository. The build sandbox has no `/dev/kvm`, so no
  emulator run was attempted; an emulator run would in any case be a
  smoke test only, never an on-device measurement.
- Model asset and test images **are included**: `gole_int8.tflite`
  (identical bytes to `../models/gole_tiny_int8.tflite`, SHA-256
  verified) and 10 real font-rendered glyphs in `test_images/`
  (regenerated in V2 — the V1 PNGs were blank solid-grey due to an
  asset-generation bug; see `../scripts/make_test_assets.py`).

## What the app does

- Loads `gole_int8.tflite` from assets (memory-mapped; `noCompress
  'tflite'` is set in `app/build.gradle`).
- Reads input/output tensor shapes and dtypes **at runtime**; preprocessing
  follows the input dtype (FLOAT32 / INT8 / UINT8, honouring quantisation
  scale/zero-point). A float model under the same filename works unchanged.
- Preprocessing matches training (`../src/common.py:normalise_glyph`):
  Rec. 601 luminance, ink-bounding-box crop (ink = luminance < 160,
  pad = max(2, 12% of max side)), square pad, resize to 32x32
  (bilinear; Python reference uses PIL LANCZOS, so not pixel-identical),
  inverted so ink=1, background=0, then quantised with the input
  tensor's scale/zero-point (int8 model: scale 0.003921568859368563,
  zero-point -128). Pure logic is in `GoleLogic.kt`, host-unit-tested
  against `../tests/cross_platform_vectors.json`. Camera captures
  assume a single glyph roughly filling the frame — there is no scene
  segmentation, so a busy background corrupts the ink bbox.
- Stored-image benchmark: every image in `assets/test_images/`, 10 warmup
  runs then 50 timed runs per image. Only
  `Interpreter.runForMultipleInputsOutputs` is timed; preprocessing is
  timed separately. Reports avg / median / p95 / min / max / std per image
  and overall.
- Camera: system camera intent (full-resolution file via FileProvider),
  then the same classify + timing path. Camera results are displayed, not
  exported.
- Memory: `Runtime` heap stats + `Debug.MemoryInfo` PSS (total/Dalvik/
  native/other) before and after the benchmark.
- Export: `gole_benchmark_<timestamp>.json` and `.csv` in the app-specific
  external files dir (`Android/data/com.esetu.gole.benchmark/files/
  benchmarks/`), including device model, Android version, ABIs, model
  size/shapes/dtypes, protocol, per-image predictions, scores, latency
  samples and memory snapshots. "Share benchmark JSON" sends it via the
  Android share sheet.
- Inference is single-threaded CPU with NNAPI off — the reproducible
  baseline for a small-device claim. Enabling delegates/threads changes
  the numbers and must be declared in any report.

## Build and run

Prerequisites: Android Studio (or JDK 17 + Android SDK 34 + Gradle 8.x),
a physical Android phone with USB debugging for real measurements. An
emulator run is a smoke test only — its timings are **not** on-device
measurements and must not be reported as such.

1. The model and test glyphs are already in `app/src/main/assets/`
   (regenerate glyphs with `python ../scripts/make_test_assets.py`
   after `npm install @gole-number-system/gole-core` at the repo root).
2. Open the `android/` folder in Android Studio and let it sync, or
   from the command line (JDK 17 + SDK 34):
   `./gradlew assembleDebug testDebugUnitTest`
   (Gradle 8.7 wrapper is committed. In restricted-network sandboxes
   where a forked Gradle daemon cannot reach the network, add
   `--no-daemon` and set `GRADLE_OPTS=-Xmx1024m`; see
   `gradle.properties`.)
3. Install on the phone: `./gradlew installDebug`, or
   `adb install app/build/outputs/apk/debug/app-debug.apk`.
4. Launch "Gole Benchmark", confirm the status line shows the expected
   input shape/dtype, tap **Run stored test images + benchmark**.
5. Share or pull the exported JSON/CSV and commit them with the report,
   naming the exact phone model and Android version. Repeat on the
   lowest-end device available; a flagship number does not support a
   "small device" claim.

## Layout

```
android/
  settings.gradle, build.gradle, gradle.properties
  app/build.gradle            (TFLite 2.16.1, noCompress tflite)
  app/src/main/AndroidManifest.xml   (CAMERA permission, no INTERNET)
  app/src/main/java/com/esetu/gole/benchmark/MainActivity.kt
  app/src/main/java/com/esetu/gole/benchmark/GoleLogic.kt (pure logic)
  app/src/test/.../GoleLogicTest.kt (host unit tests vs vectors)
  app/src/main/assets/        gole_int8.tflite + test_images/ (10)
  app/src/main/res/           (layout, strings, theme, file_paths)
```
