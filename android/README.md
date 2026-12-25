# Gole Benchmark — Android (TensorFlow Lite)

Offline Android app that runs the two-head Gole pair recogniser
(main digit 0-9 + modifier digit 0-9) with TensorFlow Lite, benchmarks it
on stored test images, can classify a camera capture, and exports the
measurements as JSON + CSV.

## Honest status (2026-12-25)

- **Code complete, never built.** This project was authored on a machine
  with no JDK, no Android SDK and no Gradle, so no APK has been produced.
- **Never run on any device** (physical or emulator). There are no
  on-device latency, memory or accuracy numbers from this app anywhere in
  this repository, and none should be quoted until someone builds it and
  runs it on real hardware and commits the exported JSON.
- The model asset and test images are **not included** (see
  `app/src/main/assets/README.md`). Add the real trained
  `gole_int8.tflite` and stored crops before building.
- Dependency versions (AGP 8.5.2, Kotlin 2.0.20, TFLite 2.16.1,
  compile/target SDK 34) were pinned without a build to verify them;
  adjust to the installed Android Studio/Gradle if resolution fails and
  record any change.

## What the app does

- Loads `gole_int8.tflite` from assets (memory-mapped; `noCompress
  'tflite'` is set in `app/build.gradle`).
- Reads input/output tensor shapes and dtypes **at runtime**; preprocessing
  follows the input dtype (FLOAT32 / INT8 / UINT8, honouring quantisation
  scale/zero-point). A float model under the same filename works unchanged.
- Preprocessing: resize to the input size (expected 32x32), Rec. 601
  grayscale luminance / 255, no inversion. **This must match training
  preprocessing** — see the constants at the top of `MainActivity.kt`.
  If training inverted or used [-1, 1], change them before trusting any
  prediction.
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

1. Copy the trained model to `app/src/main/assets/gole_int8.tflite` and
   test crops to `app/src/main/assets/test_images/` (see that folder's
   README for naming/licence notes).
2. Open the `android/` folder in Android Studio and let it sync, or from
   the command line with a Gradle wrapper present:
   `./gradlew assembleDebug`
   (No wrapper jar is committed; generate one with
   `gradle wrapper --gradle-version 8.7` or let Android Studio create it.)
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
  app/src/main/assets/        (add gole_int8.tflite + test_images/)
  app/src/main/res/           (layout, strings, theme, file_paths)
```
