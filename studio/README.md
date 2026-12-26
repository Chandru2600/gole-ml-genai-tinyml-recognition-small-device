# Gole Studio 1.2

This independent Android demo combines [parcel reading](https://github.com/Chandru2600/gole-ml-genai-end-end-reader-tracking), [TinyML](../README.md) and [handwriting](https://github.com/Chandru2600/gole-ml-genai-people-write-handwriting-dataset). It installs separately from the original Q2 benchmark app and updates Gole Studio 1.0 and 1.1. Export temporary drawings before updating.

## Install the signed demo

While signed in to GitHub, open [Gole Studio APK runs](https://github.com/Chandru2600/gole-ml-genai-tinyml-recognition-small-device/actions/workflows/studio.yml), select a successful run and download **GoleStudio-1.2-Android** under Artifacts. Extract the ZIP and open the APK. If the artifact expires, use the local steps below.

Download the whole repository with **Code → Download ZIP** and extract it. From the repository root run the following command.

```sh
python studio/restore.py
```

This joins the 13 files in `studio/parts` locally and verifies the SHA-256 digest before writing `studio/GoleStudio_1.2.apk`. Copy that APK to your Android phone and open it. No training, network service or dataset download is required to use it. The app targets Android 8 and later on arm64-v8a, armeabi-v7a and x86_64. It is a debug build.

## Source

[Download the Android Studio project](./GoleStudio_1.2_Source.zip?raw=true). Extract it, open the GoleStudio folder and follow its README. The Java source, Gradle files, models, example labels, glyphs, attribution and tests are included. Personal photos, datasets from volunteers and signing keys are excluded.

## What changed

- After a successful camera or gallery scan, the preview automatically zooms to the detected row or symbol in grayscale. Tap **Full photo** to adjust the crop by dragging, or **Auto crop** to retry from the original. The photo stays unchanged.
- Parcel reader finds rows of symbols when the printed border is cut off. It validates the tracking ID before showing it.
- TinyML isolates printed symbols from a dark background and can display the pairs in a row.
- The writing pad, trained model files and stored benchmark are unchanged.

On an Android emulator the revised photo path recognised the supplied single-symbol crop as 56. The same parcel number passed validation for the original, rotated and shaded test crops. These are development checks on supplied images. They do not measure physical phone speed or the accuracy of a live camera.

## File checksums

| File | SHA-256 |
| --- | --- |
| GoleStudio_1.2.apk | `624d5e5682af7472d586e937f427ca9dfdd86a1c122948cc1d9eac440d0bf3a6` |
| GoleStudio_1.2_Source.zip | `5130a1c029ed109b4851a744cdf0cfaee7c0985bc4564c4da5e142a954b0d5c8` |

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://esetu.in

[Community licence](../sample_dataset/Gole_Licence.md). App development, model conversion, testing and documentation used AI assistance.
