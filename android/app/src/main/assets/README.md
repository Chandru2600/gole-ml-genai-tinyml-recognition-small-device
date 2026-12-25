# Assets to add before building

This folder intentionally ships **without** a model or test images — no
trained `gole_int8.tflite` existed when this skeleton was written, and
inventing one would be fabrication.

Before building the APK, copy in:

1. `gole_int8.tflite` — the int8 two-head model (input `[1,32,32,1]`,
   outputs main 0-9 and modifier 0-9). A float32 model under the same
   filename also works: `MainActivity` reads the input tensor dtype at
   runtime and preprocesses accordingly. Record which one was used.
2. `test_images/` — stored glyph crops (PNG/JPG/WebP/BMP), one Gole pair
   per image, ideally named by their true pair (e.g. `07.png`) so the
   exported predictions can be scored. Do not redistribute dataset images
   whose licence forbids it; use self-generated/synthetic crops or images
   you have rights to ship.

Then rebuild. The app lists whatever it finds in `test_images/` at runtime.
