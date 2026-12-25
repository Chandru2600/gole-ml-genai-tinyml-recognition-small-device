# Assets (included since V2, 2026-12-25)

- `gole_int8.tflite` — the real full-int8 two-head model, byte-identical
  to `../../../../models/gole_tiny_int8.tflite` (20,544 bytes, SHA-256
  `e59e537d0015eca31c26c9ce32ff4dee31a28c04d5890d23136f934e941d88e0`).
  Input `[1,32,32,1]` int8, scale 0.003921568859368563, zero-point
  -128, ink=1. RAW outputs: index 0 = modifier, index 1 = main.
- `test_images/pair_NN.png` — 10 stored glyphs (00, 07, 13, 25, 36, 42,
  58, 70, 81, 99), dark glyph on light background, rendered unmodified
  from the official GoleStandard PUA font by
  `../../../../scripts/make_test_assets.py`. The V1 versions of these
  files were blank solid-grey (asset-generation bug, fixed in V2);
  every current file is asserted non-blank by the generator and by
  `../../../../tests/test_cross_platform.py`.

Gole Number System(TM) by eSetu Solutions Pvt. Ltd. - https://www.esetu.in
Symbol artwork under the Gole Number System Community Licence v1.0;
the font file itself is not bundled.
