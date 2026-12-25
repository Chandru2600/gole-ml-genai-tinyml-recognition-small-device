# Gole recogniser — TensorFlow Lite Micro on ESP32-S3

Embedded deployment path for the int8 two-head Gole pair recogniser
(main 0-9 + modifier 0-9, 32x32 grayscale input), running from a stored
test image and reporting pair + latency over serial.

## Honest status (2026-12-25)

- **Not compiled, not flashed, not run.** Authored on a machine with no
  ESP-IDF toolchain and no board. `main/model_data.h` and
  `main/test_image.h` are explicit placeholders; with them, the firmware
  is expected to stop at the schema-version check.
- No latency, arena-usage or accuracy figure in this repository comes
  from this firmware. Any such number must come from a real board run
  whose serial log is committed alongside it.
- `scripts/model_to_header.py` **was** syntax-checked and run on a dummy
  file with system Python 3.12 (see repo progress notes); that verifies
  the converter, not the firmware.

## Why ESP32-S3 (over Arduino Nano 33 BLE Sense)

- **Memory headroom:** 512 KiB internal SRAM (plus PSRAM on common
  variants) vs 256 KiB RAM on the Nano 33 BLE Sense — far more room for
  the tensor arena of a 32x32-input CNN without aggressive shrinking.
- **Speed:** dual-core Xtensa LX7 at 240 MHz with SIMD/vector instructions
  that Espressif's esp-nn kernels (bundled with esp-tflite-micro) exploit
  for int8 conv/depthwise ops, vs a 64 MHz Cortex-M4.
- **Cost/availability in India:** ESP32-S3-DevKitC-1 class boards are
  widely stocked and typically cheaper than the Nano 33 BLE Sense.
- **Toolchain:** ESP-IDF + the official `espressif/esp-tflite-micro`
  component is a maintained path; the Arduino TFLM library route has had
  long gaps in maintenance.
- Trade-off accepted: the Nano 33 BLE Sense has an onboard camera/mic/
  IMU and a gentler Arduino workflow; the ESP32-S3 needs an external
  camera module (e.g. OV2640/OV5640) for live capture, which this
  stored-image benchmark deliberately does not include yet.

Target board: ESP32-S3-DevKitC-1 (any flash/PSRAM variant; record the
exact variant, e.g. N16R8, with results).

## Wiring

Stored-image benchmark needs **no wiring** beyond USB:

- USB-C cable from the board's USB/UART port to the host (power + serial
  console at 115200 baud).
- No camera, display or external sensor in this version. Adding an
  OV2640 camera later means wiring the DVP interface (8 data lines,
  PCLK/VSYNC/HREF, XCLK, SCCB SDA/SCL, power/reset) per the board's
  camera pinout and measuring capture+preprocess latency separately —
  do not fold it silently into the Invoke() number.

## Build and flash (once a model and board exist)

Prerequisites: ESP-IDF v5.x installed and exported (`IDF_PATH` set),
Python 3 for the converter.

1. Generate the model header from the real int8 model:
   `python3 scripts/model_to_header.py path/to/gole_int8.tflite`
   (writes `main/model_data.h`; `--name`/`OUTPUT.h` overrides available).
2. Replace the placeholder in `main/test_image.h` with a real 32x32
   grayscale crop and set `kTestImageExpectedPair` to its true pair.
3. `idf.py set-target esp32s3`
4. `idf.py build` — first build downloads the esp-tflite-micro component
   declared in `main/idf_component.yml`. Pin/record resolved versions.
5. `idf.py -p <PORT> flash monitor` (e.g. `/dev/ttyACM0`, `COM3`).
6. Read the serial log: boot lines report free heap and
   `arena used: X of 131072 bytes`; the final `GOLE_RESULT ...` line is
   machine-readable (pair, expected, avg/min/max latency in µs over 50
   timed runs after 5 warmups, arena used/size, model bytes, free heap).
   Save the full log with the report.

## Tensor arena

`kTensorArenaSize` starts at 128 KiB in internal SRAM. The estimation
method (input/output sizes, dominant activations, planner reuse,
overhead) and the shrink-to-`arena_used_bytes()` procedure are documented
in `main/main.cc`. The starting size is **unverified** against the real
model; if `AllocateTensors()` fails, grow the arena (or move it to
PSRAM, declaring the latency impact) and report what was needed.

## Known limitations / next steps

- `AllOpsResolver` inflates firmware; switch to `MutableOpResolver` with
  only the graph's ops for a size-honest build.
- One stored image only; extend to an array of labelled crops for an
  on-device accuracy check, and keep the expected pairs honest.
- No camera path, no power measurement. Latency is Invoke()-only.
- Preprocessing convention (luminance/255, no inversion) must match
  training; verify before trusting the predicted pair.
