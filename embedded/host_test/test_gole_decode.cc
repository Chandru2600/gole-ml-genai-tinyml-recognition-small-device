// Host test for the ESP32-S3 firmware logic. Compiles the real
// embedded/main/main.cc against stub ESP-IDF/TFLM headers (stubs/) and
// checks gole_decode.h, model_data.h and test_image.h against the
// Python cross-platform vectors. This verifies logic on the host CPU;
// it is NOT an ESP-IDF build and NOT a device measurement.
//
// Build & run (from repo root):
//   mkdir -p build && g++ -std=c++17 -Wall -Wextra
//       -I embedded/host_test/stubs -I embedded/main
//       embedded/host_test/test_gole_decode.cc embedded/main/main.cc
//       -o build/test_gole_decode && ./build/test_gole_decode
//   (Windows: use g++ from MSYS2/MinGW or WSL; output is
//    build\\test_gole_decode.exe there.)
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "gole_decode.h"
#include "model_data.h"
#include "test_image.h"

extern "C" void app_main(void);

static int failures = 0;
#define CHECK(cond, msg)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("FAIL %s (line %d)\n", msg, __LINE__);        \
      ++failures;                                               \
    } else {                                                    \
      std::printf("PASS %s\n", msg);                            \
    }                                                           \
  } while (0)

int main() {
  // Quantisation contract (scale/zp read from the real .tflite).
  CHECK(gole::QuantiseInt8(0.0f, gole::kExpectedInputScale,
                           gole::kExpectedInputZeroPoint) == -128,
        "quantise background 0 -> -128");
  CHECK(gole::QuantiseInt8(1.0f, gole::kExpectedInputScale,
                           gole::kExpectedInputZeroPoint) == 127,
        "quantise ink 1 -> 127");
  // 0.5/scale = 127.49999 (scale is slightly above 1/255), so -1 not 0.
  CHECK(gole::QuantiseInt8(0.5f, gole::kExpectedInputScale,
                           gole::kExpectedInputZeroPoint) == -1,
        "quantise 0.5 -> -1");
  CHECK(std::fabs(gole::Dequantise(-128, gole::kExpectedOutputScale,
                                   gole::kExpectedOutputZeroPoint)) < 1e-9,
        "dequantise -128 -> 0");
  CHECK(std::fabs(gole::Dequantise(127, gole::kExpectedOutputScale,
                                   gole::kExpectedOutputZeroPoint) -
                  0.99609375f) < 1e-9,
        "dequantise 127 -> 0.99609375");

  // Raw output order: index 0 modifier, index 1 main.
  float modifier[10] = {0, 0, 0.9f, 0, 0, 0, 0, 0, 0, 0};
  float main_scores[10] = {0, 0, 0, 0, 0.9f, 0, 0, 0, 0, 0};
  gole::DecodedPair d = gole::DecodeRawOutputs(modifier, 10, main_scores, 10);
  CHECK(d.main_digit == 4 && d.modifier_digit == 2 && d.pair() == 42,
        "decode raw [modifier,main] -> pair 42");

  // Stored test image must be a real glyph, not blank (V1 bug: solid 245).
  int mn = 255, mx = 0, ink = 0;
  long sum = 0;
  for (int i = 0; i < 32 * 32; ++i) {
    int v = kTestImage[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    if (v > 127) ++ink;
    sum += v;
  }
  std::printf("test_image min=%d max=%d mean=%.1f ink_px=%d expected=%d\n",
              mn, mx, sum / 1024.0, ink, kTestImageExpectedPair);
  CHECK(mn < 26 && mx > 229 && ink > 50, "test_image non-blank, ink=1");
  CHECK(kTestImageExpectedPair == 42, "test_image expected pair 42");

  // Model header must be the real int8 model.
  CHECK(gole_model_len == 20544, "model_data length 20544");
  CHECK(std::memcmp(gole_model_data + 4, "TFL3", 4) == 0,
        "model_data TFL3 magic");

  // Firmware path with stub TFLM: stub Invoke returns modifier=2,
  // main=4, so app_main must report pair=42.
  std::printf("--- app_main (host stub, not a device) ---\n");
  app_main();
  std::printf("--- end app_main ---\n");

  std::printf(failures ? "RESULT: %d FAILURES\n" : "RESULT: ALL PASS\n",
              failures);
  return failures ? 1 : 0;
}
