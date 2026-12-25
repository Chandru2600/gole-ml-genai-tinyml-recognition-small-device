// Gole pair recogniser on ESP32-S3 via TensorFlow Lite Micro (ESP-IDF).
//
// Model contract (same as the Android app):
//   input  [1, 32, 32, 1] int8, ink=1/background=0 normalised glyph
//   output 0: modifier digit 0-9, output 1: main digit 0-9
//   (TFLite lists outputs in reverse order; verified 2026-12-25)
//   pair = main * 10 + modifier
//
// Input comes from a stored test array (test_image.h); no camera is wired
// up. Results and per-inference latency go to the serial console.
//
// Honest status (2026-12-25): written without an ESP-IDF toolchain or a
// board. NOT compiled, NOT flashed, NOT run. model_data.h and
// test_image.h are placeholders. No latency/memory figure in this
// repository comes from this firmware.
//
// TFLM API note: this targets the esp-tflite-micro component (Espressif's
// TFLite Micro port, which bundles esp-nn optimised kernels). Recent TFLM
// removed the ErrorReporter constructor argument in favour of MicroPrintf;
// if the pinned component version still requires an ErrorReporter, add a
// tflite::MicroErrorReporter and pass it to MicroInterpreter. Record the
// exact component/ESP-IDF versions with any measured result.

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "test_image.h"

namespace {

const char* kTag = "gole_tflm";

// ---------------------------------------------------------------------------
// Tensor arena sizing.
//
// The arena holds input/output tensors, all intermediate activations, and
// TFLM bookkeeping. It does NOT hold the model weights (those stay in
// flash via the const array) or the interpreter object itself.
//
// Estimation method (do this with the real model, then verify on-device):
//   1. Input tensor: 32*32*1 int8 = 1,024 B. Outputs: 2 x 10 int8 = 20 B.
//   2. Largest intermediate activation: for a small CNN on 32x32 input the
//      first conv output dominates, e.g. 32x32x16 int8 = 16,384 B or
//      32x32x32 = 32,768 B depending on channel counts. TFLM's greedy
//      memory planner reuses buffers whose lifetimes do not overlap, so
//      peak is roughly the two largest simultaneously-live activations,
//      not the sum of all layers.
//   3. Add per-tensor overhead/alignment (tens of tensors x ~64-128 B)
//      and scratch buffers some kernels request.
//   4. Start generous (128 KiB below; ESP32-S3 has 512 KiB internal SRAM)
//      and read interpreter.arena_used_bytes() after AllocateTensors() --
//      printed at boot -- then shrink the arena to used + ~10% headroom
//      and report BOTH numbers. arena_used_bytes() is the only honest
//      figure; the estimate above is just a starting point.
//
// Whether 128 KiB is enough for the actual trained model is UNVERIFIED:
// no model existed when this was written. If AllocateTensors() fails,
// increase the arena (or move it to PSRAM, accepting slower access) and
// say so in the report.
constexpr int kTensorArenaSize = 128 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

constexpr int kWarmupRuns = 5;
constexpr int kTimedRuns = 50;

int ArgMax(const float* scores, int count) {
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (scores[i] > scores[best]) best = i;
  }
  return best;
}

// Copies the stored 32x32 grayscale image into the input tensor, applying
// the tensor's dtype and quantisation parameters. Pixel convention must
// match training (assumed: luminance/255, dark glyph on light background,
// no inversion -- same assumption as the Android app).
bool FillInput(TfLiteTensor* input) {
  const int pixels = kTestImageWidth * kTestImageHeight;
  if (input->bytes < static_cast<size_t>(pixels) &&
      input->type != kTfLiteFloat32) {
    MicroPrintf("input tensor too small: %d bytes", input->bytes);
    return false;
  }
  for (int i = 0; i < pixels; ++i) {
    const float v = kTestImage[i] / 255.0f;
    switch (input->type) {
      case kTfLiteFloat32:
        input->data.f[i] = v;
        break;
      case kTfLiteInt8: {
        const float scale = input->params.scale;
        const int zp = input->params.zero_point;
        int q = (scale > 0.0f)
                    ? static_cast<int>(std::lround(v / scale)) + zp
                    : static_cast<int>(std::lround(v * 255.0f)) - 128;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        input->data.int8[i] = static_cast<int8_t>(q);
        break;
      }
      case kTfLiteUInt8: {
        const float scale = input->params.scale;
        const int zp = input->params.zero_point;
        int q = (scale > 0.0f)
                    ? static_cast<int>(std::lround(v / scale)) + zp
                    : static_cast<int>(std::lround(v * 255.0f));
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        input->data.uint8[i] = static_cast<uint8_t>(q);
        break;
      }
      default:
        MicroPrintf("unsupported input type %d", input->type);
        return false;
    }
  }
  return true;
}

// Reads up to `max_count` dequantised scores from an output tensor.
int ReadScores(const TfLiteTensor* output, float* scores, int max_count) {
  int count = 1;
  for (int i = 0; i < output->dims->size; ++i) count *= output->dims->data[i];
  if (count > max_count) count = max_count;
  for (int i = 0; i < count; ++i) {
    switch (output->type) {
      case kTfLiteFloat32:
        scores[i] = output->data.f[i];
        break;
      case kTfLiteInt8:
        scores[i] = (output->data.int8[i] - output->params.zero_point) *
                    output->params.scale;
        break;
      case kTfLiteUInt8:
        scores[i] = (output->data.uint8[i] - output->params.zero_point) *
                    output->params.scale;
        break;
      default:
        scores[i] = 0.0f;
        break;
    }
  }
  return count;
}

}  // namespace

extern "C" void app_main(void) {
  ESP_LOGI(kTag, "Gole TFLM benchmark starting (model %u bytes)",
           gole_model_len);
  ESP_LOGI(kTag, "free internal heap at boot: %u bytes",
           static_cast<unsigned>(
               heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));

  const tflite::Model* model = tflite::GetModel(gole_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    // Also the expected path while model_data.h is still the placeholder.
    MicroPrintf("model schema version %d != supported %d "
                "(placeholder model_data.h?)",
                model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // AllOpsResolver pulls in every kernel (larger firmware, simplest bring-
  // up). For a size-honest build, switch to MutableOpResolver registering
  // only the ops the trained graph uses and report the firmware size
  // difference.
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                              kTensorArenaSize);

  if (interpreter.AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors failed; arena %d bytes may be too small",
                kTensorArenaSize);
    return;
  }
  ESP_LOGI(kTag, "arena used: %u of %d bytes",
           static_cast<unsigned>(interpreter.arena_used_bytes()),
           kTensorArenaSize);

  TfLiteTensor* input = interpreter.input(0);
  if (interpreter.outputs_size() < 2) {
    MicroPrintf("expected 2 outputs (main, modifier), got %d",
                interpreter.outputs_size());
    return;
  }
  if (!FillInput(input)) return;

  // Warmup (untimed), then timed repetitions of Invoke() only. Input
  // filling is outside the timed region; on a camera build, capture +
  // preprocessing latency must be measured and reported separately.
  for (int i = 0; i < kWarmupRuns; ++i) {
    if (interpreter.Invoke() != kTfLiteOk) {
      MicroPrintf("Invoke failed during warmup");
      return;
    }
  }

  int64_t total_us = 0;
  int64_t min_us = INT64_MAX;
  int64_t max_us = 0;
  for (int i = 0; i < kTimedRuns; ++i) {
    const int64_t start = esp_timer_get_time();
    if (interpreter.Invoke() != kTfLiteOk) {
      MicroPrintf("Invoke failed at run %d", i);
      return;
    }
    const int64_t elapsed = esp_timer_get_time() - start;
    total_us += elapsed;
    if (elapsed < min_us) min_us = elapsed;
    if (elapsed > max_us) max_us = elapsed;
  }

  float main_scores[16];
  float modifier_scores[16];
  const int modifier_count =
      ReadScores(interpreter.output(0), modifier_scores, 16);
  const int main_count =
      ReadScores(interpreter.output(1), main_scores, 16);
  const int main_digit = ArgMax(main_scores, main_count);
  const int modifier_digit = ArgMax(modifier_scores, modifier_count);
  const int pair = main_digit * 10 + modifier_digit;

  // Serial output: one machine-readable line plus a human summary.
  printf("GOLE_RESULT pair=%02d main=%d modifier=%d expected=%d "
         "avg_us=%lld min_us=%lld max_us=%lld runs=%d arena_used=%u "
         "arena_size=%d model_bytes=%u free_internal_heap=%u\n",
         pair, main_digit, modifier_digit, kTestImageExpectedPair,
         static_cast<long long>(total_us / kTimedRuns),
         static_cast<long long>(min_us),
         static_cast<long long>(max_us), kTimedRuns,
         static_cast<unsigned>(interpreter.arena_used_bytes()),
         kTensorArenaSize, gole_model_len,
         static_cast<unsigned>(
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  ESP_LOGI(kTag,
           "pair=%02d (main=%d modifier=%d), avg latency %lld us over %d runs",
           pair, main_digit, modifier_digit,
           static_cast<long long>(total_us / kTimedRuns), kTimedRuns);
}
