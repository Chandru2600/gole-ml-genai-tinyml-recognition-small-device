// Pure quantisation / decoding logic for the Gole pair recogniser,
// shared by the ESP32-S3 firmware (main.cc) and the host test
// (embedded/host_test/test_gole_decode.cc). No ESP-IDF or TFLM headers.
//
// Model contract, read from the actual gole_tiny_int8.tflite on
// 2026-12-25 (firmware still reads scale/zero-point from the tensors at
// runtime; these constants are the expected values for tests):
//   input [1,32,32,1] int8, scale 0.003921568859368563 (=1/255),
//   zero-point -128; normalised input ink=1, background=0.
//   RAW output index 0 = modifier (units), index 1 = main (tens).
//   Sorting outputs by tensor name (StatefulPartitionedCall_1:0 first)
//   would give [main, modifier] instead -- do not sort.
//   both outputs int8, scale 0.00390625 (=1/256), zero-point -128.
//   pair = 10 * main + modifier.
#pragma once

#include <cmath>
#include <cstdint>

namespace gole {

constexpr float kExpectedInputScale = 0.003921568859368563f;
constexpr int kExpectedInputZeroPoint = -128;
constexpr float kExpectedOutputScale = 0.00390625f;
constexpr int kExpectedOutputZeroPoint = -128;
constexpr int kRawIndexModifier = 0;
constexpr int kRawIndexMain = 1;

// q = clip(round(v/scale) + zero_point, -128, 127); scale<=0 fallback
// maps [0,1] onto the full int8 range.
inline int8_t QuantiseInt8(float value, float scale, int zero_point) {
  int q = (scale > 0.0f)
              ? static_cast<int>(std::lround(value / scale)) + zero_point
              : static_cast<int>(std::lround(value * 255.0f)) - 128;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return static_cast<int8_t>(q);
}

inline uint8_t QuantiseUInt8(float value, float scale, int zero_point) {
  int q = (scale > 0.0f)
              ? static_cast<int>(std::lround(value / scale)) + zero_point
              : static_cast<int>(std::lround(value * 255.0f));
  if (q < 0) q = 0;
  if (q > 255) q = 255;
  return static_cast<uint8_t>(q);
}

// v = (q - zero_point) * scale.
inline float Dequantise(int q, float scale, int zero_point) {
  return (scale > 0.0f) ? (q - zero_point) * scale
                        : static_cast<float>(q);
}

inline int ArgMax(const float* scores, int count) {
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (scores[i] > scores[best]) best = i;
  }
  return best;
}

struct DecodedPair {
  int main_digit;
  int modifier_digit;
  int pair() const { return main_digit * 10 + modifier_digit; }
};

// Decode from RAW interpreter output order:
// raw_outputs[0] = modifier scores, raw_outputs[1] = main scores.
inline DecodedPair DecodeRawOutputs(const float* modifier_scores,
                                    int modifier_count,
                                    const float* main_scores,
                                    int main_count) {
  return DecodedPair{ArgMax(main_scores, main_count),
                     ArgMax(modifier_scores, modifier_count)};
}

}  // namespace gole
