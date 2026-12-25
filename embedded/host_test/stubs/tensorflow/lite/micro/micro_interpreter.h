#pragma once
// Host stub of the TFLM API surface used by main.cc. NOT the real
// TensorFlow Lite Micro: Invoke() fabricates outputs (modifier=2,
// main=4) so the firmware's fill/decode/report logic can run on host.
#include <cstdint>
#include <cstring>
#include "tensorflow/lite/micro/schema/schema_generated.h"

enum TfLiteType { kTfLiteFloat32, kTfLiteInt8, kTfLiteUInt8 };
enum TfLiteStatus { kTfLiteOk, kTfLiteError };
struct TfLiteDims { int size; int data[4]; };
struct TfLiteTensor {
  int bytes = 0;
  TfLiteType type = kTfLiteInt8;
  union { float* f; int8_t* int8; uint8_t* uint8; } data{};
  struct { float scale; int zero_point; } params{0.003921568859368563f, -128};
  TfLiteDims* dims = nullptr;
};
namespace tflite {
template <int N>
struct MicroMutableOpResolver {
  void AddConv2D() {}
  void AddDepthwiseConv2D() {}
  void AddMaxPool2D() {}
  void AddMean() {}
  void AddFullyConnected() {}
  void AddSoftmax() {}
};
struct MicroInterpreter {
  static int8_t in_buf[1024];
  static int8_t mod_buf[10];
  static int8_t main_buf[10];
  TfLiteTensor in{}, mod{}, main_{};
  TfLiteDims in_dims{4, {1, 32, 32, 1}};
  TfLiteDims out_dims{2, {1, 10}};
  template <typename Resolver>
  MicroInterpreter(const Model*, Resolver&, uint8_t*, int) {
    in.bytes = 1024; in.data.int8 = in_buf; in.dims = &in_dims;
    mod.bytes = 10; mod.data.int8 = mod_buf; mod.dims = &out_dims;
    mod.params = {0.00390625f, -128};
    main_.bytes = 10; main_.data.int8 = main_buf; main_.dims = &out_dims;
    main_.params = {0.00390625f, -128};
  }
  TfLiteStatus AllocateTensors() { return kTfLiteOk; }
  size_t arena_used_bytes() const { return 21504; }  // stub value
  TfLiteTensor* input(int) { return &in; }
  TfLiteTensor* output(int i) { return i == 0 ? &mod : &main_; }
  size_t outputs_size() const { return 2; }
  TfLiteStatus Invoke() {
    for (int i = 0; i < 10; ++i) { mod_buf[i] = -100; main_buf[i] = -100; }
    mod_buf[2] = 100;   // modifier digit 2
    main_buf[4] = 100;  // main digit 4 -> pair 42
    return kTfLiteOk;
  }
};
inline int8_t MicroInterpreter::in_buf[1024] = {};
inline int8_t MicroInterpreter::mod_buf[10] = {};
inline int8_t MicroInterpreter::main_buf[10] = {};
}  // namespace tflite
