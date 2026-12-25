#pragma once
#define TFLITE_SCHEMA_VERSION 3
namespace tflite {
struct Model { int version() const { return TFLITE_SCHEMA_VERSION; } };
inline const Model* GetModel(const void*) { static Model m; return &m; }
}  // namespace tflite
