#pragma once
#include <cstdio>
#include <cstdarg>
inline void MicroPrintf(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); std::vprintf(fmt, ap); va_end(ap);
  std::printf("\n");
}
