# ESP-IDF project root. Requires ESP-IDF v5.x with the esp-tflite-micro
# component (see main/idf_component.yml). Not built in this repo's
# authoring environment (no toolchain) -- see README.md.
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(gole_tflm_benchmark)
