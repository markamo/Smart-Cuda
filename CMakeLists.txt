cmake_minimum_required(VERSION 3.18)
project(SmartCuda VERSION 0.2.1 LANGUAGES CXX CUDA)

# Header-only library: link to smartCuda, then #include "smartCuda_lib/smartCuda.h"
add_library(smartCuda INTERFACE)
target_include_directories(smartCuda INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/smartCudaTest/smartCudaTest)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  add_executable(smartCudaDemo smartCudaTest/smartCudaTest/kernel.cu)
  target_link_libraries(smartCudaDemo PRIVATE smartCuda)

  enable_testing()
  # two files, so that including the library from several sources is tested too
  add_executable(smartCudaTests tests/tests.cu tests/second_file.cu)
  target_link_libraries(smartCudaTests PRIVATE smartCuda)
  add_test(NAME smartCudaTests COMMAND smartCudaTests)

  # v0.3 core, in development
  add_executable(smartCudaTestsV030 tests/tests_v030.cu)
  add_executable(addExample examples/add_v030.cu)
  foreach(target smartCudaTestsV030 addExample)
    target_link_libraries(${target} PRIVATE smartCuda)
    target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
  endforeach()
  add_test(NAME smartCudaTestsV030 COMMAND smartCudaTestsV030)
  add_test(NAME smartCudaKeptReport COMMAND smartCudaTestsV030 leak)
  set_tests_properties(smartCudaKeptReport PROPERTIES PASS_REGULAR_EXPRESSION "1024 bytes of device memory kept at .*tests_v030.cu:[0-9]+ were never cleaned")
endif()
