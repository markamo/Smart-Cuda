cmake_minimum_required(VERSION 3.18)
project(SmartCuda VERSION 0.2.1 LANGUAGES CXX CUDA)

# Header-only library: link to smartCuda, then #include "smartCuda_lib/smartCuda.h"
add_library(smartCuda INTERFACE)
target_include_directories(smartCuda INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/smartCudaTest/smartCudaTest)

# smartWindow, for live views: link to smartCudaWindow, then #include "smartCuda_lib/smartCuda_window.h"
find_package(glfw3 3.3 QUIET)
if(glfw3_FOUND)
  set(SMARTCUDA_WINDOW_DEFAULT ON)
else()
  set(SMARTCUDA_WINDOW_DEFAULT OFF)
endif()
option(SMARTCUDA_WINDOW "Build smartWindow. Downloads GLFW if it is not installed" ${SMARTCUDA_WINDOW_DEFAULT})
if(SMARTCUDA_WINDOW)
  if(NOT TARGET glfw)
    include(FetchContent)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw
      URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip
      URL_HASH SHA256=b5ec004b2712fd08e8861dc271428f048775200a2df719ccf575143ba749a3e9)
    FetchContent_MakeAvailable(glfw)
  endif()
  find_package(OpenGL REQUIRED)
  add_library(smartCudaWindow INTERFACE)
  target_link_libraries(smartCudaWindow INTERFACE smartCuda glfw OpenGL::GL)
endif()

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

  if(SMARTCUDA_WINDOW)
    add_executable(smartCudaTestsWindow tests/tests_window.cu)
    add_executable(heatExample examples/heat.cu)
    add_executable(pipelineExample examples/pipeline.cu)
    foreach(target smartCudaTestsWindow heatExample pipelineExample)
      target_link_libraries(${target} PRIVATE smartCudaWindow)
      target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
    endforeach()
    add_test(NAME smartCudaTestsWindow COMMAND smartCudaTestsWindow)
    set_tests_properties(smartCudaTestsWindow PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
