# Tutorials

Each one is a short text and a complete program. Do them in order, or start with 4 if you want to see something first. Lessons 8 to 12 are about complete programs. Lesson 13 is about faster kernels, and you can read it any time after lesson 3.

| | You learn |
|---|---|
| [1. Memory](1_memory.md) | Own, keep, borrow, and copying with `=` |
| [2. Kernels and loops](2_kernels.md) | Running code on the GPU, and its two rules |
| [3. Measuring and checking](3_speed.md) | Is it faster, and is it still right? |
| [4. A live window](4_window.md) | Seeing your data while it is computed |
| [5. 3D](5_scene.md) | Volumes, points and balls |
| [6. A complete graphics pipeline](6_graphics.md) | How a picture is made, from data to light and shadow |
| [7. Simulating flow](7_flow.md) | CFD, and how to check it |
| [8. Colliding galaxies](8_nbody.md) | A complete n-body program, step by step: formula, kernel, check, window, speed |
| [9. An ocean](9_ocean.md) | A complete program with an FFT: wave theory, cuFFT, sharp crests, light on water |
| [10. A network that reads digits](10_digits.md) | A neural network as a pipeline: from PyTorch to four kernels |
| [11. From terrain to rivers](11_rivers.md) | A pipeline with branches and joins, and a dictionary for GStreamer users |
| [12. A flood in 3D](12_flood.md) | Shallow water on real terrain, exact checks, and drawing it with one ray for each pixel |
| [13. Threads that work together](13_blocks.md) | Blocks, shared memory, and waiting for each other: kernels in parts |

You have a program for v0.2? Read [how to switch](../blackbook/7_from_v0.2.md).

To look something up later, use the [blackbook](../blackbook/README.md).

## Before you start
From the folder of the repository:
```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
./build/tutorialMemory
```
Lessons 4 to 12 need a window library: `sudo apt install libglfw3-dev`, or add `-DSMARTCUDA_WINDOW=ON` to the first line.

No NVIDIA GPU? Every program is also built for the CPU, with `Cpu` at the end of its name: `./build/tutorialMemoryCpu`.
