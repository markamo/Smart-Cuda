# Tutorials

Each one is a short text and a complete program. Do them in order, or start with 4 if you want to see something first.

| | You learn |
|---|---|
| [1. Memory](1_memory.md) | Own, keep, borrow, and copying with `=` |
| [2. Kernels and loops](2_kernels.md) | Running code on the GPU, and its two rules |
| [3. Measuring and checking](3_speed.md) | Is it faster, and is it still right? |
| [4. A live window](4_window.md) | Seeing your data while it is computed |
| [5. 3D](5_scene.md) | Volumes, points and balls |
| [6. A complete graphics pipeline](6_graphics.md) | How a picture is made, from data to light and shadow |
| [7. Simulating flow](7_flow.md) | CFD, and how to check it |

## Before you start
From the folder of the repository:
```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
./build/tutorialMemory
```
The last four need a window library: `sudo apt install libglfw3-dev`, or add `-DSMARTCUDA_WINDOW=ON` to the first line.

No NVIDIA GPU? Every program is also built for the CPU, with `Cpu` at the end of its name: `./build/tutorialMemoryCpu`.
