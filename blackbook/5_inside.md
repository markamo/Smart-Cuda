# 5. How it works inside

You do not need this chapter to use the library. It helps when you want to change it, or to know what it does behind your back.

## The files
All are in `smartCudaTest/smartCudaTest/smartCuda_lib/smartCuda_v030`, about 8900 lines:

| File | |
|---|---|
| `smartTarget.hpp` | what the library runs on, and work on all cores |
| `smartTarget_cuda.hpp`, `smartTarget_cpu.hpp` | everything that is different on a GPU and a CPU |
| `smartMemory.hpp` | own, keep, borrow and `=` |
| `smartLaunch.hpp`, `smartFor.hpp` | kernels and loops |
| `smartAlgorithms.hpp` | sums, sorting, scans |
| `smartImage.hpp`, `smartDraw.hpp`, `smartPage.hpp`, `smartWindow.hpp` | pictures, 3D, pages of charts, and windows |
| `smartTimer.hpp`, `smartPipeline.hpp` | measuring and pipelines |

## Who frees the memory?
A `smartMemory` is a pointer, four sizes, the number of the GPU, and one of three words: owned, kept or borrowed.

```
              end of the scope     clean()
owned         frees                frees
kept          leaves it            frees, and removes it from the list
borrowed      leaves it            leaves it
```

* When memory is moved, the pointer goes to the new variable, and the old one becomes empty. So only one variable can own it.
* `=` never changes the word. It only copies bytes.
* Kept memory is in a list with the file and line that made it. What is left at the end of the program is reported.

## What `=` does
It calls `cudaMemcpy` with `cudaMemcpyDefault`: CUDA itself finds out where both pointers are. This also works between two GPUs. Before copying, the sizes are compared, and an overlap of both parts is refused.

An empty variable first gets memory with the shape of the source.

## What happens at `smartLaunch`
1. The compiler checks that every argument fits the kernel.
2. Every array says on which GPU it is. If they differ, this is an error.
3. That GPU is selected, until the kernel is started.
4. The shape is rounded up to blocks.
5. Each `smartMemory` becomes a `smartView`: its pointer and sizes, copied to the kernel.
6. `kernel<<<blocks, threads>>>(...)`, and a check that it could start.

All of this takes about 1 microsecond more than `<<<>>>` alone.

## What `smartFor` turns into
```
smartFor(i, n, a, b) { b[i] = a[i] * f; };
```
becomes, a little simplified:
```
loopOver(place, n, a, b) = [=] __device__ (smartSize i, smartView<float, smartWrite> a, smartView<float, smartWrite> b) { b[i] = a[i] * f; };
```
* `[=]` copies `f` into the loop. The arrays become parameters with the same names, which hide the ones outside. That is why they have to be listed.
* The `=` of the loop gets the body, copies CPU arrays to the GPU, launches a kernel that calls the body, and copies the results back.
* This is why the `;` at the end is needed.

A kernel has three directions. So in `smartFor4D`, the third one counts through `k` and `w` together, and the loop splits them again.

`smartGroups` and `smartWave` start one kernel after the other, for the steps that can run together.

## What `smartTogether` turns into
```
smartTogether { part[smartXlocal()] = mine; };
```
becomes, a little simplified, on the GPU and on the CPU:
```
[=] { part[smartXlocal()] = mine; }();  __syncthreads();
for (every thread of the block) [=] { part[smartXlocal()] = mine; }();
```
* On the CPU, the kernel is called **once for each block**, and each part is a loop over the threads. When the loop ends, all threads are done with the part. So the barrier costs nothing.
* This is why positions must be inside the parts: outside, there is no single thread.
* `[=]` copies the variables from outside, and copies cannot be changed. Without this rule, `int sum` would belong to one thread on the GPU, and to the whole block on the CPU.
* A `smartCarry` is a normal variable on the GPU. On the CPU, it is an array with a place for each thread.

`smartBarrier()` can be anywhere in a kernel, so the CPU cannot turn it into loops. Instead, every thread gets its own stack, and the core jumps to the next thread at the barrier. For a block of 1024 threads, these are 1024 jumps at every barrier: the blur in `examples/blocks.cu` is about 10 times slower with it.

## The version for the CPU
`smartTarget_cpu.hpp` defines the same names without CUDA. A kernel is a normal function, `smartX()` reads a variable that belongs to the core, and `smartLaunch` calls the kernel for all positions, on all cores with OpenMP. It starts on one core, and wakes the others only if about 1 ms of work is left.

"GPU memory" is then normal memory, but the same rules are checked. So a program that works on the CPU is ready for `nvcc`. For another kind of accelerator, one more file like these two would be needed. There is none yet.

## The window
```
your data ──► a kernel turns values into colors ──► buffer of the graphics card ──► texture ──► screen
              the GPU of the data                     borrowed by CUDA
```
OpenGL makes the buffer, and CUDA borrows it for each frame. So the picture never leaves the GPU. If the data is on another GPU, or CUDA cannot share with the screen, the colors are copied through the CPU. `window.device()` is -1 then.

Points add light to pixels with atomics, in whole numbers, so that the picture does not depend on the order. For balls, every pixel keeps the nearest one. For volumes, a ray for each pixel walks through the data.

## The page
A page is one picture, and every part of it is drawn by kernels, so the same code draws in a window, into a file, and on the CPU. A line launches one thread for each piece, and a scatter chart one for each point. Many threads can want the same pixel. So they do not write a color, but one number of 64 bits: who wins in the high half, the color in the low half. `atomicMax` keeps the largest, and the picture does not depend on which thread was first. A second kernel mixes this into the picture.

Solid things in 3D work the same way, with `atomicMin` and the distance in the high half: the nearest wins, whether it is a ball, a triangle or a line of a flow. `surface` has no list of triangles. A kernel looks at every cube of 8 elements, cuts it into 6 tetrahedra, finds the triangles in them, and draws them at once. This is like marching cubes, but needs no tables. `smartTriangles` runs the same kernel twice: the first time it only counts.

Between two views, a page keeps the last picture and mixes it with the new one. The old one stands still, and the new one is live from the start.

`page.update("name", data)` repeats the call that made the layer, with the settings it had. `page.update(now, next)` compares addresses: every layer that looks into one of the two arrays gets the same place in the other one.

A pipeline is drawn from left to right. A stage is one column after the last layer that it reads, and long arrows look for a free height between the boxes.

Terrain and volumes use one ray for each pixel. For more than 20 000 points, `atomicAdd` counts them on each pixel, and the logarithm of the count becomes the brightness.

The mouse and the keys arrive in one small struct. `tests/tests_page.cu` fills it itself, and so tests moving, zooming and flying without a window.

## How it is tested
* Tests for every part, on the GPU and on the CPU, with CUDA 12.0 and 13.1: `ctest --test-dir build`.
* The examples compare themselves with theory or with published numbers.
* Every block of code in chapters 1, 2, 3, 6, 7 and 8 is compiled and run by `blackbook/extract.py`. The programs of chapter 4 must all draw the same picture.
