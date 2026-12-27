# Writing code with Smart CUDA v0.3

Smart CUDA is a header-only C++17 library for CUDA. Memory knows who frees it, `=` moves data, and you write normal kernels. This page is the whole API. Do not use names that are not listed here, and do not mix in the older v0.2 API (`smartArray`, `smartArrayWrapper`, `scopeLocal`).

```C++
#include "smartCuda_lib/smartCuda_030.h"

// out[i, j] = in[i, j] * factor
__global__ void scale(smartView<const float> in, smartView<float> out, float factor)
{
	smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return; // always check: there can be extra threads
	out(i, j) = in(i, j) * factor;
}

int main()
{
	std::vector<float> image(640 * 480, 1.0f);

	auto in = smartOwn<float>(640, 480); // zeroed GPU memory, freed automatically
	auto out = smartOwn<float>(640, 480);

	in = image;                                   // CPU to GPU
	smartLaunch(scale, out.shape(), in, out, 2.0f);
	image = out.toVector();                       // GPU to CPU, waits for the kernel

	printf("%g\n", image[0]);
}
```

Compile: `nvcc -std=c++17 -I<repo>/smartCudaTest/smartCudaTest file.cu`. Or with CMake: link to `smartCuda`.

## Memory
`T` is any plain data type. Sizes are `x`, or `x, y`, up to 4 dimensions. Without a location, memory is on the current GPU.

| Call | Who frees it |
|---|---|
| `auto a = smartOwn<T>(x, y);` | freed at the end of the scope. **The default choice** |
| `auto k = smartKeep<T>(x, y);` | lives after the scope, until `k.clean()`, `smartClean(pointer)` or `smartCleanAll()` |
| `auto b = smartBorrow(pointer, x, y);` | never freed: use it for GPU pointers that belong to other code |
| `auto h = smartBorrow(vector);` | never freed: a `std::vector` as CPU memory |

* Other locations: `smartOwn<T, smartHost>(n)` (CPU), `smartOwn<T, smartPinnedHost>(n)` (CPU, also usable in kernels), `smartBorrow<smartHost>(pointer, n)`.
* The type is `smartMemory<T>` or `smartMemory<T, location>`, for class members and parameters. Pass it to functions by reference: it cannot be copied. It can be returned from functions and moved into containers.
* `smartMemory<T> a;` is empty. The first `=` allocates it, with the shape of the source.

## Moving data
A copy is a snapshot, a borrow is the live state: `before = now;` keeps this moment, `now.borrow()` always shows the current values.

* `a = b;` copies the data between any two places, including two GPUs. It never changes who owns the memory. The number of elements must match.
* `a = vector;`, `a = cArray;`, `a = {1, 2, 3};` also work. To copy into an existing vector: `smartBorrow(vector) = a;`
* `a.toVector()` copies everything to a new `std::vector`. `a.get(i, j)` copies one element: only for checking results, never in a loop.
* `a.slice(start, count)` borrows a part along the last dimension: elements in 1D, rows in 2D, planes in 3D. `a.slice(0, 10) = b.slice(5, 10);` copies a part. It must not outlive `a`.
* `swap(a, b);` exchanges two arrays without copying, for simulations. Do not write `std::swap`.
* CPU memory can be used directly: `h(i, j) = 1;`. GPU memory cannot.
* `a.size()`, `a.sizeX()`..`a.sizeW()`, `a.data()` (the pointer), `a.device()`, `a.owns()`, `a.clean()` (free now).

## Kernels
* Parameters: `smartView<const T>` to read, `smartView<T>` to write, and plain values. Pass the `smartMemory` itself in the call, not `.data()`.
* In a kernel: `a[i]` is the position in memory order, `a(x, y, z)` the element. `x` is the fastest direction: `a(x, y)` is `a[x + sizeX * y]`. Also `a.size()`, `a.sizeX()`...
* `smartLaunch(kernel, n, arguments...)` runs it for every `smartX()` below `n`. Use `{nx, ny}`, `{nx, ny, nz}` or `a.shape()` for `smartY()` and `smartZ()`. It runs on the GPU that holds the arrays, and returns before the kernel is done.
* Name the types of a template kernel: `smartLaunch(twice<float>, n, a);`
* Atomics: `atomicAdd(&a[i], 1);`. `<<<blocks, threads>>>` works too, for example for shared memory.
* Do not read and write the same array if a thread needs its neighbours: write to a second array, then `swap`.

## Sorting, sums and scans
Use Thrust, which comes with CUDA, on the pointers:
```C++
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
float total = thrust::reduce(thrust::device, a.data(), a.data() + a.size());
```

## Several GPUs
`smartDeviceCount()` is the number of GPUs. Memory made inside `{ smartOnDevice gpu(1); ... }` is on GPU 1. All arrays of one kernel must be on the same GPU.

## Errors
Failures throw `smartError` (a `std::exception`) with an explanation. `smartWait()` waits for all kernels on the current GPU and throws if one failed. Copying to the CPU also waits.

## Checking results
* `smartSave(a, "a.png");` saves 1D or 2D data as a picture, one pixel for each element. Optional: `low, high, smartGray`.
* `smartStats s = smartMeasure(a);` gives `s.low`, `s.high`, `s.mean`, `s.count`, and `s.bad`, the number of NaN and infinite values.

## Pipelines
For several steps on data of the same type and size. Each kernel has the input first, the output second, then its extra arguments:
```C++
smartPipeline<float> p;
p.add("scale", scale, 2.0f);
p.add("other", [](const smartMemory<float> &in, smartMemory<float> &out) { /* any launches or Thrust calls */ });
auto result = p.run(in);       // borrowed, valid until the next run. do not free it
p.layer("scale").get(0, 0);    // output of any stage. layer(0) is the input
p.save("snapshots");           // all layers as pictures, and layers.txt with their values and times
```
The input is borrowed if it is on the GPU: do not free or change it while you look at `layer(0)`. A temporary is taken over. Memory passed as an extra argument is borrowed too, and must live as long as the pipeline. Also: `p.enable("scale", false)`, `p.milliseconds(1)`, `p.size()`, `p.name(1)`.

## Live view (optional, needs GLFW)
```C++
#include "smartCuda_lib/smartCuda_window.h"
smartWindow window(800, 600, "title");
while (window.isOpen()) { /* launch kernels */ window.show(a, 0, 1); }
```
`show(a, low, high)` draws 1D or 2D data as colors. Without `low` and `high` it uses the smallest and largest values. `window.show(p)` shows a pipeline, `window.compare(before, after)` two arrays with a divider, and `window.overlay(data, effect)` an effect on top of the data. Link to `smartCudaWindow` with CMake, or add `-lglfw -lGL`.
