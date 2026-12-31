# Writing code with Smart CUDA v0.3

Smart CUDA is a header-only C++17 library for CUDA. The same program can also be compiled for the CPU. Memory knows who frees it, `=` moves data, and you write normal kernels. This page is the whole API. Do not use names that are not listed here, and do not mix in the older v0.2 API (`smartArray`, `smartArrayWrapper`, `scopeLocal`).

```C++
#include "smartCuda_lib/smartCuda_030.h"

// out[i, j] = in[i, j] * factor
smartCompute scale(smartView<float> in, smartView<float, smartWrite> out, float factor)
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

Compile: `nvcc -std=c++17 -I<repo>/smartCudaTest/smartCudaTest file.cu`. Or with CMake: link to `smartCuda`. Add `-O2 -DNDEBUG` for full speed (no index checks), and `-arch=sm_75` or whatever fits the GPU, or the first run can be slow.

For the CPU, without CUDA: `g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp -I<repo>/smartCudaTest/smartCudaTest -x c++ file.cu`. Or with CMake: `smartCudaCpuExecutable(name file.cu)`.

## Memory
`T` is any plain data type. Sizes are `x`, or `x, y`, up to 4 dimensions. Without a location, memory is on the current GPU.

| Call | Who frees it |
|---|---|
| `auto a = smartOwn<T>(x, y);` | freed at the end of the scope. **The default choice** |
| `auto k = smartKeep<T>(x, y);` | lives after the scope, until `k.clean()`, `smartClean(pointer)` or `smartCleanAll()` |
| `auto b = smartBorrow(pointer, x, y);` | never freed: use it for GPU pointers that belong to other code |
| `auto h = smartBorrow(vector);` | never freed: a `std::vector` as CPU memory |

* Other locations: `smartOwn<T, smartHost>(n)` (CPU), `smartOwn<T, smartPinnedHost>(n)` (CPU, also usable in kernels), `smartOwn<T, smartUnified>(n)` (one array for the CPU and the GPU: `a(i, j)` on the CPU, `a` in kernels. Slower than `=` if the CPU touches all of it), `smartBorrow<smartHost>(pointer, n)`.
* Pinned and unified memory: `a(i, j)` on the CPU does not wait for kernels. Call `smartWait()` before `a(i, j)`, to read or to write, if `smartLaunch`, operators (`a = b + c`), `smartTiles` or a pipeline (`p.run()`) use the array. Everything else that takes the array, such as `=` or `smartSave`, waits by itself.
* The type is `smartMemory<T>` or `smartMemory<T, location>`, for class members and parameters. Pass it to functions by reference: it cannot be copied. It can be returned from functions and moved into containers.
* `smartMemory<T> a;` is empty. The first `=` allocates it, with the shape of the source.

## Moving data
A copy is a snapshot, a borrow is the live state:

| | All of it | A part |
|---|---|---|
| The live state, which you can change | `a.borrow()` | `a.borrow(start, count)`, the same as `a.slice(start, count)` |
| The live state, read-only | `a.peek()` | `a.peek(start, count)` |
| A snapshot, as a new array | `a.copy()` | `a.copy(start, count)` |
| A snapshot, into an array that exists | `b = a;` | `b = a.slice(start, count);` |

`start` and `count` are elements in 1D, rows in 2D, planes in 3D, volumes in 4D. The first two rows use the memory of `a`, and must not outlive it. `peek()` returns a `smartMemory<const T>`, for reading only.

* `a = b;` copies the data between any two places, including two GPUs. It never changes who owns the memory. The number of elements must match.
* `a = vector;`, `a = cArray;`, `a = {1, 2, 3};` also work. To copy into an existing vector: `smartBorrow(vector) = a;`
* `a.toVector()` copies everything to a new `std::vector`. `a.get(i, j)` copies one element: only for checking results, never in a loop.
* `a.slice(0, 10) = b.slice(5, 10);` copies a part into a part.
* `swap(a, b);` exchanges two arrays without copying, for simulations. Do not write `std::swap`.
* Operators work on whole arrays, element by element: `c = a + 2 * b;`, `a += b;`, `chosen = size > 10 && brightness > 0.5f;` (0 or 1), `smartMemory<float> d = a - b;` (new memory). `+ - * /`, `-a`, `+= -= *= /=`, `< > <= >= == !=`, `&& || !`, for numbers and arrays of the same shape in the same place. One kernel, no arrays in between. Not with `auto`, also not as the return type of a function or lambda. `a * b` is not a matrix product (`p.multiply`). No functions such as `sqrt`: use `smartFor`.
* CPU memory can be used directly: `h(i, j) = 1;`. GPU memory cannot.
* `a.print("flow");` prints one line: `flow: 640 x 480 float, 1.17 MB on GPU 0, from 0 to 9.5, mean 2.1, 3 NaN or infinite`. It waits for kernels.
* `a.size()`, `a.sizeX()`..`a.sizeW()`, `a.data()` (the pointer), `a.device()`, `a.owns()`, `a.clean()` (free now).

## Files
* `auto a = smartLoad<float>("a.npy");` is a file on the GPU, with its shape. `smartLoad<float, smartHost>("a.npy")` on the CPU, `smartLoad<float>("a.bin", nx, ny)` with your own shape, `smartLoad(a, "b.npy");` into memory that exists. Endings: `.npy` (numpy, `a[y, x]` there is `a(x, y)` here), `.csv`, `.txt` (columns are `x`), `.bin`, `.raw`. Numbers are converted to `T`, and it is an error if one does not fit.
* `smartSave(a, "a.npy");` writes the same endings. Others are pictures.
* `smartTable t("flow.csv"); auto flow = t.column<float>("flow");` for tables with a title or text. Also by number, `t.names()`, `t.rows()`, `t.columns()`. Empty cells are NaN.

## Kernels
* `smartCompute name(...)` starts a kernel. It means `__global__ void`, which works too. `smartAnywhere float name(...)` starts a function that kernels and normal code can call (`__host__ __device__`).
* Parameters: `smartView<T>` to read, `smartView<T, smartWrite>` to write, and plain values. Pass the `smartMemory` itself in the call, not `.data()`.
* A `smartView` is a reference to the same memory, not a copy. It is read-only: only with `smartWrite` (reads and writes) can the kernel change the array. `const smartMemory<T> &` does not protect the data: use `smartView<T>` in kernels and `peek()` outside.
* In a kernel: `a[i]` is the position in memory order, `a(x, y, z)` the element. `x` is the fastest direction: `a(x, y)` is `a[x + sizeX * y]`. Also `a.size()`, `a.sizeX()`...
* `smartLaunch(kernel, n, arguments...)` runs it for every `smartX()` below `n`. Use `{nx, ny}`, `{nx, ny, nz}` or `a.shape()` for `smartY()` and `smartZ()`. For 4D, use `smartFor4D`, or launch it for each `a.slice(w, 1)`. It runs on the GPU that holds the arrays, and returns before the kernel is done.
* Name the types of a template kernel: `smartLaunch(twice<float>, n, a);`. With a comma, add parentheses: `smartLaunch((convert<int, float>), n, a, b);`
* Atomics: `atomicAdd(&a[i], 1);`.
* Blocks: `smartLaunchBlocks(kernel, n, 256, arguments...)` or `(kernel, {nx, ny}, {16, 16}, arguments...)` starts threads in blocks that work together, at most 1024 in a block. In the kernel: `smartXlocal()` is the position in the block, `smartXblock()` which block it is, `smartXblockSize()` its size, `smartXglobal()` the same as `smartX()`. Also with Y and Z. `smartShared float part[256];` is memory that the block shares, not zeroed, with a constant size. Write the kernel in parts: `smartTogether { ... };`. All threads of the block finish a part before the next one starts, so what one part writes to shared memory, the next can read. `return` in a part only skips the rest of that part. `smartX()` and `smartXlocal()` must be inside the parts, and variables from outside are read-only in them. For a value that a thread needs in a later part, declare `smartCarry<float> sum;` before the parts, and use it inside like a `float` (`sum()` where the type must be exact, `v->x` for a struct). Loops around the parts are fine if all threads do the same number of rounds. Only for CUDA kernels that you do not want to change: `smartBarrier();` is `__syncthreads()`, slow on the CPU, and not together with parts. Atomics work on shared memory. There are only whole blocks, so let extra threads take part in the shared work, and check before writing to arrays. Use it when many threads would change the same elements, or read the same ones many times. Otherwise use `smartLaunch`.
* Textures, to read between the elements: `smartTexture<float> t(a);` copies 1D to 3D data, and `t = a;` copies new data of the same shape. In a kernel, `smartTextureView<float> t` has `t(x)`, `t(x, y)` or `t(x, y, z)` with fractions: `t(3, 7)` is the element (3, 7), `t(3.5f, 7)` halfway to the next one. Pass the `smartTexture` itself in the call, or put it in the list of a `smartFor`. Optional: `smartTexture<float> t(a, smartEdgeWrap, smartNearest)`. Outside of the data: `smartEdgeSame` (the last element, the default), `smartEdgeWrap`, `smartEdgeMirror`, `smartEdgeZero`. Elements: `float`, `float2`, `float4`, and `unsigned char`, `unsigned short`, `uchar4`, which kernels get as `float` or `float4` from 0 to 1. The GPU blends in 256 steps between two elements: not for exact work.
* Only on the GPU, so put them inside `#ifdef SMART_CUDA` if the program must also run on the CPU: `<<<>>>`, `threadIdx`, `blockIdx`, `__shared__`, Thrust, and all functions that start with `cuda`.
* Do not read and write the same array if a thread needs its neighbours: write to a second array, then `swap`.

## Loops
For simple work, no kernel is needed. nvcc needs `--extended-lambda` (CMake adds it):
```C++
smartFor(i, n, a, b) { b[i] = a[i] * factor; };                 // names of the arrays after the size, up to 8. ends with };
smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * 2; };
smartFor3D(i, j, k, nx, ny, nz, in, out) { out(i, j, k) = in(i, j, k) * 2; };
smartFor4D(i, j, k, w, nx, ny, nz, nw, in, out) { out(i, j, k, w) = in(i, j, k, w) * 2; };
```
* The arrays are `smartMemory`, `std::vector` or C arrays, by variable name only (no `a.slice(...)`: name it first). Inside, they are a `smartView` that can be written, unless `const`. CPU arrays are copied to the GPU and back for every loop, not back if `const`: use `smartOwn` memory for several loops. After a loop with only GPU arrays, call `smartWait()` if you need it to be done.
* Not inside a constructor or a private function of a class: nvcc refuses it.
* Every array must be listed. Other variables are copied in and are read-only. `return` skips a step. No bounds check is needed for `i`, `j`, `k` and `w` themselves.
* All steps run at the same time. `smartForOn(place, i, n, ...)`, `smartForOn2D(place, i, j, w, h, ...)`, `smartForOn3D` and `smartForOn4D` choose: `smartGpu`, `smartCores` (all CPU cores), `smartInOrder` (like a normal loop), `smartOrderCheck` (throws if steps depend on each other), `smartGroups(d)` (a step may use results from `d` or more steps before: rows in 2D, planes in 3D, volumes in 4D), `smartWave()` (2D: from the left, above, above left). No atomics in `smartForOn`.

## Sorting, sums and scans
```C++
#include "smartCuda_lib/smartCuda_algorithms.h" // instead of smartCuda_030.h. compiles slower
struct Above { float level; smartAnywhere bool operator()(float v) const { return v > level; } };

double total = smartSum(a);                      // integers give a 64-bit integer
float low = smartLowest(a), high = smartHighest(a); // NaN is left out. an empty array is an error
smartSort(a);                                    // the array itself, smallest first, NaN last
smartScan(a, out);                               // running total: a[0], a[0] + a[1]... out can be a
auto big = smartFilter(a, Above{0.5f});          // new array with the elements for which it is true, in order
```
They take a `smartMemory` in any location, also a `slice`, and run where the data is. On the GPU they use Thrust, or slower versions of our own if it is missing or with `-DSMART_OWN_ALGORITHMS` for the whole program. For anything else on the GPU, use Thrust with the pointers: `thrust::reduce(thrust::device, a.data(), a.data() + a.size())`.

## Several GPUs
`smartDeviceCount()` is the number of GPUs. Memory made inside `{ smartOnDevice gpu(1); ... }` is on GPU 1. All arrays of one kernel must be on the same GPU. `smartLaunch` does not wait for other GPUs. If two of them use the same pinned or unified memory, call `smartWait()` on the first one before the launch on the second: `{ smartOnDevice gpu(1); smartWait(); }`.

## Errors
Failures throw `smartError` (a `std::exception`) with an explanation. `smartWait()` waits for all kernels on the current GPU and throws if one failed. Copying to the CPU also waits.

## Checking results
* `smartSave(a, "a.png");` saves 1D or 2D data as a picture, one pixel for each element. Optional: `low, high, smartGray`.
* `smartSave(smartDrawVolume(a, 800, 600, camera, smartSurface, level), "a.png");` draws 3D data without a window. Also `smartDrawBalls(points, 800, 600, camera, radius)`, `smartDrawPoints(points, 800, 600, camera, radius)` or `smartDrawPoints(points, values, 800, 600, camera, radius)`, and `smartDrawContours(a, 800, 600, levels)`. `smartCamera camera;` has `x, y, z` (where it looks), `radius` (size of the scene), `yaw`, `pitch` and `zoom`, and is optional.
* `smartSave(smartTiles(a), "a.png");` saves all planes of 3D data side by side. `smartTiles(a, columns)` returns a new 2D array.
* `smartStats s = smartMeasure(a);` gives `s.low`, `s.high`, `s.mean`, `s.count`, and `s.bad`, the number of NaN and infinite values.

## Measuring time
```C++
smartTimer timer;                // starts now
smartLaunch(scale, a.shape(), a, b, 2.0f);
timer.print("scale");            // waits for the kernel. or timer.milliseconds(), timer.gpuMilliseconds(), timer.restart()

smartBenchmark bench("scale");   // optional: the number of rounds, 31
bench.add("before", [&] { ... });// the first is what the others are compared with
bench.add("after", [&] { ... }); // each must do the same work every time it is called
bench.run();
bench.check(before, after, 1e-5);// are the results the same? with the largest difference allowed
bench.print();                   // median, range, times faster
bench.save("report.csv");        // or append. also bench.passed(), bench.milliseconds(1), bench.timesFaster(1)
```
The benchmark waits for kernels itself. `smartLabel label("name");` names a part of the program in NVIDIA Nsight, until the end of the scope. Pipelines name their stages by themselves.

## Pipelines
For several steps. Each kernel has the input first, the output second, then its extra arguments:
```C++
smartPipeline<float> p;
p.add("scale", scale, 2.0f);
p.add("other", [](const smartMemory<float> &in, smartMemory<float> &out) { /* any launches or Thrust calls */ });
p.add("small", {320, 0}, smaller); // the shape of its output, up to 4 directions. 0: the same as the layer before. not given: 1
auto result = p.run(in);       // borrowed, valid until the next run. do not free it
p.layer("scale").get(0, 0);    // output of any stage. layer(0) is the input
p.save("snapshots");           // all layers as pictures, and layers.txt with their values and times
```
Branches, joins, other types, several inputs:
```C++
smartPipeline<float> p;                   // float is the type of the first input
auto rain = p.input<float>("rain");       // one more input, of any type
auto soft = p.add("soft", blur, p.input(), 3);  // give the layers to read first, then the extra arguments
auto lines = p.add("lines", edges, p.input());  // the same layer again: a branch
auto both = p.add("both", mix, soft, lines, rain, 0.5f); // mix(smartView<float>, smartView<float>, smartView<float>, smartView<uchar4, smartWrite>, float)
p.setInput(rain, rainOnTheGpu);                // before the first run. borrowed, like the input of run()
p.run(in);                                // p.run() again: with the same inputs
p.layer(both).get(0, 0);                  // or by name, with the type if it is not that of the pipeline: p.layer<uchar4>("both")
```
The type of a layer is the type of its kernel's output. A stage without layers in its call reads the stage before. Names must be different, and have 63 bytes at most (a warning above 50). `run` returns the last layer, or empty memory if that has another type: then use `p.layer(...)`. `p.useDevice(1)` or `p.useDevice("soft", 1)`, before `run`, chooses the GPU, and data is copied to where it is needed. `p.wait()` waits for all GPUs. Stages wait for their inputs by themselves. Only if a function uses something that the pipeline does not know: `p.sync()` before `add` lets the next stage wait for all before it. `smartSave(p, "process.png")` (with `smartCuda_page.h` or `smartCuda_window.h`) draws the whole pipeline as boxes and arrows with its layers and times, and `page[0].pipeline(p)` does it on a page. `p.graph()` is the plan as Graphviz text.

Merging without a kernel: `add` also takes a function of single values, which runs for every element. First the layers, then numbers or knobs. All layers need the same shape, or one element:
```C++
p.add("mean", smartOps::average, a, b, c);  // any number of layers, up to about 100
p.add("mix", smartCall<mix>, a, b, 0.5f);    // your own: smartAnywhere float mix(float a, float b, float how). or a struct, or a smartAnywhere lambda
p.add("best", smartOps::fuse, a, errorOfA, b, errorOfB); // weighted by 1 / error^2. fuseError: the error that is left
auto all = p.stack("all", a, b, c);              // one more direction: 2D layers become planes. or a std::vector of layers, any number
auto wide = p.joinX("wide", a, b);               // side by side. joinY: one below the other, joinZ: more planes, joinW. sizes can differ in that direction
auto parts = p.split("part", all, 3);            // std::vector of layers, "part 0"... no copy. for a kernel with several outputs: write planes, then split
auto two = p.part("two", all, 1, 2);             // like slice(1, 2). no copy. the start can be a knob
auto small = p.resize("small", a, {320, 240});   // or p.resize("small", a, b) for the shape of b. smartNearest as the last argument for classes and masks
```
An input can be a stack too: `p.split("from", p.input(), 3)`. To update one plane: `inputs.slice(0, 1) = radar;`, then `p.run()`.

A Kalman filter for independent values is `fuse` and `fuseError` with the last estimate as an input: see `blackbook/2_recipes.md`.

Matrices, `x` is the column: `p.multiply("c", a, b)` (matrix times matrix, or a 1D vector), `p.transpose("t", a)`, `p.dot("d", a, b)` (one element, which other operators can use with any layer). Use cuBLAS for large ones.

`smartOps` has `sum, product, average, largest, smallest, first, blend` (layers, then weights: numbers or layers. `a, b, w` is a * w + b * (1 - w))`, fuse, fuseError, difference, ratio, pick` (mask, a, b)`, saxpy` (x, y, factor)`, abs, sqrt, exp, log, sin, cos, pow` (a, exponent)`, scale` (a, factor, offset)`, limit` (a, low, high)`, above, below` (a, level)`, valid, convert<U>`. NaN is a missing value: average, largest, smallest, first, blend and fuse leave it out.

Trying things out:
```C++
auto radius = p.knob("radius", 3, 0, 20);        // start, lowest, highest. give it to add() like a number, or use it in a function
p.add("blur", blur, p.input(), radius);
p.addVersion("blur", "median", median, radius); // another kernel for this stage. name the layers again if it reads several
auto before = p.settings();                      // knobs, versions, and what is switched off. no data
radius = 8;                                      // or p.turn("radius", 8). used by the next run
p.chooseVersion("blur", "median");                      // the first version has the name of the stage: p.chooseVersion("blur", "blur")
smartChange c = p.compare(before, "edges");      // runs both on the same input. c.largest, c.average, c.different, c.count, c.millisecondsBefore, c.millisecondsNow
p.useSettings(before);                                   // back. also p.saveSettings("a.txt"), p.loadSettings("a.txt")
```
A knob for whole numbers holds them exactly up to 2^53. A value that does not fit into its type is an error, and changes nothing.

In `window.show(p)`, up and down turn a knob, V changes the version, and K compares with the settings at that moment.

Without a shape, a layer has the shape of the first layer that it reads. A kernel runs once for each element of its output, so check against `out`. The input is borrowed if it is on the GPU: do not free or change it while you look at `layer(0)`. A temporary is taken over. Memory passed as an extra argument is borrowed too, and must live as long as the pipeline. Also: `p.enable("scale", false)` (it passes its first input on. not for a stage with a shape, or that changes the type), `p.milliseconds(1)`, `p.size()`, `p.name(1)`.

## Charts, maps and 3D views on a page
```C++
#include "smartCuda_lib/smartCuda_page.h" // pictures only. smartCuda_window.h has it too, for live windows
smartPage page(2, 1);                     // columns, rows. page[0] is at the top left
page[0].title("Flow").axes("day", "m3/s").line(day, model, "model").scatter(day, flow, "measured");
page[1].volume(density);
while (window.isOpen()) { /* launch kernels */ window.show(page); }
smartSave(page, "page.png", 1400, 700);   // or without a window
```
* Make the page once, before the loop. It borrows `smartMemory` and draws what is in it now, so the arrays must live as long as the page: declare them before it. In the loop: `page.update(now, next);` instead of `swap(now, next)` (it swaps, and all panels follow, also slices), and `page.update("name", arrays...)` when the data is in another array or in a `std::vector`, which is copied. It needs the same number and types of arrays as the call that made the layer. Two layers of a panel can have one name if their arrays differ, such as a band and its line. The first argument after the arrays is often the name: `line(x, y, "error")`, `page.update("error", x, y)`. All data can be any number type.
* `window.show(page)` once for each frame, not for each step. A film: `smartFilm film("a.mp4", 1280, 720, 30);`, `film.add(page);` for each picture, and `film.finish();`. More steps between two pictures are fast motion. Needs ffmpeg.
* Saving data while a simulation runs: `#include "smartCuda_lib/smartCuda_record.h"`, link with `-pthread`. `smartRecorder record("a.npy");`, `record.add(now);` (a snapshot, in the background), `record.finish();`. Reading: `smartRecording<float> saved("a.npy");`, `saved.size()`, `saved.step(k)`, which always uses the same memory, so a page that shows it follows. The files are those of numpy, with the shape `[step, z, y, x]`.
* `page[0].mouse(i, j)` with `smartSize i, j` is true while the left button is held in this panel, with the element under it (`double` for the place in a chart).
* `page[0].span(2)` covers `page[1]`: the next panel is `page[2]`.
* Charts: `scatter(x, y, "name")`, `scatter(x, y, values, "name")`, `line(y)`, `line(x, y, "name")` (NaN is a gap), `area(y, "name")` or `area(x, y, "name")` (shaded down to 0), `band(x, low, high, "name")`, `bars(values, {"a", "b"}, "name")`, `histogram(values, 50)`, `level(limit, "name")`. Right after a chart: `.opacity(0.3f)`, `.sameColor()` (as the chart before it), `.color(make_uchar4(r, g, b, 255))`. Looks: `title`, `axes("x", "y")`, `axes("x", "y", x0, x1, y0, y1)` (maps in your units), `rangeX(low, high)`, `rangeY`, `logX()`, `logY()`, `equal()`, `note(x, y, "text")`, `span(2)` (two columns wide), `clear()`.
* Maps: `image(a)`, `contours(a, 10)`, a second `image` on top covers where its values are high. Slices of 3D data: `slice(volume, smartAlongZ)`. All slices of a page go through one point: `page.choose(x, y, z)`. `page.explore(volume, level)` fills a page of 2 x 2 with three slices and a 3D view that is cut open.
* 3D: `volume(a, smartGlow, level)`, `points(p, radius)`, `balls(p, values, radius)`, `terrain(heights)` and then `.water(heights)`, `.groundwater(heights)`, `.below(heights)` (the top of a deeper layer, several times), `.paint(values)`, `.cells(dx, dy)`, `.tall(2)`. `.cut()` opens a corner. `page[0].camera` is a `smartCamera`. A panel has either 3D or charts.
* Meshes: `mesh(points, triangles, values)` with `float3` or `float4` points and `int3` triangles, or `mesh(points)` with 3 points for each triangle. `surface(volume, level)` or `surface(volume, level, colors)` makes the triangles where 3D data crosses a level, again for each picture. `smartTriangles(volume, level)` returns them as `smartMemory<float3>`.
* Flows: `streamlines(u, v)` or `arrows(u, v)` for 2D, also after an `image` in the same panel, and `streamlines(u, v, w)` or `arrows(u, v, w)` for 3D. `u`, `v`, `w` are the speeds in x, y, z, as arrays of the same shape.
* In one 3D panel, `balls`, `mesh`, `surface`, `streamlines` and `arrows` are shown together. `volume`, `points` and `terrain` are shown alone, and the keys 1 to 9 choose.
* Views: `smartPage &more = page.view("details", 2, 1);` makes more panels behind the page, `page[0].opens("details")` leads there with a click on the title, `page.open("details")` from your program, and `page.opens()` is the name of the view that is seen: compute only what that one needs. `page.name("overview")` names the first view. `page.transition(0.35)` sets the seconds between two views.
* `picture(p)` shows your own `smartMemory<uchar4>` in a panel.
* The mouse moves, zooms and turns, W A S D Q E fly, H shows all keys. Change one with `page.key(smartFlyForward, 'I')`, `0` for none, `page.noKeys()` for all. Actions: `smartFlyForward, smartFlyBack, smartFlyLeft, smartFlyRight, smartFlyUp, smartFlyDown, smartLookAround, smartNextSlice, smartLastSlice, smartLookX, smartLookY, smartLookZ, smartNextStyle, smartCut, smartOnePanel, smartReset, smartHelp, smartNextView, smartMainView, smartLayer1`..`smartLayer9`. A key that your program asks for with `window.pressed('N')` before `show` does nothing on the page.

## Live view (optional, needs GLFW)
```C++
#include "smartCuda_lib/smartCuda_window.h"
smartWindow window(800, 600, "title");
while (window.isOpen()) { /* launch kernels */ window.show(a, 0, 1); }
```
`showContours(a, levels, low, high)` for 2D, `showPoints(points, radius)` or `showPoints(points, values, radius)` for `float3` or `float4` points in a scene from -1 to 1 (else set `window.camera.radius`), `showBalls(points, radius)` or `showBalls(points, values, radius)` for solid balls, `show(picture)` for your own colors in a 2D `smartMemory<uchar4>`, `showVolume(a, style, level, low, high)` for 3D data, with style `smartGlow`, `smartSurface` or `smartVoxels`. The mouse turns and zooms 3D. `axes("x", "y", x0, x1, y0, y1)` or `axes3D("x", "y", "z", x0, x1, y0, y1, z0, z1)` stay until `noAxes()`, `label(x, y, "text")` or `label(x, y, z, "text")` until `clearLabels()`, and `label("text")` writes in the corner. `saveWindow("a.png")` saves all of it. `mouse(i, j)` is true while the left button is held, with the element under it (2D only). `scroll()` is how far the wheel was turned since the last call (2D), and `pressed(GLFW_KEY_SPACE)` is true once for each press, `held('W')` as long as the key is down. `mouse(i, j, GLFW_MOUSE_BUTTON_RIGHT)` is for another button, and `mouse(i, j, -1)` for no button.

`show(a, low, high)` draws 1D or 2D data as colors. Without `low` and `high` it uses the smallest and largest values. `window.show(p)` shows a pipeline, `window.compare(before, after)` two arrays with a divider, and `window.overlay(data, effect)` an effect on top of the data. Link to `smartCudaWindow` with CMake, or add `-lglfw -lGL`.
