# 1. Cheat sheet

The whole library on a few pages. Each line is explained in the [reference](3_reference.md).

## A program
```C++
#include "smartCuda_lib/smartCuda_030.h"

smartCompute scale(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return; // always check: there can be extra threads
	out(i, j) = in(i, j) * factor;
}

int main()
{
	std::vector<float> image(640 * 480, 1.0f);
	auto in = smartOwn<float>(640, 480), out = smartOwn<float>(640, 480);
	in = image;                                   // CPU to GPU
	smartLaunch(scale, out.shape(), in, out, 2.0f);
	image = out.toVector();                       // GPU to CPU
	printf("%g\n", image[0]);
	return 0;
}
```
```
nvcc -std=c++17 -O2 -DNDEBUG --extended-lambda -I<repo>/smartCudaTest/smartCudaTest a.cu -o a
g++  -std=c++17 -O3 -DNDEBUG -march=native -fopenmp -I<repo>/smartCudaTest/smartCudaTest -x c++ a.cu -o a
```
The second line needs no GPU. Add `-lglfw -lGL` for windows.

## Memory
<!-- code
const int n = 100, w = 10, h = 10;
std::vector<float> v(n, 1.0f);
auto other = smartOwn<float>(n);
float *pointer = other.data();
---
smartCleanAll();
CHECK(a.get(0) == 1 && smartKeptCount() == 0);
-->
```C++
auto a = smartOwn<float>(n);              // GPU memory, zeroed, freed at the end of the scope
auto p = smartOwn<float>(w, h);           // 2D. up to 4 dimensions
auto k = smartKeep<float>(n);             // lives until k.clean(), smartClean(pointer) or smartCleanAll()
auto b = smartBorrow(pointer, n);         // GPU memory of other code. never freed
auto c = smartBorrow(v);                  // a std::vector, as CPU memory
auto d = smartOwn<float, smartHost>(n);   // on the CPU. also smartPinnedHost and smartUnified
smartMemory<float> e;                     // empty. the first = gives it memory and a shape

a = v;                                    // copies, between any two places. the sizes must match
e = a;                                    // a snapshot
v = a.toVector();                         // back to the CPU
auto live = a.borrow();                   // the same memory: live
auto seen = a.peek();                     // the same memory: live, but read-only
auto kept = a.copy();                     // new memory: a snapshot. all three also take (start, count)
a.slice(0, 10) = d.slice(5, 10);          // a part: elements in 1D, rows in 2D, planes in 3D
swap(a, e);                               // exchanges two arrays without copying
float first = a.get(0);                   // one element, for checking
```

## Calculating with whole arrays
<!-- code
const int n = 4;
auto a = smartOwn<float>(n), b = smartOwn<float>(n), c = smartOwn<float>(n);
auto chosen = smartOwn<unsigned char>(n);
a = {1, 2, 3, 4};
b = {10, 20, 30, 40};
---
CHECK(c.get(3) == 84 && a.get(0) == 11 && chosen.get(1) == 1 && chosen.get(0) == 0 && chosen.get(3) == 0 && d.get(2) == 3);
-->
```C++
c = a + 2 * b;                            // element by element. one kernel, no arrays in between
a += b;                                   // also -= *= /=
chosen = a > 20 && b < 40;                // 0 or 1. also <= >= == != || !
smartMemory<float> d = a - b;             // new memory. not with auto
```

## Kernels and loops
<!-- code
smartCompute kernel(smartView<float> in, smartView<float, smartWrite> out, float f) { smartSize i = smartX(), j = smartY(); if (i < out.sizeX() && j < out.sizeY()) out(i, j) = in(i, j) * f; }
const int w = 40, h = 30, n = w * h;
auto in = smartOwn<float>(w, h), out = smartOwn<float>(w, h), a = smartOwn<float>(n), b = smartOwn<float>(n);
float f = 2;
const int nx = 9, ny = 8, nz = 7;
auto volume = smartOwn<float>(nx, ny, nz);
---
CHECK(a.get(4) == 1 && a.get(3) == 0 && b.get(7) == 1);
-->
```C++
smartLaunch(kernel, n, in, out, f);                      // smartX() from 0 to n - 1
smartLaunch(kernel, {w, h}, in, out, f);                 // smartX() and smartY(). or in.shape()
smartWait();                                             // until all kernels are done. reports errors

smartFor(i, n, a, b) { b[i] = a[i] * f + 1; };           // no kernel needed. note the ; at the end
smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * f; };
smartFor3D(i, j, k, nx, ny, nz, volume) { volume(i, j, k) = 0; };          // and smartFor4D
smartForOn(smartCores, i, n, a, b) { b[i] = a[i] + 1; }; // on all cores of the CPU
smartForOn(smartOrderCheck, i, n, a) { a[i] += 0; };     // is this loop safe?
smartForOn(smartGroups(4), i, n, a) { if (i >= 4) a[i] = a[i - 4] + 1; };
```

## Threads that work together
<!-- code
auto a = smartOwn<float>(1000), out = smartOwn<float>(1000);
smartFor(i, 1000, a) { a[i] = (float)i; };
---
CHECK(out.get(0) == 1 && out.get(255) == 255 && out.get(256) == 257);
-->
```C++
smartCompute toTheNext(smartView<float> a, smartView<float, smartWrite> out)
{
	smartShared float part[256];                         // one for each block. constant size, not zeroed
	smartCarry<float> mine;                              // one for each thread, for all parts
	smartTogether { mine = smartX() < a.size() ? a[smartX()] : 0; part[smartXlocal()] = mine; };
	smartTogether                                        // starts when all threads of the block are done with the part before
	{
		if (smartX() >= out.size()) return;              // ends this part, for this thread
		const float next = part[(smartXlocal() + 1) % smartXblockSize()];
		out[smartX()] = next > mine ? next : mine;
	};
}
smartLaunchBlocks(toTheNext, a.size(), 256, a, out);     // or {w, h}, {16, 16}. at most 1024 threads in a block
```
`smartX()` is the position in all, `smartXlocal()` in the block, and `smartXblock()` says which block. Also with Y and Z.

## Sums, sorting and scans
<!-- code
auto a = smartOwn<float>(100), b = smartOwn<float>(100);
smartFor(i, 100, a) { a[i] = (float)(99 - i); };
---
CHECK(total == 4950 && low == 0 && high == 99 && big.size() == 49 && a.get(1) == 1 && b.get(99) == 4950);
-->
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"
struct Above { float level; smartAnywhere bool operator()(float v) const { return v > level; } };

double total = smartSum(a);
float low = smartLowest(a), high = smartHighest(a);
smartSort(a);                           // the array itself, smallest first
smartScan(a, b);                        // running total
auto big = smartFilter(a, Above{50});   // a new array with the elements above 50
```

## Seeing
<!-- code: window
auto a = smartOwn<float>(64, 48);
auto volume = smartOwn<float>(16, 16, 16);
auto points = smartOwn<float3>(100);
auto picture = smartOwn<uchar4>(64, 48);
smartFor2D(i, j, 64, 48, a) { a(i, j) = (float)(i + j); };
smartFor(i, 16 * 16 * 16, volume) { volume[i] = (float)i; };
-->
```C++
#include "smartCuda_lib/smartCuda_window.h"
smartSave(a, "a.png");                       // a picture, without a window
smartWindow window(800, 600, "title");
while (window.isOpen())
{
	window.show(a, 0, 1);                    // 1D or 2D. or without a range
	window.showContours(a, 10);              // a map with lines
	window.showPoints(points, 0.01f);        // float3 or float4, from -1 to 1
	window.showBalls(points, 0.02f);
	window.showVolume(volume, smartSurface); // or smartGlow, smartVoxels
	window.show(picture);                    // uchar4: your own colors
	window.axes("x", "y");
	window.label("text in the corner");
	if (window.pressed(GLFW_KEY_SPACE)) window.saveWindow("a.png");
}
```

### Charts and views, side by side
<!-- code
auto day = smartOwn<float>(50), flow = smartOwn<float>(50);
smartFor(i, 50, day, flow) { day[i] = (float)i; flow[i] = 2.0f * i; };
auto density = smartOwn<float>(8, 8, 8), land = smartOwn<float>(16, 16), lake = smartOwn<float>(16, 16);
smartFor2D(i, j, 16, 16, land, lake) { land(i, j) = sinf(i * 0.5f) + j * 0.1f; lake(i, j) = 0.5f; };
---
CHECK(page.key(smartFlyForward) == 'I' && page.key(smartFlyBack) == 'S' && page[0].isShown("flow"));
-->
```C++
smartPage page(2, 2);                                  // 2 columns, 2 rows
page[0].title("Flow").axes("day", "m3/s").line(day, flow, "flow");
page[1].histogram(flow, 20);                           // or scatter, area, band, bars, image, contours, slice
page[2].volume(density, smartSurface, 0.5f);           // or points, balls
page[3].terrain(land).water(lake);                     // or groundwater, below, paint
page.update("flow", day, flow);                        // new data. page.update(now, next) swaps, and the page follows
page.key(smartFlyForward, 'I');                        // your own key. the others keep theirs
smartSave(page, "page.png", 1400, 900);                // in a window: window.show(page);
```

## Measuring and checking
<!-- code
auto a = smartOwn<float>(1000), b = smartOwn<float>(1000);
auto one = [&] { smartFor(i, 1000, a) { a[i] = 2; }; };
auto two = [&] { smartFor(i, 1000, b) { b[i] = 2; }; };
---
CHECK(bench.passed() && s.bad == 0 && s.mean == 2);
-->
```C++
smartTimer timer;
one();
timer.print("one");                     // waits for the GPU

smartBenchmark bench("one or two");
bench.add("one", one);
bench.add("two", two);
bench.run();                            // they take turns, 31 rounds
bench.check(a, b, 1e-6);                // are the results the same?
bench.print();

a.print("a");                           // its shape, type, size, place and values, in one line
smartStats s = smartMeasure(a);         // s.low, s.high, s.mean, s.count, and s.bad: NaN or infinite
```

## Pipelines and several GPUs
<!-- code
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out, int radius) { smartSize i = smartX(); if (i < in.size()) out[i] = in[i] + radius; }
smartCompute edges(smartView<float> in, smartView<float, smartWrite> out) { smartSize i = smartX(); if (i < in.size()) out[i] = in[i] * 2; }
smartCompute add(smartView<float> a, smartView<float> b, smartView<float, smartWrite> out) { smartSize i = smartX(); if (i < a.size()) out[i] = a[i] + b[i]; }
auto image = smartOwn<float>(32, 32);
---
CHECK(result.get(0) == 6 && middle.get(0) == 3 && smartDeviceCount() > 0);
CHECK(q.layer(sum).get(5) == 3);
-->
```C++
smartPipeline<float> p;
p.add("blur", blur, 3);                 // a kernel: input, output, then its extra arguments
p.add("edges", edges);
// p.add("small", {16, 0}, smaller);   // its output has another shape. 0: the same as before
auto result = p.run(image);             // borrowed, valid until the next run
auto middle = p.layer("blur");          // what happened in between
p.save("snapshots");                    // all layers as pictures, with their values and times

smartPipeline<float> q;                 // with branches
auto soft = q.add("soft", blur, q.input(), 3);
auto lines = q.add("lines", edges, q.input()); // reads the same layer: a branch
auto sum = q.add("sum", add, soft, lines);     // reads two layers: a join
q.useDevice("lines", smartDeviceCount() - 1);  // on another GPU, if there is one
q.add("mean", smartOps::average, soft, lines); // a function of single values: these, or smartCall<yours>
q.stack("both", soft, lines);           // as planes of one array. also split, part and resize
q.run(image);
q.wait();                               // until all GPUs are done

for (int g = 0; g < smartDeviceCount(); g++)
{
	smartOnDevice gpu(g);               // until the closing brace
	auto here = smartOwn<float>(1000);  // memory on GPU g. kernels follow their memory
}
```

## Five rules
1. **A copy is a snapshot, a borrow is the live state.** Use `copy()` or `b = a` to keep a moment, `borrow()` or `slice()` to work with the current values, and `peek()` to only look at them.
2. **Check the position first** in every kernel: there can be more threads than elements.
3. **Never read what another thread writes.** Write to a second array, then `swap`.
4. **Keep the data on the GPU** while you work with it. Copies are often slower than the calculation.
5. **Measure with `-DNDEBUG`, and compare the results too.**
