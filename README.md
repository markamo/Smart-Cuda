![Smart CUDA](http://markamo.github.io/Smart-Cuda/logo.png)
# Smart CUDA

**Use the GPU without having to remember how.** Memory knows who frees it, `=` moves data between the CPU and the GPU, and a window shows your data while it is being computed. You still write normal CUDA kernels.

![An ocean made of 262 144 waves, computed and drawn with Smart CUDA](docs/ocean.png)

* **One set of headers**, C++17, nothing to install but CUDA. MIT license.
* **Works with what you have:** plain CUDA, Thrust, cuFFT, `std::vector` and pointers of other code.
* **Runs without a GPU too:** the same file can be compiled for the CPU.
* **Checked:** tests on Linux with CUDA 12.0 and 13.1, and examples that compare their results with published numbers.

## Contents
1. [From zero to a live simulation](#from-zero-to-a-live-simulation): start here
2. [The whole library in ten minutes](#the-whole-library-in-ten-minutes)
3. [Examples](#examples) and [tutorials](#tutorials)
4. [Seeing your data](#seeing-your-data)
5. [Pipelines](#pipelines)
6. [Is it fast, and is it right?](#is-it-fast-and-is-it-right)
7. [Compared with CUDA and Thrust](#compared-with-cuda-and-thrust)
8. [Use it in your project](#use-it-in-your-project)
9. [When something goes wrong](#when-something-goes-wrong)
10. [Versions, plans and license](#versions-plans-and-license)

## From zero to a live simulation

### 1. Get it and try it
You need Linux, CMake 3.18 or later, and CUDA 12 or later. For the live windows also `sudo apt install libglfw3-dev`. Without an NVIDIA GPU you only need a C++17 compiler.
```
git clone -b v0.3 https://github.com/markamo/Smart-Cuda.git
cd Smart-Cuda
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
./build/oceanExample
```
No GPU? Every program also has a CPU version, such as `./build/heatExampleCpu`. No screen? `./build/oceanExample .` saves pictures instead.

### 2. Your first program
A hot spot on a metal plate, and how the heat spreads. Save it as `plate.cu`:
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"

// each place becomes the average of its four neighbours
smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY(), w = now.sizeX(), h = now.sizeY();
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return; // the edge stays as it is. also needed for extra threads
	next(i, j) = 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1));
}

int main()
{
	const int w = 256, h = 256;
	std::vector<float> plate(w * h, 0.0f);          // normal CPU memory
	for (int j = 100; j < 156; j++)
		for (int i = 100; i < 156; i++) plate[i + w * j] = 1;

	auto now = smartOwn<float>(w, h), next = smartOwn<float>(w, h); // GPU memory, freed automatically
	now = plate;                                    // to the GPU

	double before = smartSum(now);
	for (int step = 0; step < 1000; step++)
	{
		smartLaunch(spread, now.shape(), now, next);
		swap(now, next);                            // exchanges them without copying
	}
	printf("heat before %.1f, after %.1f\n", before, smartSum(now));

	smartSave(now, "plate.png");                    // a picture
	plate = now.toVector();                         // back to the CPU
	printf("in the middle: %.3f\n", plate[128 + w * 128]);
}
```
```
nvcc -std=c++17 -O2 -DNDEBUG -IsmartCudaTest/smartCudaTest plate.cu -o plate && ./plate
```
```
heat before 3136.0, after 3136.0
in the middle: 0.623
```
The heat before and after is the same, as it should be: a check that costs one line.

What you did **not** write: `cudaMalloc`, `cudaFree`, `cudaMemcpy` with bytes and directions, blocks and threads, error checks after every call, and `i + w * j` in the kernel.

### 3. See it live
Change the first line to `#include "smartCuda_lib/smartCuda_window.h"`, and the loop to this:
```C++
smartWindow window(800, 800, "plate");
while (window.isOpen())
{
	for (int step = 0; step < 10; step++)
	{
		smartLaunch(spread, now.shape(), now, next);
		swap(now, next);
	}
	window.show(now, 0, 1); // black is 0, yellow is 1
}
```
Compile with `-lglfw -lGL` at the end. `smartSum` needs the first header as well, so keep both or leave out the two lines with it.

### 4. Where to go next
* **Learn it step by step:** the [tutorials](tutorials/README.md) start with memory and end with two complete programs.
* **See a complete program explained:** [colliding galaxies](tutorials/8_nbody.md) or [an ocean](tutorials/9_ocean.md), from the formula to the window.
* **Look something up:** [the blackbook](blackbook/README.md) has everything: a cheat sheet, recipes, the reference, and what goes wrong. Also as a [PDF](blackbook/Smart-CUDA-Blackbook.pdf).
* **Coming from CUDA or Thrust?** [The same six live programs](blackbook/4_three_ways.md), each written in all three.

## The whole library in ten minutes

### Memory: who frees it?
| | Who frees the memory |
|---|---|
| `auto a = smartOwn<T>(x, y);` | the variable, at the end of its scope. **Use this one** |
| `auto k = smartKeep<T>(x, y);` | you, later, with `clean()`, `smartClean(pointer)` or `smartCleanAll()` |
| `auto b = smartBorrow(pointer, x, y);` | someone else. For memory of other code |

* Up to 4 dimensions. Memory is on the GPU unless you say otherwise: `smartOwn<T, smartHost>(n)`, `smartOwn<T, smartPinnedHost>(n)`, `smartOwn<T, smartUnified>(n)`, `smartBorrow<smartHost>(pointer, n)`.
* `start` and `count` are elements in 1D, rows in 2D, planes in 3D, and volumes in 4D.
* What is live must not be used after the memory is freed.
* `{ smartOnDevice gpu(1); ... }` uses another GPU until the closing brace.

### Moving data: `=`
**A copy is a snapshot, a borrow is the live state:**

| | All of it | A part |
|---|---|---|
| The live state, which you can change | `a.borrow()` | `a.borrow(start, count)`, the same as `a.slice(start, count)` |
| The live state, read-only | `a.peek()` | `a.peek(start, count)` |
| A snapshot, as a new array | `a.copy()` | `a.copy(start, count)` |
| A snapshot, into an array that exists | `b = a;` | `b = a.slice(start, count);` |

**Does `=` copy?** Look at what is on the left. `b = ...` copies into an array that exists. `auto x = ...` only gives a name to what the right side says: `auto x = a.borrow();` is live, and `auto x = a.copy();` is a snapshot.


* `=` always copies data, between any two places, and the sizes must match. A `std::vector` works on the right side.
* `toVector()` copies everything to the CPU, and `get(i)` one element.
* `swap(a, b)` exchanges two arrays without copying.

### Calculating with whole arrays
```C++
c = a + 2 * b;                              // one kernel, without arrays in between
a += b;
chosen = size > 10 && brightness > 0.5f;    // 0 or 1 for each element
smartMemory<float> difference = a - b;      // new memory
```
* `+ - * /`, comparisons, and `&& || !`, element by element, for numbers and arrays of the same shape. As fast as a kernel written by hand.
* Write the type of a new array, not `auto`: `a - b` is only a description until `=` runs it. The compiler reminds you.
* These are not matrix products: see [pipelines](#pipelines) for `multiply`.

### Kernels
```C++
smartCompute scale(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return; // always check: there can be extra threads
	out(i, j) = in(i, j) * factor;
}
smartLaunch(scale, out.shape(), in, out, 2.0f);
```
* `smartLaunch(kernel, n, arguments...)` runs a kernel for each `smartX()` below `n`, and chooses the blocks and threads. Use `{nx, ny}`, `{nx, ny, nz}` or `a.shape()` for `smartY()` and `smartZ()`. It runs on the GPU that holds the arrays.
* `smartCompute` starts a kernel, and `smartAnywhere` a function that kernels and normal code can call. They stand for `__global__ void` and `__host__ __device__`, which work too. So does `<<<blocks, threads>>>`.
* **Do not read and write the same array if a thread needs its neighbours.** Write to a second one, then `swap`.
* Threads can also work together in blocks, with shared memory, and wait for each other between the parts of a kernel: `smartLaunchBlocks`, `smartShared` and `smartTogether { ... };`. [Lesson 13](tutorials/13_blocks.md) explains it.
* Errors are thrown as `smartError`. Call `smartWait()` to wait for kernels and find out if they failed.

### A for loop on the GPU
```C++
std::vector<float> a(n), b(n), c(n);
float factor = 2;
smartFor(i, n, a, b, c) { c[i] = a[i] * factor + b[i]; };              // note the ; at the end
smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * 2; };
smartFor3D(i, j, k, nx, ny, nz, in, out) { out(i, j, k) = in(i, j, k) * 2; };       // and smartFor4D
```
After the size come the names of the arrays that the loop uses, up to 8. Everything else, such as `factor`, is copied into the loop and cannot be changed there. With nvcc, add `--extended-lambda`. With CMake, this is automatic.

* **GPU arrays** are used directly. **CPU arrays** (`std::vector`, C arrays, `smartHost` memory) are copied to the GPU, and back afterwards unless they are `const`. That happens for every loop, so keep data for several loops on the GPU with `smartOwn`.
* `return` skips to the next step, like `continue`. There is no `break`.
* Use `smartSum` instead of `sum += a[i]`, which does not compile.

**When is it worth it?** Compared with a normal `for` on one core, TITAN RTX, from the [example](examples/loop.cu):

| Loop | `smartFor` with vectors | with data on the GPU |
|---|---|---|
| 1000 elements, `a * 2 + 1` | 350 times **slower** | 26 times **slower** |
| 10 million elements, `a * 2 + 1` | 5 times **slower** | 52 times faster |
| 100 000 elements, a sum of 200 sines | 365 times faster | |

So it pays if there is a lot of work for each element, or if the data stays on the GPU.

**Choosing where it runs:** `smartForOn(place, i, n, ...)`, and `smartForOn2D`, `smartForOn3D` and `smartForOn4D`:

| Place | |
|---|---|
| `smartGpu` | on the GPU, like `smartFor` |
| `smartCores` | on all cores of the CPU. With nvcc and without CMake, add `-Xcompiler -fopenmp -lgomp` |
| `smartInOrder` | on one core, step by step, like a normal `for` |
| `smartOrderCheck` | in order, and once more backwards: an error if the results are different |
| `smartGroups(d)` | step `i` may use results of step `i - d` and before: `d` steps at a time. In 2D, `d` rows at a time, in 3D planes, and in 4D volumes |
| `smartWave()` | 2D: a step may use the results to the left, above, and above left. One diagonal at a time |

In a program compiled by nvcc, light loops on the CPU are much slower than a normal `for`, because the compiler cannot simplify them. The CPU places are for comparing, checking and heavy loops.

**If steps depend on each other**, a parallel loop gives wrong results without any error. Test a loop with `smartOrderCheck` before you trust it. It finds a dependency such as `a[i] = a[i - 1] + 1`, but only if it matters for the data you test with. Then:

* a running total is `smartScan`, and a sum is `smartSum`
* neighbours from the state before: write to a second array, then `swap`
* needs results from further back, the row above, or the left and upper neighbours: `smartGroups` or `smartWave`. Add `smartOrderCheck` to check these too: `smartGroups(4, smartOrderCheck)`
* anything else: `smartInOrder`

Groups and waves need a kernel for each part, so the parts must be large. A wave over 8000 x 8000 elements was 3.8 times faster than a normal loop on the GPU, but one over 1000 x 1000 was 2.2 times slower. On the CPU, waves were slower at both sizes.

### Algorithms
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"

struct Above { float level; smartAnywhere bool operator()(float v) const { return v > level; } };

double total = smartSum(a);
float low = smartLowest(a), high = smartHighest(a); // NaN is left out
smartSort(a);                                       // smallest first, NaN last
smartScan(a, out);                                  // running total
auto big = smartFilter(a, Above{0.5f});             // the elements for which it is true
```
On the GPU they use Thrust, which comes with CUDA. On the CPU they use all cores. They have their own header because Thrust takes long to compile: about 9 s more for a small program.

### Unified memory
`smartOwn<T, smartUnified>(n)` is one array that the CPU and all GPUs use directly, without `=`. CUDA moves the data to where it is used:
```C++
auto a = smartOwn<float, smartUnified>(640, 480);
a(0, 0) = 1;                       // the CPU writes
smartLaunch(scale, a.shape(), a);  // the GPU uses the same array
smartWait();                       // before the CPU touches it again
printf("%g\n", a(0, 0));
```
`smartFor` and the algorithms wait by themselves, so `smartWait()` is only needed after `smartLaunch`, `p.run()` of a pipeline, and operators such as `a = b + c`. `smartKeep` and `smartBorrow<smartUnified>(pointer, n)` work too.

| 1024 x 1024 floats, TITAN RTX | GPU memory and `=` | Unified |
|---|---|---|
| Kernels only, the data stays on the GPU | 17.1 us | 16.9 us |
| The CPU writes everything, a kernel runs, the CPU reads everything | 7.6 ms | 14.6 ms |
| A kernel runs, the CPU reads one element | 1.06 ms, or 0.04 ms with `get(i)` | 0.21 ms |

So it is good for a first version, and when the CPU only touches a few elements. If the CPU and the GPU take turns with the whole array, normal GPU memory and `=` are faster.

### Without a GPU
The same `.cu` file can be compiled for the CPU, with no CUDA installed. Kernels then run on all cores:
```
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp -IsmartCudaTest/smartCudaTest -x c++ examples/add_v030.cu -o add
```
With CMake, use `smartCudaCpuExecutable(name file.cu)`. Without a CUDA compiler, `cmake -B build` builds the CPU versions of the examples and tests, whose names end with `Cpu`.

* Own, keep, borrow, `=`, `smartLaunch`, atomics, pipelines, windows and everything below mean the same on both.
* `<<<>>>`, `threadIdx`, `__shared__` and calls to CUDA or Thrust only exist on the GPU. Put them inside `#ifdef SMART_CUDA`. A kernel started with `<<<>>>` must be changed to `smartLaunch`.
* "GPU" memory is normal memory here, but the rules stay the same. One mistake is not noticed: borrowing a CPU pointer as GPU memory.
* All hardware calls are in `smartTarget_cuda.hpp` and `smartTarget_cpu.hpp`. Another kind of accelerator needs one more file like them.

## Examples
![A stirred fluid, the Mandelbrot set, colliding balls, and vortices behind a cylinder](docs/examples.png)

| Example | Live | Checks itself |
|---|---|---|
| [Ocean](examples/ocean.cu) | `./build/oceanExample`: 262 144 waves, change the wind | `check` compares it with the theory of waves, and its FFT with cuFFT |
| **[Flood](examples/flood.cu)** | `./build/floodExample`: break a dam and fly over the valley, in 3D | `check` compares it with exact solutions for dam breaks and rain |
| [Galaxies, n-body](examples/nbody.cu) | `./build/nbodyExample`: 16 384 bodies | the energy must stay the same |
| [Flow, CFD](examples/cfd.cu) | `./build/cfdExample`: draw obstacles with the mouse | `check` compares two cases with published results |
| [Fluid](examples/fluid.cu) | `./build/fluidExample`: stir it with the mouse | no cell gains or loses fluid |
| [Particles](examples/particles.cu) | `./build/particlesExample`: 31 944 balls, G tips the box | the grid finds the same collisions as comparing all pairs |
| [Mandelbrot](examples/mandelbrot.cu) | `./build/mandelbrotExample`: hold the mouse button to fly in | `benchmark` compares the CPU and the GPU |
| [Pi](examples/pi.cu) | `./build/piExample`: random points fill a square, and a graph shows how slowly the error shrinks. N tries again | `check` compares it with a normal loop and with the theory |
| [Heat](examples/heat.cu) | `./build/heatExample`: add heat with the mouse | |
| [Volume](examples/volume.cu), [contours](examples/contours.cu) | `./build/volumeExample`, `./build/contoursExample` | |
| [Rivers](examples/rivers.cu) | `./build/riversExample`: build a dam with the mouse, and the rivers find another way | `check` compares every cell with exact methods for one core |
| [Fusion](examples/fusion.cu) | `./build/fusionExample`: one rain map from radar, gauges and forecast | `check` compares it with the true rain |
| [Digits](examples/digits.cu) | `./build/digitsExample`: draw a digit, and a neural network reads it | 99.16 % of 10 000 test digits are right, the same as in PyTorch |
| [Pipeline](examples/pipeline.cu) | `./build/pipelineExample`: outlines of cells in a noisy picture | |
| [Universes](examples/universes.cu) | `./build/universesExample`: the terrain of an optimization with 17 parameters | `check` compares it with the real terrains |
| [Gallery](examples/gallery.cu) | `./build/galleryExample`: an overview that you click into: charts, a scan, land with groundwater, flows and moving points. H shows the keys | with a folder, it saves all views as pictures |
| [Record](examples/record.cu) | `./build/recordExample`: saves waves while they are computed, and plays them forwards and backwards | `check` compares the file with what was computed, `benchmark` shows what saving costs |
| [Map](examples/map.cu) | `./build/mapExample`: turn and zoom a terrain, with and without blending | `benchmark` compares a texture with normal code |
| [Blocks](examples/blocks.cu) | `./build/blocksExample`: a histogram and a blur, with and without shared memory | the results must be the same |
| [Loops](examples/loop.cu), [benchmark](examples/benchmark.cu) | `./build/loopExample`, `./build/benchmarkExample` | |

### A dam breaks
![A valley with a dam, the flood in the town, and when the water came](docs/flood.png)

`./build/floodExample` computes a flood on 1.5 million cells and draws it in 3D, live. Fly with W, A, S, D and the mouse, and press X to break the dam. With the right mouse button you build your own dams, F fills their lakes, and `./build/floodExample N36W113.hgt` does it in the Grand Canyon, or on any other SRTM elevation file.

It solves the shallow water equations, and `check` compares them with exact solutions:

| | |
|---|---|
| A dam break onto wet and onto dry ground | 0.2 and 0.3 % off with 2000 cells |
| A lake between hills | stays at rest: slower than 0.1 mm/s |
| A wave between hills | loses less than 0.0001 % of its water in 5000 steps |
| Rain on a slope, against Manning's formula | depth 4 % off, and the rain that falls runs off |

One step takes 0.12 ms on a TITAN RTX. It is made to understand floods, not to plan for them: that needs measured river beds, calibration and an approved model. [Lesson 12](tutorials/12_flood.md) explains how it works.

### Seeing an optimization with 17 parameters
![The guessed terrain of two parameters, the same ground in other universes, and all pairs of parameters](docs/universes.png)

Every trial of an optimizer says something about the terrain of the error. With 17 parameters that terrain cannot be drawn, but its slices can. The [universes example](examples/universes.cu) guesses the whole terrain from the trials, with all parameters (kriging), and shows:

* **the terrain** of two parameters, with the others at the best trial. The pin is the best trial.
* **parallel universes**: the same ground, with a third parameter from low to high. If only the height changes, that parameter does not interact with the ground. If the shape changes, it does.
* **all 136 pairs**: small terrains above the diagonal, and how strongly each pair interacts below it. Click one to go there.

`./build/universesExample` runs it live on the Rosenbrock, Griewank and Ackley functions, and T switches to the real terrain. `./build/universesExample trials.csv` shows your own trials: the parameters first and the error last on each line.

`./build/universesExample check` compares it with the real terrains, and with the usual 2D plot: the average of the trials near each place. 1 is perfect. After 5040 trials:

| | Best universe: 2D plot | guess | Other universes: 2D plot | guess | Interacting pairs: 2D plot | guess |
|---|---|---|---|---|---|---|
| Rosenbrock | 0.93 | 0.96 | 0.80 | 0.81 | 9 of 16 | 14 of 16 |
| Griewank | 0.95 | 1.00 | 0.95 | 0.99 | | |
| Ackley | 0.95 | 0.99 | 0.92 | 0.94 | | |

The 2D plot is already good for the general shape. The guess is mostly better at finding which parameters interact. Know its limits:

* It shows the large shapes. The small ripples of Ackley and Griewank are lost: 5000 trials are few in 17 dimensions.
* It does not replace the optimizer. "Ranks unseen trials" in the corner falls to about 0 late in the search, when all new trials are close to the best one and to each other.
* It needs trials that change several parameters at once. An optimizer that changes one at a time says little about interactions, and the example warns about that. Adding random trials helps.

## Tutorials
| | You learn |
|---|---|
| [1. Memory](tutorials/1_memory.md) | Own, keep, borrow, and copying with `=` |
| [2. Kernels and loops](tutorials/2_kernels.md) | Running code on the GPU, and its two rules |
| [3. Measuring and checking](tutorials/3_speed.md) | Is it faster, and is it still right? |
| [4. A live window](tutorials/4_window.md) | Seeing your data while it is computed |
| [5. 3D](tutorials/5_scene.md) | Volumes, points and balls |
| [6. A complete graphics pipeline](tutorials/6_graphics.md) | How a picture is made, from data to light and shadow |
| [7. Simulating flow](tutorials/7_flow.md) | CFD, and how to check it |
| **[8. Colliding galaxies](tutorials/8_nbody.md)** | A complete n-body program: formula, kernel, check, window, speed |
| **[9. An ocean](tutorials/9_ocean.md)** | A complete program with an FFT: wave theory, cuFFT, sharp crests, light on water |
| **[10. A network that reads digits](tutorials/10_digits.md)** | A neural network as a pipeline: from PyTorch to four kernels |
| **[11. From terrain to rivers](tutorials/11_rivers.md)** | A pipeline with branches and joins, like GStreamer: where does the rain go? |
| **[12. A flood in 3D](tutorials/12_flood.md)** | Shallow water on real terrain, exact checks, and drawing it with one ray for each pixel |
| [13. Threads that work together](tutorials/13_blocks.md) | Blocks, shared memory, and waiting for each other: kernels in parts |

![Two galaxies before, during and after they meet](docs/nbody.png)

## Seeing your data
![Heat simulation](docs/heat.png)

`smartWindow` shows data while it is being computed:
```C++
#include "smartCuda_lib/smartCuda_window.h"

smartWindow window(800, 800, "heat");
while (window.isOpen())              // until it is closed, or Escape is pressed
{
	smartLaunch(spread, now.shape(), now, next);
	swap(now, next);                 // exchanges the arrays without copying
	window.show(now, 0, 1);          // black is 0, yellow is 1
}
```
The window lends its graphics memory to CUDA, so data on the GPU that draws the screen never passes through the CPU. Data on the CPU or on another GPU is copied first, and it also works where CUDA cannot share with the display, such as a virtual screen.

* `show(data)` without a range uses the smallest and largest values. `show(data.slice(z, 1))` shows one plane of a 3D array.
* `mouse(i, j)` tells which element is being clicked, and `savePicture` saves the picture.
* Needs GLFW and OpenGL. It is built if GLFW is installed (`sudo apt install libglfw3-dev`). Otherwise `cmake -B build -DSMARTCUDA_WINDOW=ON` downloads it.

Use `savePicture("picture.png")` for PNG. `compare(before, after)` shows two arrays with a divider you can drag, `overlay(data, effect)` shows an effect in color on top of the data, `label("text")` writes on the window, and `pressed(GLFW_KEY_SPACE)` reads the keyboard.

Run the [heat simulation](examples/heat.cu) with `./build/heatExample`, and hold the left mouse button to add heat.

### Ready-made charts and views, side by side
![Land with a lake, a block cut open to show groundwater and layers, a map and a chart](docs/page_land.png)

You bring the data, the page draws the rest: axes, round numbers, names, colors, and moving, zooming, turning and flying.
```C++
smartPage page(2, 2);
page[0].title("The land").terrain(land).water(lake);
page[1].title("Below ground").terrain(land).water(lake).groundwater(table).below(clay).below(rock).cut();
page[2].title("How deep is the water table?").image(depth);
page[3].title("Along the middle").axes("x", "height (m)").line(ground, "ground").line(level, "water table");

while (window.isOpen())
{
	/* compute */
	page.update(now, next);             // like swap(now, next), and every panel follows
	page.update("ground", newGround);   // or other data for one layer
	window.show(page);
}
smartSave(page, "page.png", 1400, 900); // also without a window
// smartFilm film("page.mp4"); and film.add(page); for each frame record a film
// smartRecorder record("data.npy"); and record.add(now); save the data in the background, for numpy or to play it back
```
There are `scatter`, `line`, `area`, `band`, `bars`, `histogram`, `image`, `contours`, `slice`, `volume`, `points`, `balls`, `terrain`, `mesh`, `surface`, `streamlines`, `arrows` and `picture`. A scan needs one line, `page.explore(scan)`:

![Three slices of a made-up head, and a 3D view with one corner cut out](docs/page_scan.png)

A page can have more **views** behind it. Give a panel somewhere to lead, and a click on its title opens it. The picture grows out of the panel, and backspace takes it back:
```C++
page[0].opens("details");
page.view("details", 2, 1)[0].title("All of it").line(flow);
```
![An overview with a chart, land, a flow and a scan, and the names of the views at the top](docs/page_overview.png)

H shows all keys, and you can choose your own: `page.key(smartFlyForward, GLFW_KEY_UP);`. More in the [graphics chapter](blackbook/8_graphics.md) of the blackbook. The pictures are from `examples/gallery.cu`, and the data is made up.

### 3D, contours, axes and labels
![The same 3D data as glow, surface and voxels](docs/volume.png)
```C++
window.showVolume(density, smartSurface, 0.5f); // 3D data: smartGlow, smartSurface or smartVoxels. 0.5 is the level
window.showPoints(points, values, 0.01f);       // float3 or float4. the values choose the colors, and are optional
window.showContours(heights, 10);               // 2D data, with lines between 10 levels
window.axes("x (mm)", "y (mm)", 0, 20, 0, 12);  // names, numbers and a color bar. axes3D(...) for 3D
window.label(50, 40, "peak");                   // text at a position in the data. x, y, z in 3D
window.saveWindow("figure.png");                // with the axes and labels
```
![Waves in a pond, with contours, axes and labels](docs/contours.png)

* Drag to turn a 3D scene, and scroll to zoom. `window.camera` does the same from the program.
* Without a window, also on a computer without a display: `smartSave(smartDrawVolume(density, 800, 600), "a.png")`. `smartDrawPoints` and `smartDrawContours` work the same way, without axes and labels.
* All of it is drawn by normal kernels, so it also works in the CPU version, but slower.
* Points shine through each other, so they do not hide what is behind them.

Run the [volume](examples/volume.cu) and [contours](examples/contours.cu) examples with `./build/volumeExample` and `./build/contoursExample`.

## Pipelines
![The input and the edges, with a divider, and the outlines on top of the input](docs/pipeline.png)

A pipeline runs your own functions one after the other. You write the kernels, and it owns the memory in between:
```C++
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out, int radius);
smartCompute edges(smartView<float> in, smartView<float, smartWrite> out);

smartPipeline<float> p;
p.add("blur", blur, 3);              // a kernel, and its extra arguments
p.add("edges", edges);

auto result = p.run(picture);        // borrowed, valid until the next run
window.show(p);                      // look inside every stage, live
p.save("snapshots");                 // every layer as a picture, and layers.txt with their values and times
```
* `p.layer("blur")` is the output of a stage, `p.milliseconds(1)` how long it took on the GPU, and `p.enable("blur", false)` switches it off.
* A stage can also be a function with several kernels, or a call to Thrust: `p.add("name", [](const smartMemory<float> &in, smartMemory<float> &out) { ... });`
* Input on the GPU is borrowed, not copied: keep it alive and unchanged while you look at `layer(0)`. A temporary, or `p.run(std::move(picture))`, is taken over by the pipeline.
* A stage can make another shape: `p.add("small", {320, 240}, smaller);`. 0 means the same as the layer before, so `{10, 0}` makes rows of 10.
* Each stage keeps its own memory, so that every layer can be shown.
* In `window.show(p)`: A shows all layers at once, and a click opens one. The arrow keys choose the layer, the mouse moves the divider, space switches to the overlay, D switches the stage off, and S saves a snapshot.
* Without a window: `smartSave(a, "a.png")` saves any 1D or 2D array, and `smartMeasure(a)` gives its smallest, largest and average value.

Run the [example](examples/pipeline.cu) with `./build/pipelineExample`.

### Branches and joins, like in GStreamer
![The rivers of the Grand Canyon, and all layers of the pipeline that found them](docs/rivers.png)

`add` returns the layer it makes. Use a layer twice, and you have a branch. Give a kernel several layers, and they join:
```C++
smartPipeline<float> p;
auto land = p.input();
auto rain = p.input<float>("rain");                            // a second input

auto light = p.add("shade", shade, land);                      // two branches from the same layer
auto filled = p.add("filled", fill, land);
auto water = p.add("water", collect, filled, rain);            // reads two layers
auto map = p.add("map", drawMap, land, light, filled, water);  // everything comes together, as uchar4

p.setInput(rain, rainfall);
p.run(elevation);
window.show(p.layer(map));
```
* **Types**: each layer has the type of its kernel's output: numbers, whole numbers, colors. A wrong connection is an error with an explanation, mostly from the compiler.
* **Order**: a stage starts when the layers it reads are done. `p.sync()` lets the next stage wait for everything before it, and `p.wait()` waits until all is done.
* **Several GPUs**: `p.useDevice("filled", 1)` moves a stage to GPU 1. Data is copied there when it is needed, and both GPUs work at the same time. Two equal branches of 9 ms ran 1.4 times faster on two GPUs.
* **The plan**: `smartSave(p, "process.png")` draws the whole pipeline, with every layer, its shape and its time. `page[0].pipeline(p)` shows it live, and `p.graph()` is text for Graphviz.

![A pipeline with three inputs that makes one rain map, as boxes and arrows](docs/process.png)

The picture is made by the [rivers example](examples/rivers.cu), from real elevation data. Without a file it makes up a terrain. Hold the mouse button to build a dam: a lake grows behind it, and the river finds another way. [Lesson 11](tutorials/11_rivers.md) explains it, with a dictionary for GStreamer users.

### Merge layers without a kernel
![Radar, gauges and forecast, the error that is left, and the fused rain](docs/fusion.png)

Give `add` a function of single values, and it runs for every element of any number of layers:
```C++
auto model = p.resize("forecast", coarse, radar);                 // the same shape as the radar
p.add("mean", smartOps::average, radar, gauges, model);      // missing values (NaN) are left out
p.add("mix", smartOps::blend, radar, model, trust);               // radar * trust + model * (1 - trust), with a trust for each element
p.add("rain", smartOps::fuse, radar, radarError, gauges, gaugeError, model, modelError);
p.add("mine", smartCall<mix>, radar, gauges, 0.5f);           // your own: smartAnywhere float mix(float, float, float)

auto all = p.stack("all", radar, gauges, model);                  // three planes of one array
auto parts = p.split("part", all, 3);                             // and back, without a copy
auto wide = p.joinX("wide", radar, model);                        // side by side. joinY: one below the other
```
`p.multiply`, `p.transpose` and `p.dot` calculate with [matrices](blackbook/3_reference.md#matrices). There are 26 [operators](blackbook/3_reference.md#operators), and your own are as fast as a kernel written by hand.

The picture is from the [fusion example](examples/fusion.cu), `./build/fusionExample`. It makes one rain map from a noisy radar that sees nothing behind a mountain, from 60 rain gauges, and from a coarse forecast. The true rain is known, because it is made up: the typical error is 1.50, 1.43 and 1.00 mm/h for each of them, 0.78 for their average, and 0.73 for `fuse`, which also tells how sure it is at each place.

### Turn it while it runs
![The average on the left and the median on the right of a divider, with two knobs](docs/tuning.png)

Which radius is best? Is the median better than the average? Do not compile again for each try:
```C++
auto radius = p.knob("radius", 3, 0, 20);          // a number that you can turn
p.add("blur", blur, radius);
p.addVersion("blur", "median", median, radius);   // another kernel for the same stage
```
In `window.show(p)`:

| Key | |
|---|---|
| up, down | turn the knob, ten times as far with shift. Tab: the next knob. R: back to its start |
| V | the next version of the stage |
| K | keeps the settings, and compares them with what you try next: before on the left, now on the right, with the largest difference and both times |
| space | shows the difference on top of the data |
| S | saves the pictures, and the settings |

Both sides are computed from **the same frame**, also if the input moves. `p.loadSettings("snapshot_1/settings.txt")` loads what you found. It works without a window too, for example in a test: `p.compare(before, "edges").largest`.

### A neural network, from the inside
![A drawn 3, what each layer of the network finds in it, and the answer](docs/digits.png)

Draw a digit with the mouse, and watch a small network recognize it. The network is a [pipeline](examples/digits.cu) of four short kernels, and every layer is on the screen while you draw: `./build/digitsExample`. [Lesson 10](tutorials/10_digits.md) builds it step by step.

## Is it fast, and is it right?
**Is it slower than plain CUDA?** In our [benchmark](benchmarks/speed/README.md), copies and kernels take the same time. Starting a kernel takes about 1 us longer, and a pipeline of 4 stages about 9 us. Define `NDEBUG` for full speed: it removes the index checks. CMake does it with `-DCMAKE_BUILD_TYPE=Release`.

### Measuring
```C++
smartBenchmark bench("blur, 1024 x 1024");
bench.add("before", [&] { ... });
bench.add("after", [&] { ... });
bench.run();                         // many rounds, in which they take turns
bench.check(before, after, 1e-5);    // are the results the same?
bench.print();
bench.save("report.csv");            // with the GPU, the versions and the date
```
It shows the median, the range of the middle 80% of the rounds, and how many times faster each version is, or that there is no clear difference. `smartTimer` measures any part of a program, and `smartLabel` names it in NVIDIA Nsight. The [example](examples/benchmark.cu) compares a normal loop with a kernel: `./build/benchmarkExample` on the GPU, and `./build/benchmarkExampleCpu` on all cores.

### The same code in three places
The gravity of the [n-body example](examples/nbody.cu), 67 million pulls:

| One step with 8192 bodies | Time | |
|---|---|---|
| `for`, one core | 615 ms | |
| `smartForOn(smartCores, ...)`, 24 threads | 61 ms | 10 times faster |
| `smartLaunch`, TITAN RTX | 1.9 ms | 322 times faster |

The computer was also busy with other work, so the times for the CPU could be somewhat better. This is a good case for a GPU: much work for little data. See [when a loop is worth it](#a-for-loop-on-the-gpu) for bad ones.

## Compared with CUDA and Thrust
The same small program, which copies a picture to the GPU, blurs it and copies it back. All four are in [benchmarks/compare](benchmarks/compare) and give the same result:

| | Lines | Characters, without spaces |
|---|---|---|
| Plain CUDA | 30 | 938 |
| Thrust | 27 | 680 |
| Smart CUDA, with a kernel | 16 | 452 |
| Smart CUDA, with `smartFor` | 13 | 279 |

| What you have to do | Plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|
| Free the memory | yourself | automatic | automatic |
| Copy data | pointer, bytes and direction | `=` or `copy` | `=` |
| Choose blocks and threads | yourself | automatic | automatic |
| Find a 2D position | `i + w * j` | `k % w`, `k / w` | `in(i, j)` |
| Find errors | check every call | exceptions | exceptions |
| Use memory of other code | pointer | wrapped pointer | `smartBorrow` |
| See the data live | build it yourself | build it yourself | `window.show(a)` |

**Want to compare the details?** [Six complete programs with a live window](blackbook/4_three_ways.md), each written in plain CUDA, Thrust and Smart CUDA. They draw the same pictures:

![Two waves, a flame, two patterns, sorting, a mosaic, bodies](docs/compare.png)

**The speed of six problems:** [the code of all three](benchmarks/compare/README.md), with results that are checked against a normal loop. Times contain all copies:

| | Lines: plain CUDA | Thrust | Smart CUDA | Time: plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|---|---|---|
| Add two arrays | 26 | 15 | 6 | 12.5 ms | 12.6 ms | 12.4 ms |
| Spread heat | 33 | 28 | 19 | 5.8 ms | 12.5 ms | 6.6 ms |
| Sum of products | 34 | 8 | 7 | 6.7 ms | 6.6 ms | 7.1 ms |
| Filter and sort | 51 | 18 | 14 | 19.4 ms | 7.9 ms | 8.1 ms |
| Mean of each group | 39 | 19 | 20 | 6.8 ms | 7.8 ms | 6.6 ms |
| Gravity | 37 | 34 | 21 | 2.2 ms | 4.0 ms | 2.3 ms |

Plain CUDA is the fastest for many short kernels (heat). Thrust is the best choice for a sum of products, and Smart CUDA uses it for sorting.

These are small examples, written by the authors of Smart CUDA. Thrust has many more algorithms, and plain CUDA gives full control over shared memory, streams and textures. Both have more users, documentation and testing. You can use them together with Smart CUDA.

**Using an AI agent?** Give it [AGENTS.md](AGENTS.md). In a [small test](benchmarks/agents/README.md), agents that had only read that page got 40 of 40 programs right at the first attempt. So did agents using plain CUDA, with about twice as much code.

## Use it in your project
**With CMake:**
```CMake
add_subdirectory(Smart-Cuda)
add_executable(app app.cu)
target_link_libraries(app PRIVATE smartCuda)        # or smartCudaWindow, for live windows
target_compile_features(app PRIVATE cxx_std_17 cuda_std_17)
```
`smartCudaCpuExecutable(appCpu app.cu)` makes the version for the CPU.

**Without CMake:** add `-IsmartCudaTest/smartCudaTest` and `-std=c++17`, and what you use of these:

| For | Add |
|---|---|
| `smartFor` | `--extended-lambda` |
| `smartWindow` | `-lglfw -lGL` |
| `smartForOn(smartCores, ...)` | `-Xcompiler -fopenmp -lgomp` |
| full speed | `-O2 -DNDEBUG` |

| Header | Contains |
|---|---|
| `smartCuda_lib/smartCuda_030.h` | memory, kernels, loops, pipelines, timers, pictures |
| `smartCuda_lib/smartCuda_algorithms.h` | the same, and sorting, sums and scans. Compiles slower |
| `smartCuda_lib/smartCuda_window.h` | the same as the first, and live windows |

**On a Mac (experimental):** [CuMetal](https://github.com/Lulzx/cuda-metal) compiles CUDA for Apple GPUs. On a Mac mini with an M4 and CuMetal 0.9.5, memory, kernels, `smartFor`, atomics, small pipelines and the algorithms work. Drawing does not compile yet, and `p.resize` gave wrong results for some shapes with the standard `double` of CuMetal, which has about 48 bits. `--fp64=ieee64` is exact, but slower.
```
brew install lulzx/tap/cumetal
cumetalc -std=c++17 -O3 --fp64=ieee64 -DNDEBUG -IsmartCudaTest/smartCudaTest app.cu -o app
```
CuMetal is a project of others. Check your results, for example against the CPU version. In kernels of your own, it loses the minus sign when a `short` becomes a `double`: write `(double)(int)v`.

**In code that exists already:** you can start with one function. `smartBorrow(pointer, n)` uses memory of the old code and never frees it, and `a.data()` gives a pointer to any CUDA library.

## When something goes wrong
| You see | Try |
|---|---|
| `Warning: ... extended-lambda` or an error in a `smartFor` | add `--extended-lambda`, and end the loop with `};` |
| `smartFor` in a constructor or a private function does not compile | a limit of nvcc: move it to a public function |
| An error about sizes that do not match | `=` needs the same number of elements. To replace an array: `swap` it with a new one |
| Results are a little different each time | a kernel reads what another thread writes. Use a second array and `swap`, or test the loop with `smartOrderCheck` |
| Values that are not numbers | `smartMeasure(a).bad` counts them. Check after each step to find the first one |
| The first run takes long | compile for your GPU, such as `-arch=sm_75` |
| It is slower than a normal loop | there is too little work, or data is copied for every loop. See [when a loop is worth it](#a-for-loop-on-the-gpu) |
| No window examples were built | install GLFW, or `cmake -B build -DSMARTCUDA_WINDOW=ON` downloads it |
| No CUDA compiler was found | only the CPU versions are built. Add `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` |

`ctest --test-dir build` runs all tests.

## Versions, plans and license
* **v0.3** is described on this page. Tested on Linux, not yet on Windows.
* **v0.2.1** has the API of 2014, with `smartArray` and `smartArrayWrapper`. It is still included and tested: see [its own page](docs/v0.2.md), and [how to switch to v0.3](blackbook/7_from_v0.2.md).
* [CHANGELOG.md](CHANGELOG.md) tells what changed in each version.

For NVIDIA GPUs and the CPU. Apple GPUs are [experimental](#use-it-in-your-project). Surface memory has no wrapper, but you can use them in your kernels as usual. It has few users so far, so please report what does not work.

### History
* **Around 2010: `smartArray`**, a separate library by the same author. It had dynamic arrays, and operators for the basic math types, to make code easier to write.
* **2013: Smart CUDA** brings the idea to the GPU, with wrappers for arrays on the CPU and the GPU.
* **2026: v0.3** is written anew. Memory knows who frees it, the same program runs with and without a GPU, and the data can be seen while it is computed. Since 0.3.4, the operators are back: `c = a + 2 * b`, now as one kernel on the GPU.

### Features under consideration for future releases
- [-] Live visualization of GPU data (heatmaps, contours, 3D points and volumes done; line plots to do)
- [-] Managed memory (`smartUnified` in v0.3)
- [-] Smart Kernel
- [-] Smart Device
- [-] SmartArrayWrapper.apply_func()
- [ ] SmartArrayWrapper.apply_funcAsync()
- [-] SmartArrayWrapper.sort() (`smartSort` in v0.3)
- [ ] SmartArrayWrapper.sortAsync()
- [-] SmartArrayWrapper.reduce() (`smartSum`, `smartLowest` and `smartHighest` in v0.3)
- [-] SmartArrayWrapper.scan() (`smartScan` in v0.3)
- [-] Smart Array Wrapper basic mathematical operators (`c = a + 2 * b` in v0.3)
- [-] Full integration with STL::array and STL::vector
- [-] Full integration with Thrust::host_vector and Thrust::device_vector
- [-] Basic integration with OpenCL, OpenMP, TBB, and C++ AMP (v0.3 runs on the CPU with OpenMP; AMD and others to do) 
- [ ] Integration with other CUDA libraries 
- [-] Multi-Host and Multi-Device data allocation and management
- [ ] Etc.

### Authors and Contributors
The original creator of Smart CUDA is Mark Amo-Boateng (@markamo). 

### License
MIT, see [LICENSE](LICENSE).

### Support or Contact
Having trouble with Smart CUDA? Check out this [Wiki](https://github.com/markamo/Smart-Cuda/wiki). Visit http://markamo.github.io/Smart-Cuda/ or https://github.com/markamo/Smart-Cuda for latest news and source codes. Feel free to contact smartcuda@outlook.com for additional support.

