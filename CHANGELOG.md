# Changelog

## 0.3.5 (31 December 2026)

Only fixes, most of them for memory that the CPU and several GPUs use together. Found in reviews of 0.3.4 by agy and Claude.

- Fixed: with two GPUs, `smartFor`, `smartForOn`, `smartTexture`, `smartLoad`, `smartSave`, `smartTiles`, pages, and pipelines (their inputs and the extra arguments of their stages) could use pinned or unified memory before a kernel of the other GPU had written it.
- Fixed: `p.run(...)` and `p.setInput(...)` with a temporary array in unified memory used it after it was freed. The pipeline copies it now.
- Fixed: pinned or unified memory could be freed while a kernel of the current GPU still used it, if it was made on another GPU.
- Fixed: `smartDrawPoints` and `smartDrawBalls` without values did not work for points on another GPU than the first.
- Fixed: `smartTriangles` did not compile for pinned, unified and CPU memory.
- Fixed: `smartLoad` and `smartSave` did not wait for kernels that use pinned memory, also with one GPU.
- Fixed: `smartSort` and `smartScan` of unified memory returned before they were done if another GPU was the current one.

## 0.3.4 (31 December 2026)

- New: `smartLoad<float>("a.npy")` loads a file to the GPU or the CPU, and `smartSave(a, "a.npy")` writes one. Formats: `.npy` of numpy, `.csv`, `.txt`, `.bin` and `.raw`.
- New: `smartTable` reads one column of a table by its name.
- New: `a.print("flow")` prints one line about an array: its shape, type, size, place, and its smallest, largest and mean value. Useful after loading a file.
- New: operators for whole arrays, element by element: `c = a + 2 * b;`, `a += b;`, `chosen = size > 10 && brightness > 0.5f;`. `+ - * /`, comparisons, and `&& || !`, for arrays of the same shape and numbers. `=` runs them as one kernel, without arrays in between.
- Tables: the largest `float` can be loaded again after saving it as text, `;` and tabs in quotes do not separate cells, and a shape that is too large is an error.
- Fixed: with two GPUs, pinned and unified memory could be freed while a kernel of the other GPU still used it.
- Fixed: with two GPUs, `b = a`, `a.toVector()`, `a.get()`, `smartMeasure` and the algorithms could read pinned or unified memory before a kernel of the other GPU had written it.
- Fixed: a map could read one element behind the end of its data, at the very edge of the picture.
- Fixed: after `setlocale(LC_ALL, "de_DE.UTF-8")`, `bench.save`, `p.saveSettings` and the `layers.txt` of `p.save` wrote numbers with a comma, which broke the table and the settings. All files with text have a decimal point now. Old settings with a comma can be loaded.
- Changed: `smartSave` with one of these endings wrote a `.png` picture into a file with the wrong name before. Now it writes the numbers.

## 0.3.3 (29 December 2026)

Fixes after a review of 0.3.2 by Codex. Tested on Linux with GCC and CUDA 12.0, on two GPUs. Not yet run on Windows. For macOS, the tests of the page and of films were only compiled.

- Fixed: `bench.check` said that some different whole numbers are the same, such as 2^53 and 2^53 + 1, or -1 and 4294967295u. They are compared exactly now, also with a tolerance, and also with `double` and `long double`.
- Fixed: `p.compare` missed such changes too, and gave 0 or infinity as the size of very small or very large changes of `double` and `long double` layers.
- Fixed: a knob for whole numbers could silently become another number above 2^53, or outside of its type, also with `knob = value` and `p.loadSettings`. This is an error now, and the knob stays as it was.
- Fixed: two long names of layers could become the same one. The name of a layer can have 63 bytes at most, with a warning above 50.
- Fixed: a `split` that failed left some of its parts in the pipeline.
- Fixed: `smartSave(p, "a.png")` and `page[0].pipeline(p)` did not work for a pipeline on several GPUs.
- Fixed: `page.update("water", data)`, also for groundwater and paint, and the directions of `arrows` and `streamlines`, took data of another shape. So did the colors of a `surface`.
- Fixed: `smartRecording` read files with a damaged header.
- Fixed: `smartFilm` changed what a program does with SIGPIPE, also in its other threads.
- `page.update("name", ...)` finds the right layer if several have one name, such as a band and its line.
- Known limits, as in 0.3.2: a knob without limits can still become infinite, from `1e400` in a settings file or if it is made with a `long double` that is too large for `double`. `p.turn` with a `long double` too small for `double` turns a `bool` knob off.

## 0.3.2 (29 December 2026)

Tested on Linux with GCC and CUDA 12.0. Not yet tested on Windows. First published with only the fix, and again later on the same day with everything below.

- Fixed: a program of two or more files that include Smart CUDA did not link ("multiple definition of `apart`", or of `dividePictures` with `smartCuda_window.h`). This was wrong in 0.3.1 and in 0.3.0.
- A test with two files, for the GPU and for the CPU.
- `smartPage`: ready-made charts, maps and 3D views, several next to each other, live in a window or saved as a picture. `scatter`, `line`, `band`, `bars`, `histogram`, `level`, `image`, `contours`, `slice`, `volume`, `points`, `balls`, `terrain` with water, groundwater and layers below ground, `mesh`, `surface`, `streamlines`, `arrows`, and `picture` for your own drawing. Moving, zooming, turning and flying are the same everywhere, and every key can be changed with `page.key(...)`. `page.explore(volume)` shows a scan from three sides and in 3D.
- `page.update(now, next)` swaps two arrays, and everything on the page that shows them follows. `page.update("name", data)` gives one layer new data. So a page is declared once, before the loop.
- `area(x, y)` shades the area under a line. `.opacity(0.2f)`, `.sameColor()` and `.color(...)` right after any chart. The pi example shows with three shades how far off an estimate usually is.
- `smartFilm film("a.mp4")` and `film.add(page)` record a page as a film, with ffmpeg.
- `smartRecorder record("a.npy")` and `record.add(now)` save the data of a simulation in the background: 4 % slower than without saving in our test, instead of 2 times. `smartRecording` plays it back, and numpy reads the files. In `smartCuda_record.h`.
- `examples/record.cu`: waves that are saved, and played forwards and backwards.
- A pipeline as a picture: `smartSave(p, "process.png")` draws all stages as boxes and arrows, with their layers, shapes and times. `page[0].pipeline(p)` shows it live.
- `page[0].mouse(i, j)`: the element under the mouse, to draw into the data. `axes("x", "y", x0, x1, y0, y1)`: maps in your own units.
- The heat, contours, volume, n-body, particles, flow and fluid examples use `smartPage`. n-body shows if the energy stays, particles how fast the balls are, and the flow example the vortices over time. `volumeExample drops.png` now saves one picture instead of three.
- Blackbook chapter 8, "Graphics".
- `page.view("details", 2, 2)`: more panels behind a page. `page[0].opens("details")` makes a panel lead there, and the picture grows out of it and goes back into it.
- `smartTriangles(volume, level)`: the surface in 3D data as triangles.
- `examples/gallery.cu`: one page with six views that shows all of them.
- `examples/pi.cu`: pi from random points, live, with a graph of the error and what the theory expects.
- `smartLaunchBlocks(kernel, shape, block, ...)`: threads in blocks that work together, on the GPU and on the CPU. In the kernel: `smartXlocal()`, `smartXblock()`, `smartXblockSize()` and `smartXglobal()`, also with Y and Z, `smartShared` for memory of the block, and `smartBarrier()`. On the CPU, `smartBarrier()` needs Linux for now, and is slow.
- `smartTogether { ... };`: a part of a kernel that all threads of a block finish before the next part starts. As fast as a barrier on the GPU, and without its cost on the CPU, on every system. `smartCarry<T>` is a variable that each thread keeps between the parts.
- Tutorial 13, "Threads that work together", and pages about blocks and parts in every chapter of the blackbook.
- `examples/blocks.cu`: a histogram that is 7 to 18 times faster with shared memory, and a blur that is 1.8 times faster. On the CPU, the histogram is 13 to 70 times faster.
- `smartTexture`: reads between the elements of 1D, 2D and 3D data, with blending and four kinds of edges, in kernels and in `smartFor`. On the GPU with its texture hardware, and on the CPU.
- `examples/map.cu`: a terrain that you turn and zoom, live. Its benchmark: rays through a volume are 2.9 times faster with a texture than with normal code.

## 0.3.1 (28 December 2026)

Tested on Linux with GCC and CUDA 12.0. The parts for the Mac were tested on a Mac mini with an M4. Not yet tested on Windows.

- The algorithms also work without Thrust. `smartSum`, `smartLowest`, `smartHighest`, `smartSort`, `smartScan` and `smartFilter` have versions of our own, which only use normal Smart CUDA kernels. They are used if Thrust is not there, or with `-DSMART_OWN_ALGORITHMS`. Thrust is faster, above all for sorting.
- `smartFor` compiles with Clang.
- Experimental: Apple GPUs with [CuMetal](https://github.com/Lulzx/cuda-metal), a CUDA compiler for the Mac. See the README.
- The version in `CMakeLists.txt` is right again. In 0.3.0 it still said 0.2.1.

## 0.3.0 (December 2026)

Tested on Linux with GCC, CUDA 12.0 and 13.1. Not yet tested on Windows.

A new, small core in `smartCuda_030.h`, which can be used together with v0.2.1. Needs C++17.

- Operators for pipelines: `p.add` also takes a function of single values, and runs it for every element of any number of layers. `smartOps` has 26 of them, such as `average`, `blend` and `fuse`. Your own are a struct, a lambda, or `smartCall<name>`.
- `p.stack`, `p.split`, `p.part` and `p.resize`: layers as planes of one array and back, and other sizes. `p.joinX` to `p.joinW`: layers next to each other.
- `p.multiply`, `p.transpose` and `p.dot` for matrices and vectors.
- A stage can read more than 16 layers.
- `examples/fusion.cu`: one rain map from radar, gauges and a forecast, compared with the true rain.
- Pipelines with branches and joins: `add` returns a layer that other stages can read. Layers can have different types, and there can be several inputs: `p.input<int>("name")` and `p.setInput`.
- `p.knob`: numbers that you can turn while a pipeline runs. `p.addVersion` and `p.chooseVersion`: several versions of a stage. `p.settings`, `p.useSettings`, `p.saveSettings` and `p.loadSettings` keep them, and `p.compare` runs two of them on the same input. All with keys in `window.show(p)`.
- `p.sync()`, `p.wait()` and `p.useDevice("stage", gpu)`: stages on several GPUs at the same time. `p.graph()` draws the plan with Graphviz, and `p.overview(w, h)` all layers in one picture.
- `window.showAll(p)`, or the key A in `window.show(p)`: all layers at once.
- Two layers of a pipeline cannot have the same name any more.
- `examples/flood.cu`: a live flood in 3D, on a made-up valley or real elevation data: break dams, build new ones, let it rain. Compared with exact solutions. Tutorial 12 explains it.
- `window.held(key)`, and `window.mouse(i, j, button)` for other buttons.
- `examples/rivers.cu`: from terrain to rivers, lakes and catchments, on real elevation data. Tutorial 11 explains it.
- `smartOwn`, `smartKeep` and `smartBorrow`: memory that knows who frees it.
- `=` copies data between CPU, pinned and GPU memory and between GPUs. It never changes who owns the memory.
- `smartUnified`: memory that the CPU and the GPUs use directly.
- `slice`: a borrowed part of an array. `smartView`: what kernels receive, with 1D to 4D indexing. `smartView<T>` is read-only, `smartView<T, smartWrite>` can be written.
- `smartLaunch`: starts a kernel without choosing blocks and threads, on the GPU that holds its arrays. `smartX()`, `smartY()` and `smartZ()` are the position in a kernel.
- The same program can be compiled for the CPU with any C++17 compiler, without CUDA. Kernels run on all cores with OpenMP. All hardware calls are in one file for each target.
- Pipeline stages can make another shape: `p.add("small", {320, 240}, smaller)`. `smartTiles(a)` lays the planes of 3D data side by side.
- `examples/digits.cu`: a small neural network that reads digits you draw, with every layer on the screen. `examples/digits_train.py` trains it with PyTorch.
- `blackbook/7_from_v0.2.md`: how to switch from v0.2, with old and new code side by side.
- `a.peek()`: the live state, read-only. `a.copy()`: a snapshot as a new array. Both, and `borrow`, also take a part: `(start, count)`.
- `smartFor3D` and `smartFor4D`, also as `smartForOn3D` and `smartForOn4D`.
- `blackbook`: everything in one place, also as a PDF: cheat sheet, recipes, reference, the same six live programs in plain CUDA, Thrust and Smart CUDA, and mistakes. Its code is tested.
- `smartFor` and `smartFor2D`: a for loop that runs on the GPU, also with a `std::vector`. `smartForOn` chooses the GPU or the CPU, checks if the steps depend on each other, and runs loops with some dependencies in groups or waves.
- `benchmarks/compare`: the same programs in plain CUDA, Thrust and Smart CUDA: a blur, and six problems with checked results and times.
- `smartCompute` and `smartAnywhere`: words for kernels and for functions that kernels can call, on every target.
- `smartCuda_algorithms.h`: `smartSum`, `smartLowest`, `smartHighest`, `smartSort`, `smartScan` and `smartFilter`.
- `smartTimer`, `smartBenchmark` with a check of the results and a CSV report, and `smartLabel` for NVIDIA Nsight.
- `benchmarks/speed` compares the speed with plain CUDA and Thrust.
- `AGENTS.md`: the whole API on one page, for AI agents. `benchmarks/agents` compares it with plain CUDA.
- `smartWindow` in `smartCuda_window.h`: shows 1D and 2D data live. Optional, needs GLFW and OpenGL. `examples/heat.cu` is a live heat simulation.
- 3D in `smartWindow`: `showPoints` and `showVolume` (glow, surface or voxels), turned and zoomed with the mouse. `showContours` for 2D data. `axes`, `axes3D` with numbers and a color bar, labels at positions in the data, and `saveWindow`.
- `smartDrawPoints`, `smartDrawVolume` and `smartDrawContours`: the same pictures without a window.
- `showBalls` and `smartDrawBalls`: solid balls. `window.show(picture)`: your own colors. `window.scroll()`: the mouse wheel.
- `tutorials`: seven lessons, from memory to a complete graphics pipeline and flow simulation.
- `examples/fluid.cu` (stir it with the mouse), `examples/mandelbrot.cu`, `examples/particles.cu` (colliding balls) and `examples/cfd.cu` (vortices behind a cylinder, compared with published results).
- `examples/universes.cu`: the terrain of an optimization with many parameters, guessed from its trials. Reads your own trials too.
- `examples/ocean.cu`: an ocean of 262 144 waves with an FFT, compared with the theory of waves. Uses cuFFT if it is there.
- Two tutorials that build a complete program: colliding galaxies and an ocean. The README now starts with v0.3, and v0.2 has [its own page](docs/v0.2.md).
- `examples/nbody.cu` (colliding galaxies), `examples/volume.cu` and `examples/contours.cu`.
- `smartPipeline`: runs a chain of your own kernels, and keeps every layer to look at. It borrows input that is on the GPU. `examples/pipeline.cu` finds the outlines of cells in a noisy picture.
- `compare`, `overlay`, `label` and `pressed` in `smartWindow`, and a view of all stages of a pipeline.
- `smartSave` writes arrays as PNG or PPM pictures, and `smartMeasure` gives their smallest, largest and average value. Neither needs a window.
- Faster compilation, by avoiding large standard headers and Thrust: 2.9 s instead of 4.9 s for a small program, and 4.8 s instead of 14.8 s for the heat example.
- `swap(a, b)`: exchanges two arrays without copying.
- `smartOnDevice`: uses a GPU until the end of the scope.
- Mistakes that used to crash or leak are reported: accidental copies and CPU memory passed to a kernel do not compile; wrong sizes, wrong kinds of pointer and double cleaning throw a `smartError`; kept memory that was never cleaned is listed when the program ends.

## 0.2.1 (28 December 2026)

Builds on Linux with GCC, tested with CUDA 12.0 and 13.1. Not yet tested on Windows.

### Added
- `scopeBorrowed`, for wrapping memory that belongs to someone else. The wrapper never frees it.
- From the author's local v0.2.0: `getLaunchConfig`, `autoSelectDevice`, `printDeviceInfo`, `printDeviceInfoFull`, the MRG32k3a random generator (with 1D to 4D launchers), `smartBlockReduceSUM` and `smartBlockReduceMUL`.
- `smartArray(size..., cudaStatus)`, which v0.1.0 had. In v0.2.0 the status was taken as a second dimension and the array had 0 bytes.
- `slice`, `sliceY`, `sliceZ` and `sliceW`: views of part of an array. `copySlice`: copies any box of a 1D to 4D array.
- CMake build, tests, MIT license.

### Fixed
- Copies between arrays of different sizes wrote past the end of the smaller one.
- Assigning one wrapper to another returned a reference to a local variable.
- `allocSmartDeviceArray` and `seq_allocSmartDeviceArray` crashed when asked to initialize the array.
- Copying a `scopeLocal` wrapper, for example by passing it to a kernel, freed its data twice.
- `wrapSTL` kept a pointer into a temporary copy of the container.
- `wrap(wrapper)` could free data owned by the other wrapper. `wrapView` did not compile.
- `smartRandu` returned the same numbers on every call. `defaultStates` was not usable in kernels.
- `smartRandr` with integers: negative ranges returned 0 twice as often and never the minimum, wide ranges overflowed, and large ranges had few distinct values.
- `smartRandu` and `smartRandr` with `double` only had `float` precision.
- Using the random functions before `initDefaultRand` crashed the GPU context. They now print a message and return an error.
- `smartAND` computed OR.
- `smartReduce_kl` was wrong for block sizes that are not a power of two, and read out of bounds for small arrays with `smartOR` and `smartAND`.
- `smartReduce_kl` did not compile when used with two element types in one file.
- `smartReduceHostOnDevice_beta` read out of bounds. It now uses `smartReduce_kl`.
- `smartBlockReduceSUM` and `smartBlockReduceMUL` truncated floats and read uninitialized memory.
- `vseek4`, `vadv4`, `vpeek4`, `vadv` and `viewAt_1D` used the wrong position. `w++` and `w--` truncated floats.
- `peek`, `peek4`, `vpeek` and `vpeek4` read outside the array, and could crash. They now print a message and return `T()`.
- `peek4` and `vpeek4` changed `ix`...`iw` and `vix`...`viw`.
- `seek`, `adv`, `next`, `prev`, `++`, `--` and their 4D and view versions could leave the array and crash. They now print a message and keep the current position.
- `ix`...`iw` and `vix`...`viw` held the last step after `adv4`, `vadv4`, `next` and `prev`. They now hold the position after every move.
- With `__clean_globals = ON`, wrapping another wrapper or a `std::vector` freed memory that belonged to it.
- `operator[]` checked the previous index instead of the requested one.
- `smartDeviceManager` restored device 0 instead of the device in use, and hid errors.
- `printElapsedTime` did not wait for the measured work.
- The library can be included from several source files.

### Changed
- Sizes, lengths and positions are signed 64-bit (`smartSize`), so arrays can have more than 2^31 elements. Before, larger sizes overflowed silently. `getlen()`, `pos()` and similar methods now return `smartSize`: print them with `%lld`, not `%d`.
- A copy of a wrapper is a view: only the original frees the data, also when `destroy` or `smartFree` is called on the copy.
- `smartFree(wrapper)` also resets the wrapper.
- `initDefaultRand` creates at least 4096 states. They are shared by all source files and kept until `releaseDefaultRand`. Calling `initDefaultRand` again keeps them.
- Removed the global variables `rand_size`, `_default_rand_initialized` and `_default_rand_MRG32k_initialized`.
- Removed the internal kernels `smartReduce_core` and `warpReduce`, which could not give correct results.

### Known limitations
- Texture, surface, constant and shared memory are not supported. Managed memory cannot be allocated with `smartArray`, but can be wrapped as `smartDevice`.
- `smartRandu` with an integer type gives 0, because its values are between 0 and 1. Use `smartRandr`.
- The default random states belong to the device that was current in `initDefaultRand`.
- Each dimension of the `allocSmartDeviceArray` functions is still an `int`, but their total size can be larger. For longer 1D arrays use `smartArray` and `smartFillAsync`.
- `__clean_globals` is separate for each source file.
- nvcc warns about `__host__` functions called from `__host__ __device__` functions.
- `smartAverage` is not a true average when used in a reduction.
