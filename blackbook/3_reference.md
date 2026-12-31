# 3. Reference

Every name of the library, with its limits. `T` is any plain data type: numbers, or a `struct` without pointers to its own parts and without constructors that do work.

| Header | Contains |
|---|---|
| `smartCuda_lib/smartCuda_030.h` | everything except the two below |
| `smartCuda_lib/smartCuda_algorithms.h` | also `smartSum`, `smartLowest`, `smartHighest`, `smartSort`, `smartScan`, `smartFilter`. Compiles slower |
| `smartCuda_lib/smartCuda_window.h` | also `smartWindow`. Needs GLFW |

## Memory

### Making memory
| Call | Returns |
|---|---|
| `smartOwn<T>(x, y, z, w)` | memory that the variable frees at the end of its scope |
| `smartKeep<T>(x, y, z, w)` | memory that lives until you clean it |
| `smartBorrow(pointer, x, y, z, w)` | GPU memory of someone else. Never freed |
| `smartBorrow(vector)` | a `std::vector` as CPU memory. Read-only if the vector is `const` |
| `smartMemory<T> a;` | empty. The first `=` gives it memory, with the shape of the source |

* `y`, `z` and `w` can be left out. `x` is the fastest direction: neighbours in `x` are next to each other in memory.
* `smartOwn` and `smartKeep` set everything to 0.
* Sizes are `smartSize`, a 64-bit integer.
* `smartKeep` remembers the line that made it. If it is never cleaned, the program says so when it ends.
* `smartBorrow` checks where a pointer comes from: borrowing a CPU pointer as GPU memory is an error.

### Places
A second word in the angle brackets chooses the place: `smartOwn<T, smartHost>(n)`, `smartBorrow<smartHost>(pointer, n)`.

| Place | Where | The CPU uses it with `a(i, j)` | Kernels use it |
|---|---|---|---|
| `smartDevice` | GPU memory, the default | no: `=` or `get` | yes |
| `smartHost` | normal CPU memory | yes | no. `smartFor` copies it |
| `smartPinnedHost` | CPU memory that the GPU can reach | yes | yes, but slowly |
| `smartUnified` | moves to where it is used | yes | yes |

With pinned and unified memory, call `smartWait()` before `a(i, j)` on the CPU, to read or to write, if a kernel, operators (`a = b + c`), `smartTiles` or a pipeline (`p.run()`) use the array. If two GPUs use the same pinned or unified memory, your own kernels do not wait for the other GPU: call `smartWait()` there first, with `{ smartOnDevice gpu(1); smartWait(); }`. Everything else in the library waits by itself.

### `smartMemory<T, place>`
| Call | |
|---|---|
| `a = b;` | copies all elements, between any places and GPUs. Also from a `std::vector`, a C array or `{1, 2, 3}`. The number of elements must match |
| `a.toVector()` | a new `std::vector` with a copy |
| `a.get(i, j, k, w)` | a copy of one element, from anywhere. Slow: for checking |
| `a(i, j, k, w)` | the element itself, for CPU, pinned and unified memory |
| `a.borrow()`, `a.peek()`, `a.copy()`, `a.slice(start, count)` | see [live or snapshot](#live-or-snapshot) |
| `swap(a, b)` | exchanges two arrays without copying. Not `std::swap` |
| `a.clean()` | lets go now: frees it if owned or kept |
| `a.size()`, `a.sizeX()`, `a.sizeY()`, `a.sizeZ()`, `a.sizeW()` | number of elements, in all and in each direction |
| `a.shape()` | the size for `smartLaunch`, a `smartShape`. Up to 3 dimensions |
| `a.data()` | the pointer |
| `a.print("flow")` | prints one line: `flow: 640 x 480 float, 1.17 MB on GPU 0, from 0 to 9.5, mean 2.1, 3 NaN or infinite`. For looking at what was loaded. It waits for kernels, so not in a fast loop |
| `a.view()` | a `smartView`, with `smartWrite` unless `a` is `const T`. Kernels get one automatically |
| `a.device()` | the number of the GPU that holds it |
| `a.owns()` | does this variable free the memory? |

* It cannot be copied by accident: `auto b = a;` does not compile. Write `auto b = a.copy();` for the data, `auto b = a.borrow();` for the same memory, or `std::move(a)` to hand it over.
* With one index, `a(i)` and `a.get(i)` count in memory order, also in 2D.
* **`=` on borrowed memory writes into it.** `auto rows = a.slice(0, 2); rows = other;` changes `a`.

<!-- code: throws=cannot copy 5 elements into 4
-->
```C++
auto a = smartOwn<float>(4);
a = std::vector<float>(5);   // throws: "cannot copy 5 elements into 4. use slice() to copy a part"
```

### How many dimensions?
| | |
|---|---|
| Memory, views, `=`, `slice`, `swap`, `get` | 4 |
| Loops: `smartFor` to `smartFor4D` | 4 |
| Sums, sorting, scans, filters, `smartMeasure` | any. They see all elements in memory order |
| Pipelines | 4 with functions, 3 with kernels |
| `smartLaunch` | 3, because CUDA has 3 directions. For 4D, use `smartFor4D`, or launch it for each `a.slice(w, 1)` |
| Pictures and `window.show` | 2. Show a plane of a volume with `a.slice(k, 1)`, or all of them with `smartTiles(a)` |
| `showVolume`, `smartDrawVolume` | 3. Show a moment of a 4D array with `a.slice(w, 1)` |

For more than 4, combine two directions into one: `x = a + na * b`, and back with `a = x % na` and `b = x / na`.

### Live or snapshot?
| | All of it | A part |
|---|---|---|
| The live state, which you can change | `a.borrow()` | `a.borrow(start, count)`, the same as `a.slice(start, count)` |
| The live state, read-only | `a.peek()` | `a.peek(start, count)` |
| A snapshot, as a new array | `a.copy()` | `a.copy(start, count)` |
| A snapshot, into an array that exists | `b = a;` | `b = a.slice(start, count);` |

* `start` and `count` are elements in 1D, rows in 2D, planes in 3D, and volumes in 4D.
* The first two rows of the table use the memory of `a`. They must not be used after it is freed.
* `peek()` returns a `smartMemory<const T>`. It works in kernels with `smartView<T>`, in loops, sums and windows. Writing to it does not compile.
* `copy()` makes memory in the same place, on the same GPU, and can be changed, also if it comes from a `peek()`.

**Does `=` copy?** Look at what is on the left. `b = ...` copies into an array that exists. `auto x = ...` only gives a name to what the right side says: `auto x = a.borrow();` is live, and `auto x = a.copy();` is a snapshot.

### Calculating with whole arrays
<!-- code
const int n = 5;
auto a = smartOwn<float>(n), b = smartOwn<float>(n), c = smartOwn<float>(n);
a = {1, 2, 3, 4, 5};
b = {5, 4, 3, 2, 1};
---
CHECK(c.get(0) == 11 && c.get(4) == 7 && equal.get(2) == 1 && equal.get(1) == 0 && a.get(4) == 14 && a.get(1) == 5);
-->
```C++
c = a + 2 * b;
smartMemory<unsigned char> equal = a == b;
a.slice(1, 4) = a.slice(0, 4) + a.slice(1, 4) * 2;    // overlapping slices: as if the right side was copied first
```
| | |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b`, `-a` | element by element. `a * b` is not a matrix product: that is `p.multiply` |
| `a += b`, `-=`, `*=`, `/=` | into `a` |
| `a < b`, `>`, `<=`, `>=`, `==`, `!=` | 0 or 1 for each element, for `smartMemory<unsigned char>` or any other type |
| `a && b`, `a \|\| b`, `!a` | what is not 0 is true. As in a loop, the right side is only calculated where it matters: `b != 0 && a / b > 3` never divides by 0 |

* On either side is an array or a number. Arrays need the same shape, and must be in the same place: on one GPU, or on the CPU. Nothing is copied between them behind your back.
* `=` runs all operators of a line as one kernel. On the GPU it returns before the kernel is done, like `smartLaunch`. It keeps the memory of `c`, and writes through a borrow or a slice. If `c` is empty, it gets memory and the shape.
* Not with `auto`: `a + b` is a description that points to `a` and `b`, until `=` runs it. Write `smartMemory<float> d = a + b;`. The compiler refuses the use of such a description later. A function or lambda that returns `a + b` needs this type too, not `auto`: its own arrays are gone when it ends, and the compiler cannot see that.
* Pinned and unified memory can be used by all GPUs and by the CPU. The operators wait for the other GPUs before they use it. Your own kernels do not: call `smartWait()` on the GPU that wrote it.
* Types follow C++: `1 / a` is 0 for most whole numbers. But a number beside a `float` array becomes `float`, so `a * 0.1` is not slowed down by `double`.
* The last digit can be different on the CPU and the GPU, as in kernels: the GPU rounds `a * b + c` once.
* For numbers only, not for `float3`. No functions such as `sqrt`, and no conditions: use `smartFor` or a kernel.

### Kept memory
| Call | |
|---|---|
| `k.clean()` | cleans the memory of this variable |
| `smartClean(pointer)` | cleans it by its pointer, if the variable is gone |
| `smartCleanAll()` | cleans everything from `smartKeep` |
| `smartKeptCount()` | how much is there? |

<!-- code
---
CHECK(smartKeptCount() == 0);
-->
```C++
float *makeTable(int n) // for code that only knows pointers
{
	auto k = smartKeep<float>(n);
	return k.data();        // the memory stays when k is gone
}

float *table = makeTable(100);
smartClean(table);
```

## Kernels

### Words in a kernel
| Word | |
|---|---|
| `smartCompute name(...)` | starts a kernel. The same as `__global__ void` |
| `smartAnywhere float name(...)` | starts a function that kernels and normal code can call. The same as `__host__ __device__` |
| `smartX()`, `smartY()`, `smartZ()` | the position of this thread |
| `smartXlocal()`, `smartXblock()`, `smartShared`, `smartTogether`, `smartCarry<T>`, `smartBarrier()` | for threads that [work together](#smartlaunchkernel-shape-arguments) in a block |
| `smartView<T>`, `smartView<T, smartWrite>` | an array to read, and one to write |

A `smartView` is **a reference, not a copy**: the pointer, and the sizes. It is 40 bytes for an array of any size. What a kernel writes through it is in the array. Without a flag it is **read-only**, and with `smartWrite` the kernel can read and write.

| In your program | In a kernel | Whose data? | Writing |
|---|---|---|---|
| `a`, `a.borrow()`, `a.slice(...)` | `smartView<T, smartWrite>` | the same, live | yes |
| `a`, `a.peek()` | `smartView<T>` | the same, live | does not compile |
| `a.copy()` | either | its own, a snapshot | does not change `a` |

<!-- code
auto a = smartOwn<float>(100);
---
CHECK(before.get(3) == 0 && now.get(3) == 7 && a.get(3) == 7 && now.data() == a.data());
-->
```C++
smartCompute setTo(smartView<float, smartWrite> v, float value)
{
	if (smartX() < v.size()) v[smartX()] = value;
}

auto before = a.copy();              // a snapshot
auto now = a.peek();                 // the same memory, read-only
smartLaunch(setTo, a.size(), a, 7.0f);
// now.get(3) is 7, before.get(3) is still 0. smartLaunch(setTo, a.size(), now, 7.0f) does not compile
```
* A `smartView<T, smartWrite>` is also a `smartView<T>`: a function that only reads takes both.
* If you forget `smartWrite`, a kernel that writes does not compile. `smartView<const T>` is accepted too, and is the same as `smartView<T>`.
* In Kokkos and `std::span`, a view can be written. Here it cannot, unless you say so.
* Read-only is about **your** access. If someone else writes to `a`, a `peek()` or a `smartView<T>` sees the new values.
* `const smartMemory<T> &` in a function does not protect the data, like a `T *const` pointer. It only says that the memory is not freed, resized or exchanged. To protect the data, take a `const smartMemory<const T> &`, and call the function with `a.peek()`.

A `smartView` has `v[i]` for the position in memory order, `v(x, y, z, w)`, `v.size()`, `v.sizeX()` to `v.sizeW()`, and `v.data()`. Without `NDEBUG`, a wrong index stops the kernel with a message.

`atomicAdd`, `atomicSub`, `atomicMin`, `atomicMax`, `atomicExch` and `atomicCAS` are those of CUDA, and also work on the CPU. Older GPUs cannot add a `double` this way: compile for `sm_60` or later if you need it.

### `smartLaunch(kernel, shape, arguments...)`
Runs a kernel for every position. The shape is `n`, `{nx, ny}`, `{nx, ny, nz}` or `a.shape()`.

* It runs on the GPU that holds the arrays. All of them must be on the same one.
* It returns before the kernel is done. Kernels on the same GPU wait for each other, and `=` waits too.
* Blocks have 256 threads: 256 in 1D, 16 x 16 in 2D, 8 x 8 x 4 in 3D. For others, use `smartLaunchBlocks`.
* It rounds up to whole blocks, so a kernel must check its position.
* The limits are those of CUDA: 65 535 blocks in `y` and `z`.
* The kernel is a pointer, so a template needs its types: `smartLaunch(twice<float>, n, a)`. With a comma in the types, add parentheses.

`smartLaunchBlocks(kernel, shape, block, arguments...)` also chooses the block: `256`, `{16, 16}` or `{8, 8, 4}`, with at most 1024 threads. The threads of a block can work together:

| In the kernel, also with Y and Z | In CUDA |
|---|---|
| `smartX()` or `smartXglobal()`: the position in the whole launch | `blockIdx.x * blockDim.x + threadIdx.x` |
| `smartXlocal()`: the position in the block | `threadIdx.x` |
| `smartXblock()`: which block it is | `blockIdx.x` |
| `smartXblockSize()`: how many threads it has | `blockDim.x` |
| `smartShared float part[256];`: memory of the block, not zeroed | `__shared__ float part[256];` |
| `smartBarrier();`: waits for all threads of the block that have not returned | `__syncthreads();` |

Without the parts below, a kernel can use `smartBarrier()` as in CUDA. Better:

```
smartShared float part[256];                          // for the block
smartCarry<float> mine;                               // for each thread
smartTogether { mine = ...; part[smartXlocal()] = mine; };
smartTogether { ... part[smartXlocal() + 1] ... mine ... };
```
**`smartTogether { ... };`** is a part of a kernel. All threads of the block finish it before the next part starts. On the GPU, there is a barrier at its end. On the CPU, it is a loop over the threads of the block.

* `return` in a part skips the rest of this part, for this thread.
* `smartX()` and `smartXlocal()` must be inside the parts. On the CPU, what is outside runs once for the block. This is checked there, before the first part only without `NDEBUG`.
* Variables from outside are read-only in a part. `smartShared` memory is not.
* `smartCarry<T> v;`, declared before the parts, is a variable that each thread keeps from one part to the next. Not zeroed. Use it like a `T`, with `v()` where the type must be exact, and `v->x` for a struct.
* All threads of a block must reach the same parts: conditions on the position go inside.

`smartBarrier()` also works on the CPU, but only on Linux for now, and it is slow: the blur in `examples/blocks.cu` takes 9 to 13 times longer with it, and no longer with `smartTogether`. A kernel uses one or the other. [Lesson 13](../tutorials/13_blocks.md) explains all of this step by step, and there are [recipes](2_recipes.md#working-in-blocks).

### `smartTexture<T> t(data, edge, how)`
A copy of 1D, 2D or 3D data, to read between its elements. Freed at the end of the scope. It can be moved, not copied.

| | |
|---|---|
| `t = data;` | new data of the same shape |
| `edge` | outside of the data: `smartEdgeSame` (the default: the last element), `smartEdgeWrap` (the data again), `smartEdgeMirror`, `smartEdgeZero` |
| `how` | `smartSmooth` (the default) blends, `smartNearest` takes one element, for classes and masks |
| In a kernel: `smartTextureView<T> t` | `t(x)`, `t(x, y)`, `t(x, y, z)`, `t.sizeX()` to `t.sizeZ()` |
| `T` | `float`, `float2`, `float4`. `unsigned char` and `unsigned short` become a `float` from 0 to 1, and `uchar4` a `float4` |

The sizes have the limits of CUDA: 131 072 in 1D, 16 384 in each direction in 3D. There is no writing to textures. In a program for the GPU, `smartForOn` with the CPU cannot read them.

<!-- code
auto a = smartOwn<float>(10);
auto b = smartOwn<int>(10);
smartFor(i, 10, a) { a[i] = i + 0.6f; };
---
CHECK(b.get(9) == 9);
-->
```C++
template <typename From, typename To>
smartCompute convert(smartView<From> in, smartView<To, smartWrite> out)
{
	const smartSize i = smartX();
	if (i < out.size()) out[i] = (To)in[i];
}

smartLaunch((convert<float, int>), a.size(), a, b);
```

### `smartWait()`
Waits for all work on the current GPU, and throws if a kernel failed. A kernel that fails, for example by using a wrong address, is only noticed here, or by the next `=`.

## Loops

### `smartFor(i, n, arrays...) { ... };`
| Call | |
|---|---|
| `smartFor(i, n, a, b)` | for each `i` from 0 to `n - 1` |
| `smartFor2D(i, j, w, h, a, b)` | for each `i` and `j` |
| `smartFor3D(i, j, k, nx, ny, nz, a, b)` | in a volume |
| `smartFor4D(i, j, k, w, nx, ny, nz, nw, a, b)` | in 4 directions, such as volumes over time |
| `smartForOn(place, i, n, a, b)` | chooses where and how |
| `smartForOn2D`, `smartForOn3D`, `smartForOn4D` | the same with more directions |

* **The arrays:** 1 to 8 names of `smartMemory`, `std::vector` or C arrays. Not an expression: write `auto part = a.slice(0, 9);` first.
* Inside, they are a `smartView`: `a[i]`, `a(i, j)`, `a(i, j, k, w)`, `a.sizeX()`.
* Everything else is copied into the loop, and cannot be changed there.
* CPU arrays are copied to the GPU for every loop, and back unless they are `const`.
* `return` skips to the next step. There is no `break`.
* With `nvcc`, it needs `--extended-lambda`. It does not work in a constructor or in a private function of a class: a rule of `nvcc`.

| Place | |
|---|---|
| `smartGpu` | on the GPU. In a program for the CPU, on all cores |
| `smartCores` | on all cores of the CPU |
| `smartInOrder` | on one core, step after step |
| `smartOrderCheck` | in order, and once more backwards. Throws if the results are different |
| `smartGroups(d)` | step `i` may use the results of step `i - d` and earlier. In 2D, these are rows, in 3D planes, and in 4D volumes |
| `smartWave()` | only in 2D: a step may use the results to the left, above, and above left |

`smartGroups(d, smartCores)` or `smartWave(smartOrderCheck)` combine both. No atomics in `smartForOn`, because they do not exist for normal CPU code in CUDA.

## Algorithms

| Call | Result |
|---|---|
| `smartSum(a)` | a `double`, or a 64-bit integer for integers. 0 for an empty array |
| `smartLowest(a)`, `smartHighest(a)` | an element. NaN is left out. An empty array is an error |
| `smartSort(a)` | sorts the array itself, smallest first, NaN last |
| `smartScan(a, out)` | `out[i]` is the sum of `a[0]` to `a[i]`, in the type of `out`. `out` can be `a` |
| `smartFilter(a, wanted)` | a new array with the elements for which `wanted(element)` is true, in order |

They work on numbers, where the data is: with Thrust on the GPU, and on all cores for CPU memory. A `slice` works too. `wanted` is a `struct` with a `smartAnywhere bool operator()`, and can be any type of element in `smartFilter`.

## Devices

| Call | |
|---|---|
| `smartDeviceCount()` | number of GPUs. 1 in a program for the CPU |
| `smartCurrentDevice()` | the one in use |
| `smartOnDevice gpu(1);` | uses GPU 1 until the end of the scope |

New memory is on the current GPU. Kernels, loops and algorithms run where their arrays are.

## Files
| Call | |
|---|---|
| `smartLoad<T>(path)`, `smartLoad<T, smartHost>(path)` | a file as new memory, with the shape of the file. The ending decides how it is read: `.npy`, `.csv`, `.txt`, `.bin`, `.raw` |
| `smartLoad<T>(path, x, y, z, w)` | with another shape. The number of elements must be the same |
| `smartLoad(a, path)` | into memory that exists, also a `slice`. It keeps its shape |
| `smartSave(a, path)` | the numbers of an array, for the same endings. All other endings make a picture |
| `smartTable t(path)` | a `.csv` or `.txt` file with a title or with text in some columns |
| `t.column<T>("name")`, `t.column<T>(0)`, `t.column<T, smartHost>("name")` | one column as new memory |
| `t.names()`, `t.rows()`, `t.columns()` | what is in the table |

* Numbers become the type of the program. It is an error if one does not fit, such as 2.5 or 300 for `unsigned char`. From `double` to `float` they are rounded.
* `.npy`: whole numbers of 1 to 8 bytes, `bool`, and floating point of 2, 4 and 8 bytes, in both byte orders, C or Fortran order. The last direction of numpy is `x`. For `float3` and the others, it has the numbers of an element.
* `.csv` and `.txt`: columns are `x`, rows are `y`, and a single column is 1D. Between the cells: a comma, a semicolon (then `1,5` is one and a half), tabs or blanks. A title, empty lines and lines with `#` are left out. Empty cells, `nan` and `NA` are NaN, and an error for whole numbers. No line breaks inside a cell.
* `.bin` and `.raw`: only the bytes of the numbers, as they are in memory.
* Text is read and written on all CPU cores if the program is compiled with OpenMP. The whole text must fit into CPU memory. The other files are read in pieces.
* If loading fails, memory that existed can have some of the new numbers.
* A simulation that saves while it runs: `smartRecorder`.

## Looking at results

### Numbers and pictures
| Call | |
|---|---|
| `smartMeasure(a)` | a `smartStats`: `low`, `high`, `sum`, `mean`, `count`, and `bad` for NaN and infinite values, which are left out of the others |
| `smartSave(a, "a.png", low, high, smartHeat)` | 1D or 2D data as a picture, one pixel for each element. Also `.ppm`. Without a range, from the smallest to the largest value |
| `smartSave(picture, "a.png")` | a 2D `smartMemory<uchar4>`, with your own colors |
| `smartTiles(a, columns, empty)` | a new 2D array with all planes of 3D or 4D data side by side, for `smartSave` or a window. Places without a plane get the value `empty` |

The colors are `smartHeat`, black over purple and orange to yellow, or `smartGray`. Their type is `smartColors`, and that of the three styles for volumes `smartVolumeStyle`.

### Drawing without a window
All return a picture, for `smartSave` or for your own work:

| Call | |
|---|---|
| `smartDrawPoints(points, w, h, camera, radius, brightness)` | `float3` or `float4` as small lights |
| `smartDrawPoints(points, values, w, h, camera, radius, brightness, low, high)` | with a value for the color of each one |
| `smartDrawBalls(points, w, h, camera, radius)` | as solid balls. Also with `values` |
| `smartDrawVolume(a, w, h, camera, style, level, low, high)` | 3D data. The style is `smartGlow`, `smartSurface` or `smartVoxels` |
| `smartDrawContours(a, w, h, levels, low, high, colors)` | 2D data as a map with lines |

A `smartCamera` has `x`, `y`, `z` (where it looks), `radius` (how large the scene is), `yaw`, `pitch` and `zoom`.
<!-- code
auto points = smartOwn<float3>(50);
smartFor(i, 50, points) { points[i] = make_float3(cosf(i * 0.5f), sinf(i * 0.5f), i * 0.02f - 0.5f); };
auto volume = smartOwn<float>(16, 16, 16);
smartFor(i, 16 * 16 * 16, volume) { volume[i] = (float)i; };
---
CHECK(balls.sizeX() == 320 && balls.sizeY() == 240);
-->
```C++
smartCamera camera;
camera.radius = 1.5f;
camera.pitch = 0.8f;                                      // from higher up
auto balls = smartDrawBalls(points, 320, 240, camera, 0.05f);
smartSave(balls, "balls.png");
smartSave(smartDrawVolume(volume, 320, 240, camera, smartVoxels, 2000), "volume.png");
```

### `smartTriangles(volume, level)`
The surface where 3D data crosses a level, as `smartMemory<float3>` with 3 points for each triangle, from -1 to 1 along the longest side. The surface is closed, also at the edges of the data. The order of the triangles can change from run to run. In `smartCuda_page.h` and `smartCuda_window.h`.

### `smartWindow window(w, h, "title", visible);`
| Call | |
|---|---|
| `isOpen()` | once for each frame. False when the user closes the window or presses Escape |
| `show(a, low, high, colors)` | 1D or 2D data |
| `show(picture)` | your own colors, `uchar4` |
| `show(pipeline)` | the layers of a pipeline: arrow keys for the layer, A for all of them, space for divider or overlay, D switches a stage off, S saves. Up and down turn a knob, tab chooses it and R resets it. V: the next version of a stage. K: compares with the settings of this moment. A layer of another shape than the input is shown alone, and 3D as tiles |
| `showAll(pipeline)` | all layers at once, with their times |
| `showContours(a, levels, low, high, colors)` | a map with lines |
| `showPoints(points, radius, brightness)` | also `showPoints(points, values, radius, brightness, low, high)` |
| `showBalls(points, radius)` | also `showBalls(points, values, radius, low, high)` |
| `showVolume(a, style, level, low, high)` | 3D data |
| `compare(before, after, low, high, colors)` | two arrays with a divider, moved with the mouse |
| `overlay(data, effect)` | an effect in color on top of the data in gray |
| `axes("x", "y", x0, x1, y0, y1)` | names and numbers around 2D data, until `noAxes()`. Also `axes3D` with `z` |
| `label("text")` | in the corner. `\n` starts a new line, `""` removes it |
| `label(x, y, "text")`, `label(x, y, z, "text")` | at a place in the data, with a small cross, until `clearLabels()`. Without the cross on a picture with your own colors |
| `mouse(i, j)` | 2D: true while the left button is held, with the element under it. `mouse(i, j, GLFW_MOUSE_BUTTON_RIGHT)`: another button. `mouse(i, j, -1)`: without one |
| `scroll()` | 2D: how far the wheel was turned since the last call |
| `pressed(key)` | true once for each press: `'A'`, `GLFW_KEY_SPACE` |
| `held(key)` | true as long as the key is down, for example to fly |
| `savePicture("a.png")` | the colors, one pixel for each element |
| `image()` | the same as a `std::vector<uchar4>` |
| `saveWindow("a.png")` | the whole window, with axes and text |
| `camera` | for 3D. The mouse changes it, and so can you |
| `device()` | the GPU that draws the window, or -1 if the data goes through the CPU |

### `smartPage page(columns, rows);`
Charts, maps and 3D views next to each other. `page[0]` is the panel at the top left. In `smartCuda_window.h`, or in `smartCuda_page.h` for programs without a window.

| | |
|---|---|
| `window.show(page)` | live, with the mouse and the keys |
| `smartSave(page, "a.png", w, h)` | as a picture |
| `page.draw(w, h)` | the picture as `smartMemory<uchar4>`. It belongs to the page |
| `page.update(now, next)` | exchanges two arrays of the same shape, like `swap`. Layers that show one of them, or a slice of it, show the other |
| `page.update("name", arrays...)`, `page[0].update("name", arrays...)` | new data for a layer, with as many arrays as in the call that made it, and of the same types. If several layers of a panel have this name, such as a band and its line, it is the first with such arrays. Also `"water"`, `"groundwater"` and `"paint"` of a terrain |
| `page[0].mouse(i, j)`, `page[0].mouse(i, j, -1)` | true while the left button is held in this panel, or always, with the element under the mouse. With `double`, the place in a chart |
| `page.explore(volume, level, low, high)` | three slices and a 3D view, on the first 4 panels |
| `page.choose(x, y, z)`, `chosenX()`... | the point where all slices meet |
| `page.view("name", columns, rows)` | more panels behind this page. Later, `page.view("name")` finds them. All views share the keys and the point of the slices |
| `page[0].opens("name")`, `page.open("name")`, `page.opens()` | a click on the title leads there, go there now, and which view is seen |
| `page.name("overview")`, `page.transition(seconds)` | the name of the first view, and how long it takes from one to the next. 0: at once |
| `page.showOnly(i)`, `page.reset()` | one panel on the whole page, `-1` for all. Back to the start |
| `page.key(action, key)`, `page.key(action)`, `page.noKeys()` | your own keys. `0` is none |

`smartFilm film("a.mp4", w, h, picturesPerSecond)` records a film: `add(page)` or `add(picture)` for each picture, then `finish()`. Without a size it is 1280 x 720, with 30 pictures in a second. `size()` and `seconds()` are how long it is. Needs ffmpeg.

Saving data, with `smartCuda_record.h` and `-pthread`:

| | |
|---|---|
| `smartRecorder record("a.npy", whenFull, queue);` | saves steps in the background. `smartWaitIfFull` or `smartSkipIfFull`, and how many arrays can be on their way: 4 |
| `record.add(a)`, `record.add(number)` | the next step, always with the same shape and type. `false` if it was skipped |
| `record.finish()` | waits until all is written. Throws if it failed, for example if the disk is full |
| `record.size()`, `record.skipped()` | how many steps |
| `smartRecording<float> saved("a.npy");` | opens a file. The first direction of numpy are the steps, then z, y, x |
| `saved.step(k)` | reads step k, always into the same memory. `saved.size()`, `saved.sizeX()`... |

What a panel shows. Each returns the panel, so that you can write them in a row:

| | matplotlib has | |
|---|---|---|
| `scatter(x, y, "name")`, `scatter(x, y, values, "name")` | `scatter` | more than 20 000 points: brighter where there are more |
| `line(y, "name")`, `line(x, y, "name")` | `plot` | `NaN` is a gap |
| `area(y, "name")`, `area(x, y, "name")` | `fill_between` and `plot` | a line, shaded down (or up) to 0. `x` must grow. With `logY()`, to the bottom |
| `band(x, low, high, "name")` | `fill_between` | `x` must grow |
| `bars(values, {"a", "b"}, "name")` | `bar` | a second call puts its bars next to the first |
| `histogram(values, steps, "name", low, high)` | `hist` | up to 256 steps |
| `level(y, "name")` | `axhline` | |
| `image(a, "name", colors, low, high)` | `imshow` | a second one covers the first where it is high |
| `contours(a, levels, "name")` | `contourf` | |
| `slice(volume, smartAlongZ, "name")` | | or `smartAlongX`, `smartAlongY` |
| `volume(a, style, level, "name", low, high)` | | styles as in `showVolume` |
| `points(p, radius)`, `points(p, values, radius)`, `balls(...)` | `scatter` in 3D | `float3` or `float4`, from -1 to 1 |
| `mesh(points, triangles, values, "name")` | `plot_trisurf` | `triangles` are `int3`. Without them, 3 points for each. `values` give colors |
| `surface(volume, level, colors, "name")` | | triangles where the data crosses the level, made again for each picture |
| `streamlines(u, v)`, `arrows(u, v)` | `streamplot`, `quiver` | also on an `image`. The lines run in a window |
| `streamlines(u, v, w, "name", lines)`, `arrows(u, v, w, "name", across)` | `quiver` in 3D | 500 lines, 12 arrows next to each other |
| `terrain(heights)` | `plot_surface` | then `water`, `groundwater`, `below`, `paint`, `cells`, `tall` |
| `picture(p)` | | your own `uchar4` data |
| `pipeline(p)` | | a pipeline as boxes and arrows. A click shows one layer alone |

Right after a chart: `opacity(0.3f)` (`alpha`), `sameColor()` (as the chart before it), `color(uchar4)`. They stay after `update`.

How it looks: `title`, `axes("x", "y")`, `axes("x", "y", x0, x1, y0, y1)` for maps in your units, `rangeX(low, high)`, `rangeY(low, high)`, `logX()`, `logY()`, `equal()` (`set_aspect("equal")`), `note(x, y, "text")` (`annotate`), `clearNotes()`, `cut()`, `span(columns, rows)`, `clear()`, `show("name", false)`, `camera`. A new `smartPage page(2, 2)` is like `plt.subplots(2, 2)`. The difference is the data: a page draws from GPU memory, and always what is in it now. For figures in a paper, matplotlib has better text and vector files: `a.toVector()` and a file bring the data there.

* `smartMemory` is borrowed, and must live as long as the page. A `std::vector` is copied at the call. Use `update` when it has changed.
* Elements can be any number type. They are drawn as `float`.
* A panel has charts and maps, or 3D, but not both. In 3D, `balls`, `mesh`, `surface`, `streamlines` and `arrows` hide each other where one is nearer, so they can be in one scene. `points`, `volume` and `terrain` are shown alone.
* A triangle is drawn by one thread. Many small ones are fast, a few that fill the window are not.
* Eight colors are given to charts in a fixed order, and more layers all get the last one: use another panel then.

The keys, for the panel under the mouse:

| Action | Key | |
|---|---|---|
| `smartFlyForward`, `smartFlyBack`, `smartFlyLeft`, `smartFlyRight`, `smartFlyUp`, `smartFlyDown` | W S A D E Q | in 3D |
| `smartLookAround` | shift | while dragging, in 3D: the eye stays where it is |
| `smartNextSlice`, `smartLastSlice` | page up, page down | |
| `smartLookX`, `smartLookY`, `smartLookZ` | X Y Z | |
| `smartNextStyle`, `smartCut` | V C | |
| `smartOnePanel`, `smartReset`, `smartHelp` | M R H | |
| `smartNextView`, `smartMainView` | tab, backspace | or click on the names at the top |
| `smartLayer1` to `smartLayer9` | 1 to 9 | layers on and off. Or click on their names |

## Measuring

### `smartTimer`
Starts when it is made. `milliseconds()` waits for the GPU and gives the time of everything. `gpuMilliseconds()` gives the time on the GPU only. `print("name")` writes the first one, and `restart()` starts again.

### `smartBenchmark bench("title", rounds, repeats);`
| Call | |
|---|---|
| `add("name", work)` | a way to do the work. The first one is what the others are compared with |
| `run()` | all of them take turns, for 31 rounds. Short work is repeated in each round |
| `check(a, b, tolerance)` | are these results the same? After `run()` |
| `print()` | median, range, and how many times faster, or "no clear difference" |
| `save("a.csv")`, `append("a.csv")` | a table for a spreadsheet, with the computer and the date |
| `milliseconds(i)`, `low(i)`, `high(i)` | the median, and the range of the middle 80 % |
| `timesFaster(i)`, `clear(i)` | compared with the first. Is the difference larger than the noise? |
| `passed()`, `size()` | were results checked, and the same? The number of versions |

### `smartLabel label("name");`
Names a part of the program in NVIDIA Nsight, until the end of the scope. `smartMachine` has the names of the `device` and the `software`.

## Pipelines

### `smartPipeline<T> p;`
`T` is the type of the first input, `float` if you leave it out. Other layers can have any type. The name of a layer must be unique in its pipeline, and have 63 bytes at most: 63 letters, or fewer with letters such as ä. Above 50 there is a warning.

| Call | |
|---|---|
| `add("name", kernel, arguments...)` | a kernel with the input first, the output second, and then its arguments. It reads the stage before |
| `add("name", kernel, layer, layer, arguments...)` | the same, but it reads these layers. The kernel has one `smartView<...>` for each, then its output, a `smartView<..., smartWrite>`. Returns its layer, a `smartLayer<U>` |
| `add("name", {128, 0}, kernel, arguments...)` | the same, with an output of another shape, up to 4 directions. 0 is the same as the layer before |
| `add("name", function)`, `add("name", {10}, function, layer, layer)` | any function that takes a `const smartMemory<...> &` for each layer, and then its output, `smartMemory<...> &` |
| `input()`, `input<U>("name")` | the first input, and one more. Both return a layer |
| `setInput(layer, memory)` | the data of an input. Borrowed, like the input of `run` |
| `run(input)`, `run()` | runs all stages, with a new first input or with the same. The result is borrowed, and valid until the next run. It is empty if the last layer has another type than `T` |
| `layer(l)`, `layer<U>("name")`, `layer(i)` | the output of a stage. 0 is the first input. Without `<U>`, the type is `T` |
| `enable("name", false)` | switches a stage off: it passes its first input on. `enabled(i)` asks. Not for a stage with a shape of its own, or that changes the type: `canDisable(i)` |
| `useDevice(gpu)`, `useDevice("name", gpu)` | the GPU for all stages, or for one. Else they run where the first input is |
| `knob("name", start, low, high, step)` | a number that can change between runs, a `smartKnob`. Give it to `add`, or use it in a function. `knob = 5` or `turn("name", 5)`. Outside of the range is an error, and also what its type cannot hold: a knob for whole numbers holds them exactly up to 2^53 |
| `addVersion("stage", "version", kernel, layers..., arguments...)` | another kernel or function for a stage, with the same type of output. Without layers it reads the same one |
| `chooseVersion("stage", "version")`, `chooseVersion("stage", 1)` | which version runs. 0 is the first, with the name of the stage |
| `settings()`, `useSettings(settings)` | all knobs, versions, and what is switched off, as a small `smartSettings`. `useSettings` changes nothing if it fails |
| `saveSettings("file")`, `loadSettings("file")` | the same as a text file |
| `compare(settings, layer)` | runs the pipeline with these settings and with the current ones, on the same inputs. Returns a `smartChange`: `largest`, `average`, `different`, `count`, `difference`, `millisecondsBefore`, `millisecondsNow` |
| `sync()` | the next stage that you add waits for all stages before it |
| `wait()` | until all GPUs are done. Throws if a kernel failed |
| `overview(width, height)` | all layers in one picture |
| `graph()` | the plan as text for Graphviz |
| `smartSave(p, "process.png", w, h)`, `smartDrawPipeline(p, w, h)` | the plan as a picture, with the layers, their shapes and times. Without a size, it is large enough for all of it. In `smartCuda_page.h` |
| `reads(i)` | the numbers of the layers that a stage reads |
| `milliseconds(i)` | the time of a stage, 0 for all |
| `save("folder", low, high, colors)` | every layer as a picture, `layers.txt` with values and times, the plan as `pipeline.dot`, and `settings.txt` |
| `size()`, `name(i)` | number of stages, and their names |

### Operators
`add("name", function, layers..., numbers...)` also takes a function of **single values**. It runs for every element, with one value from each layer, and then the numbers or knobs. The type of the new layer is what the function returns, and `bool` becomes `int`. These exist, in `smartOps`:

| Function | |
|---|---|
| `sum`, `product` | of any number of layers. Missing if one value is missing |
| `average`, `largest`, `smallest` | of any number of layers. Missing values are left out |
| `first` | the first layer that has a value here: `radar, gauges, forecast` |
| `blend` | layers, then a weight for each: `a, b, 0.3f, 0.7f`. Weights can be layers too, with a weight for each element: `a, b, w` is `a * w + b * (1 - w)`, and `a, b, wa, wb` is `a * wa + b * wb`. If the last weight is left out, it is 1 minus the others. The weight of a missing value goes to the others |
| `fuse` | value, error, value, error...: the less certain a value is, the less it counts |
| `fuseError` | the same layers: the error that is left |
| `difference`, `ratio` | `a - b`, `a / b` |
| `saxpy` | `x, y, factor`: `factor * x + y` |
| `pick` | `mask, a, b`: `a` where the mask is not 0, else `b` |
| `abs`, `sqrt`, `exp`, `log`, `sin`, `cos` | of one layer |
| `pow` | `a, exponent`: a number, or another layer |
| `scale` | `a, factor`, or `a, factor, offset` |
| `limit` | `a, low, high`: never below or above |
| `above`, `below` | `a, level`: 1 or 0, as a mask of `int` |
| `valid` | 1, or 0 where the value is missing |
| `convert<U>` | to another type |

Your own function works in the same way, in three forms:

| Form | |
|---|---|
| `smartCall<mix>` | a normal function: `smartAnywhere float mix(float a, float b, float how)` |
| `Mix{}` | a struct with `smartAnywhere float operator()(float a, float b) const`. It can have values of its own |
| `[=] smartAnywhere (float a, float b) { ... }` | a lambda. nvcc needs `--extended-lambda` |

* `NaN` is a missing value. For whole numbers, there is no missing value.
* All layers need the same shape, or a single element, which is then used everywhere.
* One stage can read about 100 layers. For more, use `stack`.
* `fuse` expects standard deviations that are independent of each other. Inputs with the same mistake, for example from the same instrument, make it too sure. An error of 0 means exact, and a value with an error of NaN is left out.

Add, subtract, multiply and divide element by element are `sum`, `difference`, `product` and `ratio`. A weighted sum is `blend`.

### Matrices
`x` is the column, and `y` is the row. In 3D and 4D, each plane is a matrix, and all are calculated at once.

| Call | |
|---|---|
| `multiply("c", a, b)` | matrix times matrix: `a.sizeX()` must be `b.sizeY()`. The result has the rows of `a` and the columns of `b`. If one of them is a single matrix, it is used for all of the other |
| `multiply("c", a, v)` | matrix times vector, if `v` is 1D with `a.sizeX()` elements. The result is 1D |
| `transpose("t", a)` | rows become columns |
| `dot("d", a, b)` | the sum of `a * b` over all elements, as a layer with one element. Added up as `double`, whole numbers as 64-bit |

* The result of `dot` can be given to an operator with any other layer: `add("unit", smartOps::ratio, a, length)`.
* `multiply` is simple, and good for small matrices. For 1024 x 1024, NVIDIA's cuBLAS is about 10 times faster. Call it in a function of your own: `add("c", [](const smartMemory<float> &a, const smartMemory<float> &b, smartMemory<float> &c) { ... }, a, b)`. Its matrices start with the columns, so exchange `a` and `b`.
* For solving equations, inverses and eigenvalues, use cuSOLVER in the same way.

### Shapes of layers
| Call | |
|---|---|
| `stack("name", a, b, c...)`, `stack("name", vector)` | layers of the same shape and type as one array with one more direction: 1D as rows, 2D as planes, 3D as volumes. Any number of them. 4D layers cannot be stacked |
| `joinX("name", a, b, c...)`, `joinX("name", vector)` | layers of the same type side by side. `joinY`: one below the other, `joinZ`: more planes, `joinW`: more volumes. In this direction, their sizes can be different |
| `split("name", layer, parts)` | so many equal parts, as a `std::vector` of layers with the names `name 0`, `name 1`... Nothing is copied |
| `part("name", layer, start, count)` | elements, rows, planes or volumes, like `slice`. Nothing is copied. `start` can be a knob |
| `resize("name", layer, {320, 240}, how)` | the same area with more or fewer elements. 0: as many as before |
| `resize("name", layer, other, how)` | the same, with the shape of another layer |

* `resize` goes smoothly between the values if there are more elements, and takes the average if there are fewer. Missing values are left out. For classes and masks, which must not be mixed, use `smartNearest` for `how`. The default is `smartSmooth`.
* A stage has one output. If your kernel has several of the same type, write them as planes: `add("all", {0, 0, 3}, kernel)`, and then `split("out", all, 3)`.

### Good to know
* Without a shape, a stage makes the same shape as the first layer that it reads.
* Two layers cannot have the same name.
* `compare` runs everything twice, so a function with side effects does them twice. A version that uses random numbers is different each time.
* A stage can only read layers that were added before it, so there are no circles. For feedback, copy a result and give it to an input for the next run.
* The stages are started in the order in which you add them. Those on different GPUs run at the same time, those on one GPU one after the other.
* A kernel runs once for each element of its **output**. Directions that you leave out are 1, not 0.
* The shapes are fixed numbers. For input of another size, only what is 0 or not given changes.
* Input on the GPU is borrowed: do not free or change it while you look at `layer(0)`. A temporary is taken over.
* Memory passed as an extra argument is borrowed too, and must live as long as the pipeline.

## Errors

### `smartError`
A `std::exception`. `what()` says what went wrong, and often what to do. `smartFail("format", ...)` throws one, written like `printf`. On the GPU, `smartCheck(status, "what I was doing")` throws one if a CUDA call failed:
<!-- code: gpu
int free = 0;
---
CHECK(bytesFree > 0);
-->
```C++
size_t bytesFree, bytesTotal;
smartCheck(cudaMemGetInfo(&bytesFree, &bytesTotal), "asking for free memory");
```

## Compiling

| Setting | |
|---|---|
| `NDEBUG` | removes the index checks. `-DCMAKE_BUILD_TYPE=Release` defines it |
| `SMART_CUDA` | is defined if the program is compiled for the GPU |
| `SMART_CPU` | is defined if it is compiled for the CPU |

| CMake | |
|---|---|
| `smartCuda` | link to this |
| `smartCudaWindow` | link to this for windows |
| `smartCudaCpuExecutable(name file.cu)` | makes a program for the CPU |
| `SMARTCUDA_WINDOW` | `ON` builds the windows, and downloads GLFW if it is not installed |
