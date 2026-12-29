# 7. From v0.2 to v0.3

For programs that use `smartArray` and `smartArrayWrapper`. Both versions can be used in the same file, so you can change one part at a time.

**What is the difference?**

| | v0.2 | v0.3 |
|---|---|---|
| Memory | make it with `smartArray`, then wrap it, and choose a scope | one call, and its name says who frees it |
| Kernels | choose blocks and threads | say how many elements |
| Errors | returned, or printed | thrown, with an explanation |
| Runs on | NVIDIA GPUs | NVIDIA GPUs and the CPU |
| Needs | any C++ of CUDA | C++17: `nvcc -std=c++17` |

## The same program, before and after
Before:
<!-- code: gpu
---
CHECK(wHb[5] == 11 && wHb[99] == 199);
-->
```C++
#include "smartCuda_lib/smartCuda.h"

__global__ void twicePlusOne(int *out, const int *in, int size)
{
	for (int i = __global_index(); i < size; i += __stride()) out[i] = 2 * in[i] + 1;
}

const int n = 100;
smartArrayWrapper<int, smartHost> wHa(smartArray<int, smartHost>(n), n, scopeLocal);
smartArrayWrapper<int, smartHost> wHb(smartArray<int, smartHost>(n), n, scopeLocal);
smartArrayWrapper<int, smartDevice> wDa(smartArray<int, smartDevice>(n), n, scopeLocal);
smartArrayWrapper<int, smartDevice> wDb(smartArray<int, smartDevice>(n), n, scopeLocal);

smartSequence(wHa.inner_ptr(), n, 0);
wDa = wHa;
twicePlusOne<<<2, 64>>>(wDb.inner_ptr(), wDa.inner_ptr(), n);
cudaError_t status = wHb = wDb;
if (status != cudaSuccess) printf("%s\n", cudaGetErrorString(status));
```
After:
<!-- code
---
CHECK(b[5] == 11 && b[99] == 199);
-->
```C++
#include "smartCuda_lib/smartCuda_030.h"

const int n = 100;
auto da = smartOwn<int>(n), db = smartOwn<int>(n);
smartFor(i, n, da) { da[i] = (int)i; };
smartFor(i, n, da, db) { db[i] = 2 * da[i] + 1; };
std::vector<int> b = db.toVector();
```

## Dictionary

### Memory
| v0.2 | v0.3 |
|---|---|
| `smartArray<T, smartDevice>(x, y)`, then a wrapper with `scopeLocal` | `auto a = smartOwn<T>(x, y);` |
| a wrapper with `scopeGlobal`, the default | `auto a = smartKeep<T>(x, y);` |
| a wrapper with `scopeBorrowed` | `auto a = smartBorrow(pointer, x, y);` |
| `smartArray<T, smartHost>(n)` | `std::vector<T>`, or `smartOwn<T, smartHost>(n)` |
| `smartArray<T, smartPinnedHost>(n)` | `smartOwn<T, smartPinnedHost>(n)` |
| `w.wrap(pointer, n, scope)` | `auto a = smartBorrow(pointer, n);`. For a variable that exists: `swap(a, b);` with the borrowed `b` |
| `w.destroy()`, `smartFree(pointer)` | `a.clean()`. For kept memory also `smartClean(pointer)` |
| `__clean_globals = ON;` | `smartCleanAll();` |
| `w.inner_ptr()` | `a.data()` |
| `w.getlen()` | `a.size()`, and `a.sizeX()` to `a.sizeW()` |

### Moving data
| v0.2 | v0.3 |
|---|---|
| `wDa = wHa;` | `da = ha;` |
| `wDa.copy(wHa)`, `wDa.copy(pointer, n, smartHost)` | `da = ha;`, `da = smartBorrow<smartHost>(pointer, n);` |
| `w.slice(20, 10)` | `a.slice(20, 10)` |
| `w.sliceY(2, 3)`, `sliceZ`, `sliceW` | `a.slice(2, 3)`. It always takes the last direction: rows in 2D, planes in 3D |
| `w.copySlice(box, 5, 4, 2, 3)` | a loop: see [below](#a-box-of-an-array) |
| `w.setViewDim(100, 10)` and `viewAt(i, j)` | `auto view = smartBorrow(a.data(), 100, 10);` and `view(i, j)` |

### Kernels
| v0.2 | v0.3 |
|---|---|
| `__KERNEL__ void f(...)`, `__global__ void f(...)` | `smartCompute f(...)`. The old words work too, but only on the GPU |
| parameters `const T *a, T *b, int size` | `smartView<T> a, smartView<T, smartWrite> b`. They know their sizes, and are read-only without `smartWrite` |
| a wrapper as a parameter | `smartView<T, smartWrite>` |
| `__global_index()`, `__global_index(1)` | `smartX()`, `smartY()` |
| `for (i = __global_index(); i < n; i += __stride())` | `smartSize i = smartX(); if (i >= a.size()) return;` |
| `__shared__`, `__syncthreads()` | `smartShared`, and [kernels in parts](2_recipes.md#change-a-cuda-kernel-with-__syncthreads-into-parts) with `smartLaunchBlocks`. The old words work too, but only on the GPU |
| `f<<<blocks, threads>>>(...)`, `smartConfig` | `smartLaunch(f, n, ...)`, or `smartFor` without a kernel |

### The rest
| v0.2 | v0.3 |
|---|---|
| `smartFill(pointer, n, 5)`, `smartFillAsync` | `smartFor(i, n, a) { a[i] = 5; };` |
| `smartSequence(pointer, n, 0)` | `smartFor(i, n, a) { a[i] = (int)i; };` |
| `appy_func_core`, `transform_core` | `smartFor` with up to 8 arrays |
| `smartBlockReduceSUM`, `smartReduce_kl` | `smartSum(a)`, `smartLowest(a)`, `smartHighest(a)`. For others: Thrust, with `a.data()` |
| `smartEvent`: `recStart`, `recStop`, `elapsedTime` | `smartTimer timer;`, `timer.milliseconds()` |
| `smartDeviceManager`: `mapDevice(1)`, `setDevice`, `resetDevice` | `{ smartOnDevice gpu(1); ... }` |
| `cudaError_t` from every call | `try` and `catch (const smartError &e)` |

## The same word, but not the same meaning
Read this part even if you skip the rest.

* **`peek`.** In v0.2, `w.peek(3)` reads the element 3 places further. In v0.3, `a.peek()` is the whole array, read-only. For one element: `a.get(i)`.
* **A second variable for the same memory.** A v0.2 wrapper can be copied: `w2(w1)` is the same memory. In v0.3, that does not compile. Say what you want: `a.borrow()` for the same memory, `a.copy()` for new memory.
* **No scope.** A v0.2 wrapper without a scope is `scopeGlobal`, and nobody frees the memory until you do. In v0.3 nothing is kept unless you write `smartKeep`, and what you forget is reported when the program ends.
* **New memory.** `smartArray` does not clear it. `smartOwn` and `smartKeep` set it to 0.
* **`a[i]` on the CPU.** Write `a(i)` for a `smartMemory` in CPU memory. In kernels and loops, both work.
* **`=` with different sizes** throws an error in v0.3. Into an empty `smartMemory`, it makes the memory first.
* **Passing to functions.** `smartMemory` goes by reference: `void f(smartMemory<float> &a)`, or `const smartMemory<const float> &a` to only read.

## Changing a program step by step
Each step works alone. Test after each one.

**1. Compile with C++17, and add the new header.** Nothing else changes.

**2. Change one kernel.** The new kernel gets the old memory: `smartBorrow` never frees it.
<!-- code: gpu
---
CHECK(check[0] == 1 && check[49] == 99);
-->
```C++
smartCompute twicePlusOne(smartView<int> in, smartView<int, smartWrite> out)
{
	const smartSize i = smartX();
	if (i < out.size()) out[i] = 2 * in[i] + 1;
}

const int n = 50;
smartArrayWrapper<int, smartDevice> wIn(smartArray<int, smartDevice>(n), n, scopeLocal);    // old
smartArrayWrapper<int, smartDevice> wOut(smartArray<int, smartDevice>(n), n, scopeLocal);
smartSequenceAsync(wIn.inner_ptr(), n, 0, 1);

auto in = smartBorrow(wIn.inner_ptr(), n), out = smartBorrow(wOut.inner_ptr(), n);          // new
smartLaunch(twicePlusOne, n, in, out);
std::vector<int> check = out.toVector();
```
**3. Change one array.** Old kernels and functions get the new memory with `data()`. If they need a wrapper, use `scopeBorrowed`: with `scopeLocal`, the memory would be freed twice.
<!-- code: gpu
---
CHECK(a.get(49) == 5 && smartSum(a) == 250);
-->
```C++
auto a = smartOwn<int>(50);                                                     // new
smartFillAsync(a.data(), 50, 5);                                                // old, with a pointer
smartArrayWrapper<int, smartDevice> w(a.data(), 50, scopeBorrowed);             // old, with a wrapper
```
**4. Remove what nobody needs any more:** `scopeLocal`, `destroy()`, `getErrorString`, block and thread numbers.

**5. Remove the old header.** The compiler shows what is left. Then the program can also run on the CPU, if it does not use other parts of CUDA.

## What has no new name

### A box of an array
`copySlice` copied any box. `slice` takes only whole rows or planes, so use a loop. The old and the new way:
<!-- code: gpu
const int w = 20, h = 10;
auto a = smartOwn<int>(w, h);
smartFor(i, w * h, a) { a[i] = (int)i; };
---
CHECK(wBox[0] == 45 && box.get(0) == 45 && box.get(3, 2) == 88);
for (int i = 0; i < 12; i++) CHECK(wBox[i] == box.get(i));
-->
```C++
// columns 5 to 8 of rows 2 to 4. before:
smartArrayWrapper<int, smartDevice> wA(a.data(), w, h, scopeBorrowed);
smartArrayWrapper<int, smartHost> wBox(smartArray<int, smartHost>(4, 3), 4, 3, scopeLocal);
wA.copySlice(wBox, 5, 4, 2, 3);

// after:
auto box = smartOwn<int>(4, 3);
smartFor2D(i, j, 4, 3, a, box) { box(i, j) = a(5 + i, 2 + j); };
```

### Walking through an array
`seek`, `adv`, `peek` and `++` moved a position inside of the wrapper. In v0.3 the position is your own variable. That is one more line, but every thread can have one.
<!-- code: gpu
std::vector<int> v(100);
for (int i = 0; i < 100; i++) v[i] = i * i;
---
CHECK(before == after && after == 23 * 23 + 24 * 24);
-->
```C++
// before:
smartArrayWrapper<int, smartHost> wNav(v.data(), 100, scopeBorrowed);
wNav.seek(20);
wNav.adv(3);
int before = wNav[wNav.pos()] + wNav.peek(1);

// after:
auto a = smartBorrow(v);
smartSize at = 20;
at += 3;
int after = a(at) + a(at + 1);
```

### Another view of the same data
<!-- code: gpu
auto a = smartOwn<int, smartHost>(1000);
for (int i = 0; i < 1000; i++) a(i) = i;
---
CHECK(before == 550 && after == 550);
-->
```C++
// before:
smartArrayWrapper<int, smartHost> wView(a.data(), 1000, scopeBorrowed);
wView.setViewDim(100, 10);
int before = wView.viewAt(50, 5);

// after:
auto view = smartBorrow<smartHost>(a.data(), 100, 10);
int after = view(50, 5);
```

### Random numbers
The generator of v0.2 still works, with new memory. Start it once in a program. For pictures and simple simulations, there is also [a recipe](2_recipes.md#use-random-numbers) without cuRAND, which also runs on the CPU.
<!-- code: gpu
---
NEAR(smartMeasure(a).mean, 0.5, 0.01);
CHECK(smartLowest(a) >= 0 && smartHighest(a) <= 1);
-->
```C++
auto a = smartOwn<float>(100000);
initDefaultRand();
smartRandu(a.data(), a.size());
```

### Memory inside of a kernel
`smartInlineArray` asked for memory while the kernel ran, which is slow. Use a small array of a fixed size, `float work[16];`, or one large array with a part for each thread: `a(i, smartX())`.

## What you get
Things that v0.2 did not have, each with a link:

* [Loops](3_reference.md#loops) on the GPU without a kernel, and [sums, sorting and scans](3_reference.md#algorithms).
* [Pipelines](3_reference.md#pipelines) of your own functions, and [windows](3_reference.md#looking-at-results) to look at the data while it changes.
* [A benchmark](3_reference.md#measuring) that also checks if the results are the same.
* The same program [on a CPU](1_cheat_sheet.md#a-program), without a GPU.
