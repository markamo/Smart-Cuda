# 6. Speed and mistakes

All times: TITAN RTX, CUDA 12.0, December 2026, on a computer that was also doing other work. Measure yours.

## Speed

### What costs how much
| | |
|---|---|
| Start a kernel | 5 us |
| Copy 4 KB to the GPU | 5 us |
| Copy 64 MB from a `std::vector` | 16 ms |
| Copy 64 MB from pinned memory | 11 ms |
| Make and free 64 MB of GPU memory | 1 ms |
| Borrow or `slice` | almost nothing |
| Copy 64 MB inside the GPU | 0.24 ms |
| `y = a * x + b * y` for 16 million numbers | 0.36 ms |

So for 64 MB, **copying to the GPU takes about 40 times as long as a simple calculation there.** Most slow programs copy too often. The [measurements](../benchmarks/speed/README.md) are in the repository.

### Is a GPU worth it?
| Loop | `smartFor` with vectors | with data on the GPU |
|---|---|---|
| 1000 elements, `a * 2 + 1` | 350 times **slower** | 26 times **slower** |
| 10 million elements, `a * 2 + 1` | 5 times **slower** | 52 times faster |
| 100 000 elements, a sum of 200 sines | 365 times faster | |

Yes, if there is much work for each element, or the data stays on the GPU. No, for a few thousand simple steps.

### Make it faster, in this order
1. **Compile for speed:** `-O2 -DNDEBUG`. Index checks made a simulation 22 % slower.
2. **Copy less.** Load once, compute many steps, read back once. To look at data, `window.show` needs no copy.
3. **Make memory once,** outside of the loop. Exchange arrays with `swap`.
4. **Read back less.** `get`, `smartSum` and `toVector` wait for the GPU. Do not call them in every step.
5. **Fewer, larger kernels.** Two loops over the same data can often be one.
6. **Go through memory in order:** `x` is the fastest direction. Threads next to each other should read places next to each other.
7. **Use `float`,** and write `0.5f`, not `0.5`: most GPUs for games and offices are much slower with `double`.
8. **Then use shared memory** and [blocks](2_recipes.md#working-in-blocks), in the one kernel that takes most of the time. It helps if many threads change the same elements (counting: 7 to 18 times faster), or read the same ones many times (a blur of 17 x 17: 1.8 times).

Find that kernel first, with `smartTimer`, `smartLabel` and NVIDIA Nsight, or by the times of a pipeline.

## Mistakes

### Reading what another thread writes
The most common one, and there is no error message. Results change a little from run to run.
<!-- code
const int n = 100;
auto a = smartOwn<float>(n), b = smartOwn<float>(n);
-->
```C++
smartFor(i, n, a) { if (i > 0) a[i] = (a[i] + a[i - 1]) / 2; };       // wrong: is a[i - 1] old or new?
smartFor(i, n, a, b) { b[i] = i > 0 ? (a[i] + a[i - 1]) / 2 : a[i]; }; // right
swap(a, b);
```
`smartForOn(smartOrderCheck, ...)` finds it.

### Forgetting to check the position
100 elements are started as 256 threads. Without the check, 156 of them write behind the array.
<!-- code
auto a = smartOwn<float>(100);
smartLaunch(right, a.size(), a);
---
CHECK(a.get(99) == 1);
-->
```C++
smartCompute right(smartView<float, smartWrite> a)
{
	const smartSize i = smartX();
	if (i >= a.size()) return; // this line
	a[i] = 1;
}
```
In `smartFor`, it is not needed for `i` and `j` themselves, but it is for `i + 1`.

### Reading too early in a block
What another thread writes to shared memory can be read in the next part, not in the same one.
<!-- code
auto a = smartOwn<int>(128), out = smartOwn<int>(128);
smartFor(i, 128, a) { a[i] = (int)i; };
smartLaunchBlocks(right, 128, 64, a, out);
---
CHECK(out.get(0) == 63 && out.get(1) == 0 && out.get(65) == 64);
-->
```C++
smartCompute right(smartView<int> a, smartView<int, smartWrite> out)
{
	smartShared int part[64];
	smartTogether { part[smartXlocal()] = a[smartX()]; };
	// wrong: reading part[(smartXlocal() + 63) % 64] above, after writing. has that thread written yet?
	smartTogether { out[smartX()] = part[(smartXlocal() + 63) % 64]; };
}
```
**The CPU version does not find this mistake.** It runs the threads one after the other, so the thread before has always written. Run it on the GPU too, and compare.

### Asking for the position outside of the parts
```
const int t = smartXlocal();                    // wrong: outside of the parts
smartTogether { part[t] = 1; };

smartTogether { part[smartXlocal()] = 1; };     // right
```
On the CPU, what is outside runs once for the whole block. It stops with "smartX() and smartXlocal() have to be inside the parts". With `NDEBUG`, it does not notice a position that was read before the first part. So test without `NDEBUG` first.

### Leaving a kernel in one of its parts
`return` only ends the part. The next part starts with all threads again, so it needs the check too:
```
smartTogether { if (smartX() >= a.size()) return; part[smartXlocal()] = a[smartX()]; };
smartTogether { if (smartX() >= a.size()) return; out[smartX()] = part[0]; };
```
In the first part, think about the threads that leave: their places in shared memory are not zero, but anything.

### Thinking that a kernel is done
<!-- code
smartCompute one(smartView<float, smartWrite> a) { if (smartX() < a.size()) a[smartX()] = 1; }
---
CHECK(first == 1);
-->
```C++
auto a = smartOwn<float, smartUnified>(100);
smartLaunch(one, a.size(), a);
smartWait();                   // without it, the next line may read the old value
float first = a(0);
```
`=`, `get`, `toVector` and `smartFor` with CPU arrays wait by themselves.

### Mixing up a copy and a borrow
<!-- code
auto now = smartOwn<float>(10);
---
CHECK(before.get(0) == 0 && live.get(0) == 5);
-->
```C++
auto before = now.copy();      // a snapshot: stays as it is
auto live = now.borrow();      // the live state: always the current values
smartFor(i, 10, now) { now[i] = 5; };
```

### Swapping while something is borrowed
A borrowed array keeps its address. After a `swap`, that address belongs to the other array.
<!-- code
auto now = smartOwn<float>(10), next = smartOwn<float>(10);
smartFor(i, 10, next) { next[i] = 1; };
---
CHECK(live.get(0) == 0 && now.get(0) == 1);
-->
```C++
auto live = now.borrow();
swap(now, next);               // live now shows the old state. borrow again
```

### Keeping a borrow for too long
<!-- code
---
CHECK(kept.get(0) == 0);
-->
```C++
smartMemory<float> kept;
{
	auto a = smartOwn<float>(10);
	kept = a;                  // right: a copy
	// auto part = a.slice(0, 5) must not be used after the closing brace
}
```

### Copying arrays of different sizes
<!-- code: throws=cannot copy
-->
```C++
auto a = smartOwn<float>(100);
a = smartOwn<float>(200);      // throws. write: auto b = smartOwn<float>(200); swap(a, b);
```

### Adding many numbers into a `float`
A `float` has about 7 digits. One million times 0.1 is then not 100 000.
<!-- code
---
CHECK(fabs(slow - 100000) > 100 && fabs(sum - 100000) < 0.01);
-->
```C++
auto a = smartOwn<float>(1000000);
smartFor(i, a.size(), a) { a[i] = 0.1f; };
double sum = smartSum(a);                    // right: adds as a double
float slow = 0;
for (float v : a.toVector()) slow += v;      // 100958
```

### Reading messages
| Message | Meaning |
|---|---|
| `cannot copy 5 elements into 4` | the sizes in `=` differ. Use `slice` for a part, or `swap` for a new array |
| `this is a normal CPU pointer` | `smartBorrow<smartHost>(pointer, n)` |
| `the arrays of this kernel are on different GPUs` | copy one of them with `=` |
| `an argument does not match the kernel` | the compiler: a wrong element type, or CPU memory. Copy it to the GPU first |
| `index outside the array` | from a kernel, without `NDEBUG`. The line before it has the block and the thread |
| `out of memory` | other programs use the GPU too: see `nvidia-smi`. Or work [in parts](2_recipes.md#work-with-more-data-than-fits-on-the-gpu) |
| `the steps of this loop depend on each other` | from `smartOrderCheck`: use `smartInOrder`, `smartGroups` or `smartWave` |
| `bytes of device memory kept at ... were never cleaned` | memory from `smartKeep` without `clean()` |
| `no instance of overloaded function "atomicAdd"` | `atomicAdd` for a `double` needs `-arch=sm_60` or later |
| `The enclosing parent function ... must allow its address to be taken` | the `smartFor` is in a constructor or a private function. Move it to a public one |

### Before you trust a result
1. Compare it with a slow and simple version on the CPU.
2. Test a case with a known answer: one wave, one body, a constant.
3. Look for what must stay the same, such as energy, mass or a sum.
4. Halve the step. The result should hardly change.
5. Look at a picture. The eye finds stripes, edges and noise that a mean does not show.
