# 3. Measuring and checking

The program is [3_speed.cu](3_speed.cu). Run it with `./build/tutorialSpeed`.

A GPU works in the background: `smartLaunch` returns before the kernel is done. A normal clock then measures almost nothing. `smartTimer` and `smartBenchmark` wait for the GPU.

## Three rules
1. **Compare the results too.** `bench.check(smartBorrow(before), after, 1e-4)` compares them, with the largest difference you allow. A CPU and a GPU round a little differently, so they are rarely exactly the same.
2. **Count the copies.** The time that matters is often the one with the copies.
3. **Build for speed.** Use `cmake -DCMAKE_BUILD_TYPE=Release`, or `-O2 -DNDEBUG`. The report says so if the index checks are still on.

The first run is often slower, so a benchmark runs several rounds and shows the median and the range.

## Try it
1. Change 200 to 2 in `work`. When is the GPU with both copies no longer faster?

Next: [a live window](4_window.md)
