# 2. Kernels and loops

A kernel is a function that runs many times at once, one time for each element. `smartX()` tells it which element it is for.

The program is [2_kernels.cu](2_kernels.cu). Run it with `./build/tutorialKernels`.

## Loop or kernel?
* **`smartFor`** for simple work. It looks like a normal loop, but you name the arrays it uses, and it ends with `};`.
* **`smartCompute` and `smartLaunch`** when the code is longer, or used more than once. It needs the check for threads that are too many. `smartFor` does that for you.

Both run on the GPU that has the arrays.

## The two rules
1. **Do not read your neighbours from the array you write to.** All steps run at the same time, so you do not know if you get the old or the new value. Write to a second array, then `swap`.
2. **Keep the data on the GPU between steps.** A loop with a `std::vector` works, but copies it both ways every time.

`smartForOn(smartOrderCheck, ...)` runs a loop on the CPU and tells you if it breaks rule 1.

## Try it
1. Change `smooth` to write to `a` itself: `smartLaunch(smooth, n, a, a)`. Is the sum still the same every time?
2. Compile it for the CPU, or run `./build/tutorialKernelsCpu`. The code does not change.

Next: [measuring and checking](3_speed.md)
