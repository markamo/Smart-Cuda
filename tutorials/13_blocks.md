# 13. Threads that work together

Until now, every thread worked alone. Sometimes it is much faster if some of them share their work. This lesson is about blocks, shared memory, and waiting for each other. You need lessons 1 to 3.

The program is [13_blocks.cu](13_blocks.cu). Run it with `./build/tutorialBlocks`, or `./build/tutorialBlocksCpu` without a GPU.

## Blocks
A GPU starts its threads in groups, called blocks. `smartLaunch` chooses their size. With `smartLaunchBlocks`, you do:
```C++
smartLaunchBlocks(whoAmI, 20, 8, places);   // 20 elements, in blocks of 8 threads
```
```
smartX()        0  1  2  3  4  5  6  7 |  8  9 10 11 12 13 14 15 | 16 17 18 19 20 21 22 23
smartXlocal()   0  1  2  3  4  5  6  7 |  0  1  2  3  4  5  6  7 |  0  1  2  3  4  5  6  7
smartXblock()   0                      |  1                      |  2
```
* `smartXglobal()` is the same as `smartX()`. `smartXblockSize()` is 8 here. All of them also exist with Y and Z.
* There are only whole blocks. Here 24 threads run for 20 elements, so you still have to check the position.
* A block has at most 1024 threads.

## Shared memory
`smartShared int part[8];` in a kernel is one small array for each block. All threads of the block can read and write it, and it is much faster than the memory of the GPU. It has a constant size, it is not zeroed, and it is gone when the block is done.

## Waiting for each other
Now the threads have a new problem. Thread 0 wants to read what thread 5 writes. Has thread 5 already written it? You do not know.

So the kernel is cut into parts. **All threads of the block finish a part before any of them starts the next one:**
```C++
smartShared int part[8];

smartTogether { part[smartXlocal()] = a[smartX()]; };           // everyone writes
smartTogether { int next = part[(smartXlocal() + 1) % 8]; };    // now everyone can read
```
```
thread 0  write ──┐     ┌── read
thread 1  write ──┤     ├── read
thread 2  write ──┤wait ├── read
   ...            │     │
thread 7  write ──┘     └── read
```
The parts need no names or numbers. They follow each other as they are written. In CUDA, the place where the threads wait is called a **barrier**, `__syncthreads()`. Here it is the end of a part, so you cannot forget it.

`blockSum` in the program adds up 8 numbers like this. In each round, half of the threads add the number of another thread to their own:
```
part   1  2  3  4  5  6  7  8
       6  8 10 12                 1+5  2+6  3+7  4+8
      16 20                       6+10  8+12
      36                          16+20
```
A loop around a part is fine, if all threads of the block do the same number of rounds.

## Taking a value to the next part
A variable from inside a part is gone when the part ends. For a value that a thread needs again later, use `smartCarry`:
```C++
smartCarry<int> mine;                                 // one for each thread. before the parts

smartTogether { mine = a[smartX()]; };
smartTogether { atomicAdd(&sum[0], mine); };
smartTogether { out[smartX()] = mine * smartXblockSize() > sum[0] ? 1 : 0; };
```

| | Who has it? | How long? |
|---|---|---|
| a variable inside a part | one thread | until the end of the part |
| `smartCarry<int> v;` | one thread | until the end of the kernel |
| `smartShared int v[8];` | all threads of the block | until the end of the kernel |
| a `smartView` | all threads | as long as the array |

Other variables from outside can be read in a part, but not changed. The compiler says so.

## Four rules
1. **`smartX()` and `smartXlocal()` go inside the parts.** On the CPU, what is outside runs once for the whole block.
2. **What another thread writes, you read in the next part,** not in the same one.
3. **`return` only ends the part,** for this thread. The next part starts with all threads again, so check the position there too.
4. **Every thread comes to every part.** Put conditions inside: `smartTogether { if (...) ... };`

## Is it worth it?
The program counts how often each of 256 values occurs. Without blocks, millions of threads want to change the same 256 numbers, and wait for each other. With blocks, each block counts for itself, and adds its counts to the result once. On a TITAN RTX, [examples/blocks.cu](../examples/blocks.cu) does this 7 times faster, or 18 times if most values are the same.

Use blocks when
* many threads change the same few elements, or
* neighbours read the same elements many times, like in a large blur.

For everything else, `smartLaunch` and `smartFor` are simpler, and as fast.

## On the CPU
A CPU has no blocks. Smart CUDA runs each block on one core, and each part as a loop over its threads. So nobody has to wait, and the shared memory fits into the cache of the core. Counting is 13 to 70 times faster this way on a CPU with 24 threads.

**The CPU cannot find every mistake.** Its threads run one after the other, so reading in the same part what thread 0 has written can work there by luck, and fail on the GPU. Test on both.

## Coming from CUDA?
`smartBarrier()` is `__syncthreads()`, for kernels that you do not want to change. On the CPU it is slow, and needs Linux. How to change such a kernel into parts is in the [blackbook](../blackbook/2_recipes.md#change-a-cuda-kernel-with-__syncthreads-into-parts).

## Try it
1. In `blockSum`, put the first two parts together into one. Is the sum still right on the GPU? And on the CPU?
2. Write `int mine = 0;` instead of `smartCarry<int> mine;`. What does the compiler say?
3. Find the largest number of each block instead of the sum.
4. Change `each` to 1 and to 1024. When is counting in blocks fastest?

Back to [all lessons](README.md)
