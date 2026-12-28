# How much time does Smart CUDA add?

The same work in plain CUDA, Thrust and Smart CUDA v0.3, in [speed.cu](speed.cu). December 2026, TITAN RTX, CUDA 12.0, `-O2`. Median of 41 rounds in which the versions take turns. A second run gave the same picture, and all versions gave the same results.

| Without index checks (`-DNDEBUG`) | Plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|
| Copy 64 MB from a `std::vector` to the GPU | 15.7 ms | | 15.7 ms |
| Copy 64 MB of pinned memory to the GPU | 11.1 ms | | 11.1 ms |
| Copy 4 KB from a `std::vector` to the GPU | 5.5 us | | 5.4 us |
| y = 0.5 x + 0.25 y, 16 million floats | 356 us | 365 us | 356 us |
| Heat step on 1024 x 1024 floats | 17.0 us | | 17.0 us |
| Start a kernel | 4.2 us | | 4.9 us |
| Allocate and free 64 MB of GPU memory | 0.92 ms, or 1.15 ms set to 0 | | 1.09 ms, always set to 0 |
| Pipeline of 4 heat steps, input on the GPU | 68 us | | 76 us |

* **Copies and kernels:** no measurable difference.
* **Starting a kernel:** 0.7 to 1 us more, for finding the GPU and checking for errors. This only matters for very short kernels.
* **Pipeline:** 8 to 9 us more for each run, for starting the kernels and timing the stages. It does not grow with the size of the data. Input on the GPU is borrowed. Input from the CPU has to be copied, as in plain CUDA.
* **Index checks**, which are on unless `NDEBUG` is defined, made the heat step 22% slower (20.7 us) and did not change y = 0.5 x + 0.25 y.

## Copy or borrow
A copy is a snapshot, a borrow is the live state. On the same GPU:

| Size | Copy | Borrow | Pipeline of 2 heat steps, copying its input | Borrowing it |
|---|---|---|---|---|
| 512 x 512 floats, 1 MB | 6.9 us | 0.05 us | 30 us | 20 us |
| 1024 x 1024, 4 MB | 15 us | 0.05 us | 54 us | 39 us |
| 2048 x 2048, 16 MB | 63 us | 0.05 us | 192 us | 130 us |
| 4096 x 4096, 64 MB | 244 us | 0.05 us | 736 us | 493 us |

A borrow takes the same time for any size, because no data moves. The longer the kernels of a pipeline take, the smaller the difference becomes.

Limits: one type of GPU, on a computer that was also running other work, and kernels that are limited by memory speed. Kernels that mostly calculate were not measured.
