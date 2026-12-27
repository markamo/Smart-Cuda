/*
 *  SMART CUDA 0.3.0: starting kernels without choosing blocks and threads
 *
 *      __global__ void add(smartView<const float> a, smartView<float> b)
 *      {
 *          smartSize i = smartX();
 *          if (i < b.size()) b[i] += a[i];
 *      }
 *      smartLaunch(add, n, a, b);            // once for each i below n
 *      smartLaunch(spread, {nx, ny}, a, b);  // once for each smartX() below nx and smartY() below ny
 *
 *  There can be a few more threads than elements, so a kernel must check its position, as above.
 */

#pragma once

#include "smartMemory.hpp"

// the position of this thread in the whole launch, for use in kernels
__device__ inline smartSize smartX() { return threadIdx.x + (smartSize)blockIdx.x * blockDim.x; }
__device__ inline smartSize smartY() { return threadIdx.y + (smartSize)blockIdx.y * blockDim.y; }
__device__ inline smartSize smartZ() { return threadIdx.z + (smartSize)blockIdx.z * blockDim.z; }

namespace smartDetail
{
	// the GPU that holds the arguments, or -1 if none of them is GPU memory
	template <typename A> void findDevice(int &, const A &) {}
	template <typename T> void findDevice(int &device, const smartMemory<T, smartDevice> &memory)
	{
		if (memory.data() == NULL) return;
		if (device >= 0 && device != memory.device())
			throw smartError("the arrays of this kernel are on different GPUs (" + std::to_string(device) + " and " + std::to_string(memory.device()) + "). copy them to one GPU with =");
		device = memory.device();
	}

	inline unsigned int blocksFor(smartSize size, unsigned int threads, smartSize limit)
	{
		smartSize blocks = (size + threads - 1) / threads;
		if (blocks > limit) throw smartError("cannot start a kernel this large in one direction: " + std::to_string(size));
		return (unsigned int)blocks;
	}
}

// runs a kernel on the GPU that holds its arrays, or on the current one if it has none.
// returns at once, like <<<>>>. errors in starting it are thrown here, errors while it runs by smartWait()
template <typename... P, typename... A>
void smartLaunch(void (*kernel)(P...), smartShape shape, const A &...arguments)
{
	static_assert(sizeof...(P) == sizeof...(A), "Smart CUDA: the number of arguments does not match the kernel");
	if constexpr (sizeof...(P) == sizeof...(A))
	{
		static_assert((std::is_convertible<const A &, P>::value && ...),
			"Smart CUDA: an argument does not match the kernel. check the element type, and that CPU memory is copied to the GPU first");
		if (shape.x < 0 || shape.y < 0 || shape.z < 0) throw smartError("sizes cannot be negative");
		if (shape.x == 0 || shape.y == 0 || shape.z == 0) return;

		int device = -1;
		(smartDetail::findDevice(device, arguments), ...);
		smartOnDevice on(device >= 0 ? device : smartCurrentDevice());

		dim3 threads = shape.z > 1 ? dim3(8, 8, 4) : shape.y > 1 ? dim3(16, 16) : dim3(256);
		dim3 blocks(smartDetail::blocksFor(shape.x, threads.x, 2147483647),
			smartDetail::blocksFor(shape.y, threads.y, 65535), smartDetail::blocksFor(shape.z, threads.z, 65535));
		kernel<<<blocks, threads>>>(arguments...);
		smartCheck(cudaGetLastError(), "starting the kernel");
	}
}
