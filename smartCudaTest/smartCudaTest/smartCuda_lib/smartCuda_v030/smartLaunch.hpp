/*
 *  SMART CUDA 0.3.0: starting kernels without choosing blocks and threads
 *
 *      smartCompute add(smartView<float> a, smartView<float, smartWrite> b)
 *      {
 *          smartSize i = smartX();
 *          if (i < b.size()) b[i] += a[i];
 *      }
 *      smartLaunch(add, n, a, b);            // once for each i below n
 *      smartLaunch(spread, {nx, ny}, a, b);  // once for each smartX() below nx and smartY() below ny
 *
 *  There can be a few more threads than elements, so a kernel must check its position, as above.
 *
 *  smartLaunchBlocks also chooses the threads that work together in a block. They can share memory and wait for each other:
 *
 *      smartCompute blockSum(smartView<int> a, smartView<int, smartWrite> sums)
 *      {
 *          smartShared int part[256];                      // one for each block
 *          smartTogether { part[smartXlocal()] = smartX() < a.size() ? a[smartX()] : 0; };
 *          smartTogether                                   // starts when all of them have written
 *          {
 *              if (smartXlocal() > 0) return;
 *              int sum = 0;
 *              for (int t = 0; t < 256; t++) sum += part[t];
 *              sums[smartXblock()] = sum;
 *          };
 *      }
 *      smartLaunchBlocks(blockSum, a.size(), 256, a, sums);
 */

#pragma once

#include "smartMemory.hpp"
#include "smartTexture.hpp"

SMART_BEGIN

namespace smartDetail
{
	// the GPU that holds the arguments, or -1 if none of them is GPU memory
	template <typename A> void findDevice(int &, const A &) {}
	template <typename T> void findDevice(int &device, const smartMemory<T, smartDevice> &memory)
	{
		if (memory.data() == NULL) return;
		if (device >= 0 && device != memory.device())
			smartFail("the arrays of this kernel are on different GPUs (%d and %d). copy them to one GPU with =", device, memory.device());
		device = memory.device();
	}

	template <typename T> void findDevice(int &device, const smartTexture<T> &texture)
	{
		if (device >= 0 && device != texture.device()) smartFail("a texture and an array of this kernel are on different GPUs (%d and %d)", device, texture.device());
		device = texture.device();
	}

	// checks everything, then start(arguments...) starts the kernel on the current GPU
	template <typename Start, typename... P, typename... A>
	void launchWith(void (*)(P...), const Start &start, smartShape shape, const A &...arguments)
	{
		static_assert(sizeof...(P) == sizeof...(A), "Smart CUDA: the number of arguments does not match the kernel");
		if constexpr (sizeof...(P) == sizeof...(A))
		{
			static_assert((std::is_convertible<const A &, P>::value && ...),
				"Smart CUDA: an argument does not match the kernel. check the element type, that CPU memory is copied to the GPU first, and that read-only memory is not given to a smartView with smartWrite");
			if (shape.x < 0 || shape.y < 0 || shape.z < 0) throw smartError("sizes cannot be negative");
			if (shape.x == 0 || shape.y == 0 || shape.z == 0) return;

			int device = -1;
			(findDevice(device, arguments), ...);
			smartOnDevice on(device >= 0 ? device : smartCurrentDevice());
			start(arguments...);
		}
	}
	template <typename Call, typename... P, typename... A>
	void launch(void (*kernel)(P...), const Call &call, smartShape shape, const A &...arguments)
	{
		launchWith(kernel, [&](const auto &...a) { startKernel(kernel, call, shape, a...); }, shape, arguments...);
	}
	template <typename Call, typename... P, typename... A>
	void launchBlocks(void (*kernel)(P...), const Call &call, smartShape shape, smartShape block, const A &...arguments)
	{
		if (block.x < 1 || block.y < 1 || block.z < 1 || block.x > 1024 || block.y > 1024 || block.z > 64 || block.x * block.y * block.z > 1024)
			smartFail("a block can have 1 to 1024 threads, and at most 64 in z. this one has %lld x %lld x %lld", block.x, block.y, block.z);
		launchWith(kernel, [&](const auto &...a) { startBlocks(kernel, call, shape, block, a...); }, shape, arguments...);
	}
}

// runs a kernel on the GPU that holds its arrays, or on the current one if it has none.
// returns at once, like <<<>>>. errors in starting it are thrown here, errors while it runs by smartWait().
// on the CPU, it returns when the kernel is done
#ifdef SMART_CUDA
template <typename... P, typename... A>
void smartLaunch(void (*kernel)(P...), smartShape shape, const A &...arguments) { smartDetail::launch(kernel, 0, shape, arguments...); }
// the same, with blocks of this many threads: 256, {16, 16} or {8, 8, 4}. there are only whole blocks, so there can be more threads than asked for
template <typename... P, typename... A>
void smartLaunchBlocks(void (*kernel)(P...), smartShape shape, smartShape block, const A &...arguments) { smartDetail::launchBlocks(kernel, 0, shape, block, arguments...); }
#else
#define smartLaunchBlocks(kernel, ...) smartDetail::launchBlocks(kernel, [&](const auto &...smartArguments) { kernel(smartArguments...); }, __VA_ARGS__)
#define smartLaunch(kernel, ...) smartDetail::launch(kernel, [&](const auto &...smartArguments) { kernel(smartArguments...); }, __VA_ARGS__)
#endif

SMART_END
