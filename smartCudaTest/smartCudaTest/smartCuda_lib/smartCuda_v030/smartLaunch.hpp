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
 */

#pragma once

#include "smartMemory.hpp"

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

	template <typename Call, typename... P, typename... A>
	void launch(void (*kernel)(P...), const Call &call, smartShape shape, const A &...arguments)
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
			startKernel(kernel, call, shape, arguments...);
		}
	}
}

// runs a kernel on the GPU that holds its arrays, or on the current one if it has none.
// returns at once, like <<<>>>. errors in starting it are thrown here, errors while it runs by smartWait().
// on the CPU, it returns when the kernel is done
#ifdef SMART_CUDA
template <typename... P, typename... A>
void smartLaunch(void (*kernel)(P...), smartShape shape, const A &...arguments) { smartDetail::launch(kernel, 0, shape, arguments...); }
#else
#define smartLaunch(kernel, ...) smartDetail::launch(kernel, [&](const auto &...smartArguments) { kernel(smartArguments...); }, __VA_ARGS__)
#endif

SMART_END
