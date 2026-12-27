/*
 *  SMART CUDA 0.3.0: running on the CPU, without CUDA. Included by smartTarget.hpp
 *
 *      g++ -std=c++17 -O3 -march=native -fopenmp -x c++ program.cu
 *
 *  Kernels run on all cores with OpenMP, or on one without it. "Device" memory is normal memory, but
 *  the rules are the same as on a GPU, so a program that works here is ready to be compiled by nvcc.
 *  threadIdx, <<<>>> and shared memory only exist on the GPU: put them inside #ifdef SMART_CUDA.
 */

#pragma once

#include <math.h>
#include <atomic>

#define SMART_CPU 1

#define smartCompute void    // starts a kernel: smartCompute add(smartView<float> a) { ... }
#define smartAnywhere        // starts a function that kernels and normal code can call

// so that kernels written with these words compile too
#ifndef __global__
#define __global__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

SMART_BEGIN

// the small vectors of CUDA
#ifndef __VECTOR_TYPES_H__
struct uchar4 { unsigned char x, y, z, w; };
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int3 { int x, y, z; };
struct int4 { int x, y, z, w; };
inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { return uchar4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float3 make_float3(float x, float y, float z) { return float3{x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline int2 make_int2(int x, int y) { return int2{x, y}; }
inline int3 make_int3(int x, int y, int z) { return int3{x, y, z}; }
inline int4 make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }
#endif

namespace smartDetail
{
	struct Position { smartSize x, y, z; };
	inline Position &position() { static thread_local Position p; return p; }

	template <typename T> struct Same { typedef T type; };
	template <typename T, typename F> T atomicChange(T *p, const F &change)
	{
		static_assert(sizeof(std::atomic<T>) == sizeof(T), "Smart CUDA: atomics need elements of 4 or 8 bytes");
		std::atomic<T> &a = *reinterpret_cast<std::atomic<T> *>(p);
		T old = a.load(std::memory_order_relaxed);
		while (!a.compare_exchange_weak(old, change(old), std::memory_order_relaxed)) {}
		return old;
	}
}

// the position of this run of the kernel
inline smartSize smartX() { return smartDetail::position().x; }
inline smartSize smartY() { return smartDetail::position().y; }
inline smartSize smartZ() { return smartDetail::position().z; }

// atomics, as in CUDA. they return the old value
template <typename T> T atomicAdd(T *p, typename smartDetail::Same<T>::type v) { return smartDetail::atomicChange(p, [&](T old) { return (T)(old + v); }); }
template <typename T> T atomicSub(T *p, typename smartDetail::Same<T>::type v) { return smartDetail::atomicChange(p, [&](T old) { return (T)(old - v); }); }
template <typename T> T atomicMin(T *p, typename smartDetail::Same<T>::type v) { return smartDetail::atomicChange(p, [&](T old) { return v < old ? v : old; }); }
template <typename T> T atomicMax(T *p, typename smartDetail::Same<T>::type v) { return smartDetail::atomicChange(p, [&](T old) { return old < v ? v : old; }); }
template <typename T> T atomicExch(T *p, typename smartDetail::Same<T>::type v) { return smartDetail::atomicChange(p, [&](T) { return v; }); }
template <typename T> T atomicCAS(T *p, typename smartDetail::Same<T>::type compare, typename smartDetail::Same<T>::type v)
{
	return smartDetail::atomicChange(p, [&](T old) { return old == compare ? v : old; });
}

namespace smartDetail
{
	// devices: the CPU is device 0, and there are no others
	inline int countDevices() { return 1; }
	inline int currentDevice() { return 0; }
	inline void useDevice(int device) { if (device != 0) smartFail("selecting device %d of 1 failed: this program was compiled for the CPU", device); }
	inline void returnToDevice(int) noexcept {}
	inline void checkStarted(const char *) {} // kernels are done when smartLaunch returns
	inline void waitForDevice() {}

	inline const char *release(void *ptr, int) noexcept { free(ptr); return NULL; }
	inline void *allocate(size_t bytes, int location)
	{
		void *ptr = calloc(bytes, 1);
		if (ptr == NULL) smartFail("allocating %zu bytes of %s memory failed: out of memory", bytes, name(location));
		return ptr;
	}
	inline void copyBytes(void *to, const void *from, size_t bytes) { memcpy(to, from, bytes); }
	inline PointerKind kindOf(const void *, int &device) { device = 0; return otherPointer; }

	// call runs the kernel. unlike a pointer to the kernel, the compiler can see through it, which is up to twice as fast
	template <typename... P, typename Call>
	void runRange(const Call &call, smartShape shape, smartSize from, smartSize to, const P &...arguments)
	{
		Position &at = position();
		smartSize x = from % shape.x, y = from / shape.x % shape.y, z = from / shape.x / shape.y;
		while (from < to)
		{
			smartSize end = to - from < shape.x - x ? x + to - from : shape.x;
			at.y = y; at.z = z;
			for (smartSize i = x; i < end; i++) { at.x = i; call(arguments...); }
			from += end - x;
			x = 0;
			if (++y == shape.y) { y = 0; z++; }
		}
	}
	template <typename Call, typename... P, typename... A>
	void startKernel(void (*)(P...), const Call &call, smartShape shape, const A &...arguments)
	{
		const smartSize total = shape.x * shape.y * shape.z;
#ifdef _OPENMP
		// a few parts for each core, so that one with little work can take over from others
		const smartSize wanted = (smartSize)omp_get_max_threads() * 8, parts = total < wanted ? total : wanted;
		#pragma omp parallel for schedule(dynamic, 1) if (total > 1)
		for (smartSize part = 0; part < parts; part++)
			runRange<P...>(call, shape, partStart(total, part, parts), partStart(total, part + 1, parts), arguments...);
#else
		runRange<P...>(call, shape, 0, total, arguments...);
#endif
	}

	class Mark
	{
		double time = 0;
	public:
		void record() { time = seconds(); }
		static float milliseconds(const Mark &first, const Mark &last) { return (float)((last.time - first.time) * 1000); }
	};

	inline void beginLabel(const char *) {}
	inline void endLabel() {}

	inline void describeDevice(char *text, size_t size)
	{
		char line[200];
		findLine("/proc/cpuinfo", "model name", line, sizeof(line));
		const char *name = strchr(line, ':');
#ifdef _OPENMP
		const int threads = omp_get_max_threads();
#else
		const int threads = 1;
#endif
		snprintf(text, size, "%s, %d thread%s", name != NULL ? name + 2 : "CPU", threads, threads == 1 ? "" : "s");
	}
	inline void describeSoftware(char *text, size_t size)
	{
#if defined(__clang__) || !defined(__GNUC__)
		snprintf(text, size, "CPU version");
#else
		snprintf(text, size, "CPU version, GCC %d.%d", __GNUC__, __GNUC_MINOR__);
#endif
	}
}

SMART_END
