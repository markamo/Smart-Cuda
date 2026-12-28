/*
 *  SMART CUDA 0.3.0: running on NVIDIA GPUs. Included by smartTarget.hpp
 */

#pragma once

#include <cuda_runtime.h>
#include <vector>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define SMART_LABELS
#endif

#define SMART_CUDA 1

#define smartCompute __global__ void          // starts a kernel: smartCompute add(smartView<float, smartWrite> a) { ... }
#define smartAnywhere __host__ __device__    // starts a function that kernels and normal code can call

// throws if a CUDA call failed. the description is written like printf
inline void smartCheck(cudaError_t status, const char *format, ...)
{
	if (status == cudaSuccess) return;
	cudaGetLastError(); // reported here, so it must not show up again in a later, unrelated call
	char doing[300];
	va_list values;
	va_start(values, format);
	vsnprintf(doing, sizeof(doing), format, values);
	va_end(values);
	smartFail("%s failed: %s", doing, cudaGetErrorString(status));
}

// the position of this thread in the whole launch, for use in kernels
__device__ inline smartSize smartX() { return threadIdx.x + (smartSize)blockIdx.x * blockDim.x; }
__device__ inline smartSize smartY() { return threadIdx.y + (smartSize)blockIdx.y * blockDim.y; }
__device__ inline smartSize smartZ() { return threadIdx.z + (smartSize)blockIdx.z * blockDim.z; }

namespace smartDetail
{
	////////////////////////////////////////////////////////////////////////////
	// devices

	inline int countDevices()
	{
		int count = 0;
		return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
	}
	inline int currentDevice()
	{
		int device = 0;
		smartCheck(cudaGetDevice(&device), "reading the current device");
		return device;
	}
	inline void useDevice(int device) { smartCheck(cudaSetDevice(device), "selecting device %d of %d", device, countDevices()); }
	inline void returnToDevice(int device) noexcept { cudaSetDevice(device); }

	// throws if the work started since the last check could not start
	inline void checkStarted(const char *doing) { smartCheck(cudaGetLastError(), "%s", doing); }
	inline void waitForDevice()
	{
		smartCheck(cudaDeviceSynchronize(), "work on the GPU");
		checkStarted("starting work on the GPU");
	}

	////////////////////////////////////////////////////////////////////////////
	// memory

	// returns NULL, or why it failed
	inline const char *release(void *ptr, int location) noexcept
	{
		if (location == smartHost) { free(ptr); return NULL; }
		cudaError_t status = location == smartPinnedHost ? cudaFreeHost(ptr) : cudaFree(ptr);
		return status == cudaSuccess ? NULL : cudaGetErrorString(status);
	}

	// zeroed memory
	inline void *allocate(size_t bytes, int location)
	{
		void *ptr = NULL;
		cudaError_t status = cudaSuccess;
		if (location == smartDevice) status = cudaMalloc(&ptr, bytes);
		else if (location == smartPinnedHost) status = cudaMallocHost(&ptr, bytes);
		else if (location == smartUnified) status = cudaMallocManaged(&ptr, bytes);
		else ptr = calloc(bytes, 1);

		if (status == cudaSuccess && ptr == NULL) status = cudaErrorMemoryAllocation;
		smartCheck(status, "allocating %zu bytes of %s memory", bytes, name(location));

		if (location == smartPinnedHost) memset(ptr, 0, bytes);
		if ((location == smartDevice || location == smartUnified) && (status = cudaMemset(ptr, 0, bytes)) != cudaSuccess)
		{
			cudaFree(ptr);
			smartCheck(status, "clearing new memory");
		}
		return ptr;
	}

	// between any two places
	inline void copyBytes(void *to, const void *from, size_t bytes) { smartCheck(cudaMemcpy(to, from, bytes, cudaMemcpyDefault), "copying data"); }

	// where a pointer comes from, and its device
	inline PointerKind kindOf(const void *ptr, int &device)
	{
		cudaPointerAttributes info;
		if (cudaPointerGetAttributes(&info, ptr) != cudaSuccess) { cudaGetLastError(); return otherPointer; }
		device = info.device;
		return info.type == cudaMemoryTypeUnregistered ? cpuPointer : info.type == cudaMemoryTypeDevice ? gpuPointer : otherPointer;
	}

	////////////////////////////////////////////////////////////////////////////
	// kernels

	inline unsigned int blocksFor(smartSize size, unsigned int threads, smartSize limit)
	{
		smartSize blocks = (size + threads - 1) / threads;
		if (blocks > limit) smartFail("cannot start a kernel this large in one direction: %lld", size);
		return (unsigned int)blocks;
	}
	template <typename Call, typename... P, typename... A>
	void startKernel(void (*kernel)(P...), const Call &, smartShape shape, const A &...arguments)
	{
		dim3 threads = shape.z > 1 ? dim3(8, 8, 4) : shape.y > 1 ? dim3(16, 16) : dim3(256);
		dim3 blocks(blocksFor(shape.x, threads.x, 2147483647), blocksFor(shape.y, threads.y, 65535), blocksFor(shape.z, threads.z, 65535));
		kernel<<<blocks, threads>>>(arguments...);
		checkStarted("starting the kernel");
	}

	// a moment in the work of the current device
	class Mark
	{
		cudaEvent_t event = NULL;
	public:
		Mark() { smartCheck(cudaEventCreate(&event), "preparing the timing"); }
		~Mark() { if (event != NULL) cudaEventDestroy(event); }
		Mark(Mark &&other) noexcept : event(other.event) { other.event = NULL; }
		Mark(const Mark &) = delete;
		Mark &operator=(const Mark &) = delete;

		void record() { cudaEventRecord(event); }
		// later work on the current GPU starts after this mark, which can be on another GPU. the CPU does not wait
		void hold(cudaStream_t stream = NULL) const { smartCheck(cudaStreamWaitEvent(stream, event, 0), "waiting for another GPU"); }
		void record(cudaStream_t stream) { smartCheck(cudaEventRecord(event, stream), "marking a copy"); }
		// waits for the later one
		static float milliseconds(const Mark &first, const Mark &last)
		{
			float result = 0;
			smartCheck(cudaEventSynchronize(last.event), "work on the GPU");
			smartCheck(cudaEventElapsedTime(&result, first.event, last.event), "measuring the time");
			return result;
		}
	};

	// from another GPU to the current one, after "ready" on the other GPU and after the work so far on this one.
	// "arrived" marks the end. on the default stream, the copy would wait for everything on both GPUs,
	// so that they could not work at the same time. the copies have a stream of their own, which only waits for marks
	inline void copyFromDevice(void *to, const void *from, int device, size_t bytes, const Mark &ready, Mark &arrived)
	{
		static thread_local std::vector<cudaStream_t> streams; // one for each GPU, kept until the program ends
		const int here = currentDevice();
		if ((int)streams.size() <= here) streams.resize(here + 1, NULL);
		if (streams[here] == NULL) smartCheck(cudaStreamCreateWithFlags(&streams[here], cudaStreamNonBlocking), "preparing copies to GPU %d", here);
		arrived.record();              // earlier kernels here may still read the old copy
		arrived.hold(streams[here]);
		ready.hold(streams[here]);
		smartCheck(cudaMemcpyPeerAsync(to, here, from, device, bytes, streams[here]), "copying data from GPU %d", device);
		arrived.record(streams[here]);
		arrived.hold();                // later kernels here wait for the copy
	}

	// names in the NVIDIA profilers
	inline void beginLabel(const char *name)
	{
#ifdef SMART_LABELS
		nvtxRangePushA(name);
#else
		(void)name;
#endif
	}
	inline void endLabel()
	{
#ifdef SMART_LABELS
		nvtxRangePop();
#endif
	}

	inline void describeDevice(char *text, size_t size)
	{
		cudaDeviceProp info;
		smartCheck(cudaGetDeviceProperties(&info, currentDevice()), "reading the name of the GPU");
		snprintf(text, size, "%s", info.name);
	}
	inline void describeSoftware(char *text, size_t size)
	{
		char driver[64];
		findLine("/sys/module/nvidia/version", "", driver, sizeof(driver));
		snprintf(text, size, "CUDA %d.%d%s%s", CUDART_VERSION / 1000, CUDART_VERSION / 10 % 100, driver[0] ? ", driver " : "", driver);
	}
}
