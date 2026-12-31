/*
 *  SMART CUDA 0.3.5: running on NVIDIA GPUs. Included by smartTarget.hpp
 */

#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <vector>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define SMART_LABELS
#endif

#define SMART_CUDA 1

#define smartCompute __global__ void          // starts a kernel: smartCompute add(smartView<float, smartWrite> a) { ... }
#define smartAnywhere __host__ __device__    // starts a function that kernels and normal code can call
#define smartShared __shared__               // memory that the threads of a block share, in a kernel: smartShared float part[256];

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

// for kernels that are started with smartLaunchBlocks: the position in the whole launch (the same as smartX()),
// the position in the block, which block it is, and how many threads a block has
__device__ inline smartSize smartXglobal() { return smartX(); }
__device__ inline smartSize smartYglobal() { return smartY(); }
__device__ inline smartSize smartZglobal() { return smartZ(); }
__device__ inline int smartXlocal() { return (int)threadIdx.x; }
__device__ inline int smartYlocal() { return (int)threadIdx.y; }
__device__ inline int smartZlocal() { return (int)threadIdx.z; }
__device__ inline smartSize smartXblock() { return blockIdx.x; }
__device__ inline smartSize smartYblock() { return blockIdx.y; }
__device__ inline smartSize smartZblock() { return blockIdx.z; }
__device__ inline int smartXblockSize() { return (int)blockDim.x; }
__device__ inline int smartYblockSize() { return (int)blockDim.y; }
__device__ inline int smartZblockSize() { return (int)blockDim.z; }
__device__ inline void smartBarrier() { __syncthreads(); } // waits until all threads of the block are here

// a part of a kernel that all threads of the block finish before the next part starts: smartTogether { ... };
#define smartTogether smartDetail::Together() * [=]()
namespace smartDetail
{
	struct Together { template <typename F> __device__ void operator*(const F &part) const { part(); __syncthreads(); } };
}

// a variable that each thread keeps from one part to the next: smartCarry<float> sum;
template <typename T> class smartCarry
{
	T value;
	T *p; // the parts have copies of this object, which must find the same value
public:
	__device__ smartCarry() : p(&value) {}
	__device__ smartCarry(const smartCarry &other) : p(other.p) {}
	__device__ operator T &() const { return *p; }
	__device__ T &operator()() const { return *p; } // where a T is needed by name: sum()
	__device__ T *operator->() const { return &*p; }
	__device__ T &operator=(const T &v) const { return *p = v; }
	__device__ T &operator=(const smartCarry &other) const { return *p = other(); }
	template <typename U> __device__ T &operator+=(const U &v) const { return *p += v; }
	template <typename U> __device__ T &operator-=(const U &v) const { return *p -= v; }
	template <typename U> __device__ T &operator*=(const U &v) const { return *p *= v; }
	template <typename U> __device__ T &operator/=(const U &v) const { return *p /= v; }
	__device__ T &operator++() const { return ++*p; }
	__device__ T &operator--() const { return --*p; }
};

namespace smartDetail
{
	////////////////////////////////////////////////////////////////////////////
	// devices

	inline int countDevices()
	{
		int count = 0;
		return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
	}
	// one bit for each GPU that this program used so far. waiting for another one would only start it
	inline std::atomic<unsigned long long> &usedDevices() { static std::atomic<unsigned long long> used{0}; return used; }
	inline int usingDevice(int device)
	{
		const unsigned long long bit = 1ull << (device & 63);
		if ((usedDevices().load(std::memory_order_relaxed) & bit) == 0) usedDevices() |= bit;
		return device;
	}
	inline int currentDevice()
	{
		int device = 0;
		smartCheck(cudaGetDevice(&device), "reading the current device");
		return usingDevice(device);
	}
	inline void useDevice(int device) { smartCheck(cudaSetDevice(device), "selecting device %d of %d", device, countDevices()); usingDevice(device); }
	inline void returnToDevice(int device) noexcept { cudaSetDevice(device); }

	// throws if the work started since the last check could not start
	inline void checkStarted(const char *doing) { smartCheck(cudaGetLastError(), "%s", doing); }
	inline void waitForDevice()
	{
		smartCheck(cudaDeviceSynchronize(), "work on the GPU");
		checkStarted("starting work on the GPU");
	}

	// pinned and unified memory can be used by all GPUs, but they do not wait for each other. returns what failed
	inline cudaError_t waitForOthers() noexcept
	{
		int here = 0;
		cudaError_t status = cudaGetDevice(&here);
		if (status != cudaSuccess) return status;
		const unsigned long long others = usedDevices().load() & ~(1ull << (here & 63));
		for (int d = 0; d < 64 && (others >> d) != 0; d++) if ((others >> d & 1) != 0)
		{
			cudaError_t now = cudaSetDevice(d);
			if (now == cudaSuccess) now = cudaDeviceSynchronize();
			if (status == cudaSuccess) status = now;
		}
		if (others != 0) cudaSetDevice(here);
		return status;
	}
	inline void waitForOtherDevices() { smartCheck(waitForOthers(), "work on another GPU"); }

	////////////////////////////////////////////////////////////////////////////
	// memory

	// returns NULL, or why it failed
	inline const char *release(void *ptr, int location) noexcept
	{
		if (location == smartHost) { free(ptr); return NULL; }
		if (location != smartDevice) { cudaDeviceSynchronize(); waitForOthers(); } // freeing only waits for the GPU where it was made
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
	void startBlocks(void (*kernel)(P...), const Call &, smartShape shape, smartShape block, const A &...arguments)
	{
		const dim3 threads((unsigned int)block.x, (unsigned int)block.y, (unsigned int)block.z);
		dim3 blocks(blocksFor(shape.x, threads.x, 2147483647), blocksFor(shape.y, threads.y, 65535), blocksFor(shape.z, threads.z, 65535));
		kernel<<<blocks, threads>>>(arguments...);
		checkStarted("starting the kernel");
	}
	template <typename Call, typename... P, typename... A>
	void startKernel(void (*kernel)(P...), const Call &call, smartShape shape, const A &...arguments)
	{
		startBlocks(kernel, call, shape, shape.z > 1 ? smartShape(8, 8, 4) : shape.y > 1 ? smartShape(16, 16) : smartShape(256), arguments...);
	}

	// a moment in the work of the current device
	class Mark
	{
		cudaEvent_t event = NULL;
	public:
		Mark() { smartCheck(cudaEventCreate(&event), "preparing the timing"); }
		explicit Mark(bool) { smartCheck(cudaEventCreateWithFlags(&event, cudaEventBlockingSync | cudaEventDisableTiming), "preparing a copy"); } // the CPU sleeps in wait()
		void wait() const { smartCheck(cudaEventSynchronize(event), "copying data from the GPU"); }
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

	// for copies next to the kernels, on the current GPU. it does not wait for the default stream
	inline cudaStream_t copyStream()
	{
		static thread_local std::vector<cudaStream_t> streams; // one for each GPU, kept until the program ends
		const int here = currentDevice();
		if ((int)streams.size() <= here) streams.resize(here + 1, NULL);
		if (streams[here] == NULL) smartCheck(cudaStreamCreateWithFlags(&streams[here], cudaStreamNonBlocking), "preparing copies to GPU %d", here);
		return streams[here];
	}

	// from this GPU to pinned memory, while later kernels already run: first quickly to other memory of the GPU, and from there in the background
	inline void sendToCpu(void *to, void *between, const void *from, size_t bytes, Mark &copied, Mark &arrived)
	{
		const cudaStream_t stream = copyStream();
		smartCheck(cudaMemcpyAsync(between, from, bytes, cudaMemcpyDeviceToDevice), "copying data");
		copied.record();
		copied.hold(stream);
		smartCheck(cudaMemcpyAsync(to, between, bytes, cudaMemcpyDeviceToHost, stream), "copying data from the GPU");
		arrived.record(stream);
	}

	// from another GPU to the current one, after "ready" on the other GPU and after the work so far on this one.
	// "arrived" marks the end. on the default stream, the copy would wait for everything on both GPUs,
	// so that they could not work at the same time. the copies have a stream of their own, which only waits for marks
	inline void copyFromDevice(void *to, const void *from, int device, size_t bytes, const Mark &ready, Mark &arrived)
	{
		const int here = currentDevice();
		const cudaStream_t stream = copyStream();
		arrived.record();              // earlier kernels here may still read the old copy
		arrived.hold(stream);
		ready.hold(stream);
		smartCheck(cudaMemcpyPeerAsync(to, here, from, device, bytes, stream), "copying data from GPU %d", device);
		arrived.record(stream);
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
