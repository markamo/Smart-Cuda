/*
 *  SMART CUDA 0.3.5: running on the CPU, without CUDA. Included by smartTarget.hpp
 *
 *      g++ -std=c++17 -O3 -march=native -fopenmp -x c++ program.cu
 *
 *  Kernels run on all cores with OpenMP, or on one without it. "Device" memory is normal memory, but
 *  the rules are the same as on a GPU, so a program that works here is ready to be compiled by nvcc.
 *  threadIdx, <<<>>> and __shared__ only exist on the GPU: put them inside #ifdef SMART_CUDA.
 *  smartXlocal(), smartShared, smartTogether and smartBarrier() work here too: the threads of a block take turns on one core.
 */

#pragma once

#include <math.h>
#include <atomic>
#include <exception>
#include <memory>
#include <vector>
#ifdef __linux__
#include <ucontext.h>
#endif

#define SMART_CPU 1

#define smartCompute void    // starts a kernel: smartCompute add(smartView<float, smartWrite> a) { ... }
#define smartAnywhere        // starts a function that kernels and normal code can call
#define smartShared static thread_local // memory that the threads of a block share. they are all on one core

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

	// the thread of a block that is running now
	struct BlockPlace
	{
		Position local, block, size;
		int thread;
		bool known;   // there is a thread: not in a kernel without blocks, and not between two parts
		bool parts;   // this kernel has parts, and is called once for the whole block
		bool asked;   // the kernel asked for its position before the first part
	};
	inline BlockPlace &blockPlace() { static thread_local BlockPlace p; return p; }
	[[noreturn]] inline void noThread()
	{
		if (blockPlace().parts) smartFail("smartX() and smartXlocal() have to be inside the parts: on the CPU, what is outside of smartTogether runs once for the whole block");
		smartFail("this kernel uses the threads of a block: start it with smartLaunchBlocks");
	}
	inline const BlockPlace &knownPlace()
	{
		BlockPlace &p = blockPlace();
		if (!p.known) noThread();
#ifndef NDEBUG
		if (!p.parts) p.asked = true;
#endif
		return p;
	}
	// which block, and its size: also between the parts
	inline const BlockPlace &runningBlock()
	{
		const BlockPlace &p = blockPlace();
		if (!p.known && !p.parts) noThread();
		return p;
	}
	inline const Position &checkedPosition()
	{
#ifndef NDEBUG
		BlockPlace &p = blockPlace();
		if (p.parts && !p.known) noThread();
		p.asked = true;
#endif
		return position();
	}

	// The threads of a block, on one core. A part of a kernel (smartTogether) is a loop over them. For smartBarrier(),
	// each has a stack of its own, so that it can stop while the others go on, which is slow. Without a barrier, one stack runs all threads after each other, and nothing is slower.
	class BlockRunner
	{
		struct Stopped {}; // leaves a kernel at its barrier, after another thread had an error
#ifdef __linux__
		struct Fiber { ucontext_t context; std::unique_ptr<char[]> stack; int thread = 0; bool finished = true; };
		static const size_t stackSize = 128 * 1024;
		ucontext_t home;
		std::vector<std::unique_ptr<Fiber>> fibers;
		std::vector<Fiber *> idle, waiting;
		Fiber *active = NULL;
#endif
		void (*body)(const void *) = NULL;
		const void *data = NULL;
		int next = 0, count = 0;
		std::exception_ptr error;

		std::vector<std::unique_ptr<char[]>> unusedMemory; // for smartCarry
		std::vector<size_t> unusedSizes;

		static void place(int thread)
		{
			BlockPlace &p = blockPlace();
			const Position &size = p.size, &block = p.block;
			p.thread = thread;
			p.local = Position{thread % size.x, thread / size.x % size.y, thread / size.x / size.y};
			position() = Position{block.x * size.x + p.local.x, block.y * size.y + p.local.y, block.z * size.z + p.local.z};
		}
		int start() { place(next); return next++; }
		void runOne()
		{
			try { body(data); }
			catch (const Stopped &) {}
			catch (...) { if (!error) error = std::current_exception(); }
		}
#ifdef __linux__
		static void enter() { BlockRunner &r = get(); while (true) r.runOnFiber(); }
		void runOnFiber()
		{
			Fiber *me = active;
			while (next < count && !error) { me->thread = start(); runOne(); }
			me->finished = true;
			swapcontext(&me->context, &home);
		}
		void resume(Fiber *f)
		{
			active = f;
			f->finished = false;
			swapcontext(&home, &f->context);
			(f->finished ? idle : waiting).push_back(f);
		}
		static void prepare(Fiber *f)
		{
			f->stack.reset(new char[stackSize]);
			getcontext(&f->context);
			f->context.uc_stack.ss_sp = f->stack.get();
			f->context.uc_stack.ss_size = stackSize;
			f->context.uc_link = NULL;
			makecontext(&f->context, enter, 0);
		}
		Fiber *unused()
		{
			if (idle.empty())
			{
				fibers.emplace_back(new Fiber);
				prepare(fibers.back().get());
				return fibers.back().get();
			}
			Fiber *f = idle.back();
			idle.pop_back();
			return f;
		}
#endif
	public:
		static BlockRunner &get() { static thread_local BlockRunner r; return r; }

		void run(Position which, const smartShape &threads, void (*_body)(const void *), const void *_data)
		{
			BlockPlace &p = blockPlace();
			const bool hadParts = p.parts && body == _body && data == _data; // the block before, of the same launch
			p.block = which; p.size = Position{threads.x, threads.y, threads.z};
			p.known = true; p.parts = p.asked = false;
			body = _body; data = _data; next = 0; error = nullptr;
			count = (int)(threads.x * threads.y * threads.z);
#ifdef __linux__
			active = NULL;
			if (hadParts) { start(); runOne(); } // no other stack is needed
			while (next < count && !error) resume(unused());
			while (!waiting.empty()) // all of them are at a barrier, or done
			{
				std::vector<Fiber *> now;
				now.swap(waiting);
				for (Fiber *f : now) { place(f->thread); resume(f); }
			}
#else
			(void)hadParts;
			while (next < count && !error) { start(); runOne(); }
#endif
			count = 0;
			p.known = false;
			if (error) std::rethrow_exception(error);
		}
		void finish() { blockPlace().parts = false; } // the end of a launch
		// one part of the kernel, for all threads after each other
		template <typename F> void together(const F &part)
		{
			BlockPlace &p = blockPlace();
			if (count == 0) noThread();
			if (!p.parts)
			{
				if (next != 1) smartFail("all threads of a block have to reach the same smartTogether. put the condition inside of it");
				if (p.asked) { p.parts = true; noThread(); }
				p.parts = true;
				next = count; // this call of the kernel is for all of them
			}
			else if (p.known) smartFail("a smartTogether cannot be inside of another one");
			const Position size = p.size;
			p.known = true;
			p.thread = 0;
			Position &at = position();
			for (smartSize z = 0; z < size.z; z++)
				for (smartSize y = 0; y < size.y; y++)
				{
					p.local = Position{0, y, z};
					at = Position{p.block.x * size.x, p.block.y * size.y + y, p.block.z * size.z + z};
					for (smartSize x = 0; x < size.x; x++) { part(); p.local.x++; at.x++; p.thread++; }
				}
			p.known = false;
		}
		// memory for a smartCarry. bytes is for all threads
		std::unique_ptr<char[]> take(size_t bytes)
		{
			if (count == 0) noThread();
			for (size_t i = 0; i < unusedMemory.size(); i++)
				if (unusedSizes[i] == bytes)
				{
					std::unique_ptr<char[]> m = std::move(unusedMemory[i]);
					unusedMemory[i] = std::move(unusedMemory.back()); unusedMemory.pop_back();
					unusedSizes[i] = unusedSizes.back(); unusedSizes.pop_back();
					return m;
				}
			return std::unique_ptr<char[]>(new char[bytes]);
		}
		void giveBack(std::unique_ptr<char[]> &m, size_t bytes)
		{
			if (unusedMemory.size() >= 64) return;
			unusedMemory.push_back(std::move(m));
			unusedSizes.push_back(bytes);
		}
		int threads() const { return count; }

		void barrier()
		{
			if (count == 0) noThread();
			if (blockPlace().parts) smartFail("use smartTogether or smartBarrier() in a kernel, not both. the end of a smartTogether is a barrier already");
#ifdef __linux__
			if (active == NULL) smartFail("use smartTogether or smartBarrier() in a kernel, not both");
			if (!error) swapcontext(&active->context, &home);
			if (error) throw Stopped();
#else
			if (count > 1) smartFail("on the CPU, smartBarrier() only works on Linux for now. use smartTogether, which works everywhere");
#endif
		}
	};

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
inline smartSize smartX() { return smartDetail::checkedPosition().x; }
inline smartSize smartY() { return smartDetail::checkedPosition().y; }
inline smartSize smartZ() { return smartDetail::checkedPosition().z; }

// for kernels that are started with smartLaunchBlocks: the position in the whole launch (the same as smartX()),
// the position in the block, which block it is, and how many threads a block has
inline smartSize smartXglobal() { return smartX(); }
inline smartSize smartYglobal() { return smartY(); }
inline smartSize smartZglobal() { return smartZ(); }
inline int smartXlocal() { return (int)smartDetail::knownPlace().local.x; }
inline int smartYlocal() { return (int)smartDetail::knownPlace().local.y; }
inline int smartZlocal() { return (int)smartDetail::knownPlace().local.z; }
inline smartSize smartXblock() { return smartDetail::runningBlock().block.x; }
inline smartSize smartYblock() { return smartDetail::runningBlock().block.y; }
inline smartSize smartZblock() { return smartDetail::runningBlock().block.z; }
inline int smartXblockSize() { return (int)smartDetail::runningBlock().size.x; }
inline int smartYblockSize() { return (int)smartDetail::runningBlock().size.y; }
inline int smartZblockSize() { return (int)smartDetail::runningBlock().size.z; }
inline void smartBarrier() { smartDetail::BlockRunner::get().barrier(); } // waits until all threads of the block are here

// a part of a kernel that all threads of the block finish before the next part starts: smartTogether { ... };
#define smartTogether smartDetail::Together() * [=]()
namespace smartDetail
{
	struct Together { template <typename F> void operator*(const F &part) const { BlockRunner::get().together(part); } };
}

// a variable that each thread keeps from one part to the next: smartCarry<float> sum;
template <typename T> class smartCarry
{
	static_assert(std::is_trivially_copyable<T>::value && alignof(T) <= 16, "Smart CUDA: a smartCarry needs a plain data type");
	std::unique_ptr<char[]> memory; // only in the first object, not in the copies that the parts have
	T *values;
	T &value() const { return values[smartDetail::knownPlace().thread]; }
	static size_t bytes() { return smartDetail::BlockRunner::get().threads() * sizeof(T); }
public:
	smartCarry() : memory(smartDetail::BlockRunner::get().take(bytes())), values((T *)memory.get()) {}
	smartCarry(const smartCarry &other) : values(other.values) {}
	~smartCarry() { if (memory) smartDetail::BlockRunner::get().giveBack(memory, bytes()); }
	operator T &() const { return value(); }
	T &operator()() const { return value(); } // where a T is needed by name: sum()
	T *operator->() const { return &value(); }
	T &operator=(const T &v) const { return value() = v; }
	T &operator=(const smartCarry &other) const { return value() = other(); }
	template <typename U> T &operator+=(const U &v) const { return value() += v; }
	template <typename U> T &operator-=(const U &v) const { return value() -= v; }
	template <typename U> T &operator*=(const U &v) const { return value() *= v; }
	template <typename U> T &operator/=(const U &v) const { return value() /= v; }
	T &operator++() const { return ++value(); }
	T &operator--() const { return --value(); }
};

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
	inline void waitForOtherDevices() {}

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
		onAllCores(shape.x * shape.y * shape.z, [&](smartSize from, smartSize to) { runRange<P...>(call, shape, from, to, arguments...); });
	}

	// whole blocks, as on a GPU. each block runs on one core
	template <typename Call, typename... P, typename... A>
	void startBlocks(void (*)(P...), const Call &call, smartShape shape, smartShape block, const A &...arguments)
	{
		const smartShape blocks((shape.x + block.x - 1) / block.x, (shape.y + block.y - 1) / block.y, (shape.z + block.z - 1) / block.z);
		const auto one = [&] { call(static_cast<P>(arguments)...); };
		typedef decltype(one) One;
		std::exception_ptr error; // it cannot leave a loop of OpenMP by itself
		std::atomic<bool> failed(false);
		onAllCores(blocks.x * blocks.y * blocks.z, [&](smartSize from, smartSize to) {
			try
			{
				for (smartSize b = from; b < to && !failed; b++)
					BlockRunner::get().run(Position{b % blocks.x, b / blocks.x % blocks.y, b / blocks.x / blocks.y}, block, [](const void *p) { (*(One *)p)(); }, &one);
			}
			catch (...) { if (!failed.exchange(true)) error = std::current_exception(); }
			BlockRunner::get().finish();
		});
		if (error) std::rethrow_exception(error);
	}

	class Mark
	{
		double time = 0;
	public:
		Mark() {}
		explicit Mark(bool) {}
		void wait() const {}
		void record() { time = seconds(); }
		void hold() const {}
		static float milliseconds(const Mark &first, const Mark &last) { return (float)((last.time - first.time) * 1000); }
	};
	inline void sendToCpu(void *to, void *, const void *from, size_t bytes, Mark &, Mark &) { memcpy(to, from, bytes); }
	inline void copyFromDevice(void *to, const void *from, int, size_t bytes, const Mark &, Mark &) { memcpy(to, from, bytes); }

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
