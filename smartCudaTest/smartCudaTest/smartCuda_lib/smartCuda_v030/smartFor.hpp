/*
 *  SMART CUDA 0.3.5: a for loop that runs on the GPU
 *
 *      std::vector<float> a(n), b(n), c(n);
 *      smartFor(i, n, a, b, c) { c[i] = a[i] * factor + b[i]; };    // note the ; at the end
 *
 *      smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * 2; };
 *      smartFor3D(i, j, k, nx, ny, nz, in, out) { ... };             // volumes
 *      smartFor4D(i, j, k, w, nx, ny, nz, nw, in, out) { ... };      // for example, volumes over time
 *
 *  After the size come the arrays that the loop uses, by name, up to 8. Other variables, such as factor, are
 *  copied into the loop. GPU memory is used directly. Arrays on the CPU are copied to the GPU, and back when the
 *  loop is done, unless they are const. For many loops over the same data, keep it on the GPU with smartOwn.
 *
 *  All steps run at the same time, in any order: a step must not need the result of another.
 *  To choose where it runs, for example to find out if a loop is safe:
 *
 *      smartForOn(smartOrderCheck, i, n, a, b) { b[i] = a[i] * 2; };
 *
 *  If a step only needs results from further back, groups of steps can still run at the same time:
 *
 *      smartForOn(smartGroups(4), i, n, a) { if (i >= 4) a[i] = a[i - 4] + 1; };      // 4 at a time
 *      smartForOn2D(smartWave(), i, j, w, h, a) { ...a(i - 1, j), a(i, j - 1)... };   // one diagonal at a time
 *
 *  With nvcc, compile with --extended-lambda, and -Xcompiler -fopenmp -lgomp for smartCores.
 */

#pragma once

#include "smartLaunch.hpp"
#include <tuple>

SMART_BEGIN

// where a loop runs
enum smartWhere
{
	smartGpu,        // on the GPU. in a program compiled for the CPU, the same as smartCores
	smartCores,      // on all cores of the CPU
	smartInOrder,    // on one core, one step after the other, like a normal for. steps may depend on earlier ones
	smartOrderCheck  // like smartInOrder, and once more backwards: throws if the results are different, because then steps depend on each other
};

// where, and which steps must be done before others can start
struct smartPlace
{
	smartWhere where;
	smartSize group; // 0: all steps at the same time
	bool wave;
	smartPlace(smartWhere _where, smartSize _group = 0, bool _wave = false) : where(_where), group(_group), wave(_wave) {}
};
// a step may use the results of steps at least count before it: count steps at the same time, then the next count.
// in 2D, these are rows: a step may use the results of rows at least count above it. in 3D planes, and in 4D volumes
inline smartPlace smartGroups(smartSize count, smartWhere where = smartGpu)
{
	if (count < 1) smartFail("a group needs at least 1 step");
	return smartPlace(where, count);
}
// 2D: a step may use the results to the left, above, and above to the left. one diagonal after the other
inline smartPlace smartWave(smartWhere where = smartGpu) { return smartPlace(where, 0, true); }

namespace smartDetail
{
	// one array of the loop. if the loop runs where the array is not, it works on a copy
	template <typename T, int location> struct LoopArray
	{
		typedef typename std::remove_const<T>::type Value;
		static constexpr bool shares = location == smartPinnedHost || location == smartUnified; // with other GPUs
		smartMemory<T, location> memory;
		smartMemory<Value, location == smartDevice ? smartHost : smartDevice> copy;
		smartMemory<Value, smartHost> trial, forwards; // for smartOrderCheck
		T *used;

		explicit LoopArray(smartMemory<T, location> &&m) : memory(std::move(m)), used(memory.data()) {}
		void findDevice(int &device) const { smartDetail::findDevice(device, memory); }
		ViewFor<T> view() const { return ViewFor<T>(used, memory.sizeX(), memory.sizeY(), memory.sizeZ(), memory.sizeW()); }

		void begin(bool onGpu)
		{
#ifdef SMART_CUDA
			if (location == smartPinnedHost || location == smartUnified || (location == smartDevice) == onGpu) return;
			copy = memory;
			used = copy.data();
#else
			(void)onGpu;
#endif
		}
		// returns true if the CPU can use the results, so the loop must be done
		bool finish()
		{
			if (copy.data() == NULL) return location != smartDevice;
			if constexpr (!std::is_const<T>::value) memory = copy;
			return true;
		}

		void beginTrial() { trial = memory; used = trial.data(); }
		void beginBackwards() { forwards = trial; trial = memory; }
		void compareTrial(int &number) const
		{
			number++;
			for (smartSize i = 0; i < memory.size(); i++)
				if (memcmp(trial.data() + i, forwards.data() + i, sizeof(Value)) != 0)
					smartFail("the steps of this loop depend on each other: running it backwards changes element %lld of array %d. use smartInOrder, or smartGroups or smartWave if they fit", i, number);
		}
		void finishTrial() { if constexpr (!std::is_const<T>::value) memory = forwards; }
	};

	template <typename T, int location> LoopArray<T, location> loopArray(const smartMemory<T, location> &m) { return LoopArray<T, location>(m.borrow()); }
	template <typename T> LoopArray<T, smartHost> loopArray(std::vector<T> &v) { return LoopArray<T, smartHost>(smartBorrow(v)); }
	template <typename T> LoopArray<const T, smartHost> loopArray(const std::vector<T> &v) { return LoopArray<const T, smartHost>(smartBorrow(v)); }
	template <typename T, size_t n> LoopArray<T, smartHost> loopArray(T (&a)[n]) { return LoopArray<T, smartHost>(smartMemory<T, smartHost>(a, (smartSize)n, 1, 1, 1, 0)); }

	// a texture in the list of a loop: only to read, so nothing has to be checked or copied back
	template <typename T> struct LoopTexture
	{
		static constexpr bool shares = false;
		const smartTexture<T> *texture;
		void findDevice(int &device) const { smartDetail::findDevice(device, *texture); }
		smartTextureView<T> view() const { return texture->view(); }
		void begin(bool onGpu) const
		{
#ifdef SMART_CUDA
			if (!onGpu) smartFail("in a program for the GPU, only loops on the GPU can read a texture");
#else
			(void)onGpu;
#endif
		}
		bool finish() const { return false; }
		void beginTrial() const { begin(false); }
		void beginBackwards() const {}
		void compareTrial(int &number) const { number++; }
		void finishTrial() const {}
	};
	template <typename T> LoopTexture<T> loopArray(const smartTexture<T> &t) { return LoopTexture<T>{&t}; }

	// how many steps a loop has in each direction
	struct Steps { smartSize n[4]; Steps(smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1) : n{x, y, z, w} {} };

	// steps that can run at the same time: n in each direction, from start. in a wave, j gets smaller as i grows
	struct Phase { smartSize n[4], start[4], slope; };

	template <int dimensions, typename Body, typename... Views>
	smartAnywhere void oneStep(const Phase &p, smartSize x, smartSize y, smartSize z, smartSize w, const Body &body, const Views &...views)
	{
		if constexpr (dimensions == 1) body(p.start[0] + x, views...);
		else if constexpr (dimensions == 2) body(p.start[0] + x, p.start[1] + y - p.slope * x, views...);
		else if constexpr (dimensions == 3) body(x, y, p.start[2] + z, views...);
		else body(x, y, z, p.start[3] + w, views...);
	}
#ifdef SMART_CUDA
	// the loops of smartFor can only be called on the GPU
	template <int dimensions, typename Body, typename... Views>
	__device__ void oneGpuStep(const Phase &p, smartSize x, smartSize y, smartSize z, smartSize w, const Body &body, const Views &...views)
	{
		if constexpr (dimensions == 1) body(p.start[0] + x, views...);
		else if constexpr (dimensions == 2) body(p.start[0] + x, p.start[1] + y - p.slope * x, views...);
		else if constexpr (dimensions == 3) body(x, y, p.start[2] + z, views...);
		else body(x, y, z, p.start[3] + w, views...);
	}
	#define SMART_STEP oneGpuStep
#else
	#define SMART_STEP oneStep
#endif
	template <int dimensions, typename Body, typename... Views>
	smartCompute forKernel(Phase p, Body body, Views... views)
	{
		if constexpr (dimensions == 1)
		{
			if (smartX() < p.n[0]) SMART_STEP<1>(p, smartX(), 0, 0, 0, body, views...);
		}
		else if constexpr (dimensions == 2)
		{
			if (smartX() < p.n[0] && smartY() < p.n[1]) SMART_STEP<2>(p, smartX(), smartY(), 0, 0, body, views...);
		}
		else if constexpr (dimensions == 3)
		{
			if (smartX() < p.n[0] && smartY() < p.n[1] && smartZ() < p.n[2]) SMART_STEP<3>(p, smartX(), smartY(), smartZ(), 0, body, views...);
		}
		else // kernels have 3 directions, so the last one holds both z and w
		{
			if (smartX() < p.n[0] && smartY() < p.n[1] && smartZ() < p.n[2] * p.n[3])
				SMART_STEP<4>(p, smartX(), smartY(), smartZ() % p.n[2], smartZ() / p.n[2], body, views...);
		}
	}
	#undef SMART_STEP

	// calls work(phase) for each group of steps, in order. groups are made along the last direction
	template <int dimensions, typename F> void inPhases(smartPlace place, const Steps &steps, const F &work)
	{
		const smartSize *n = steps.n;
		if (place.wave)
			for (smartSize d = 0; d < n[0] + n[1] - 1; d++)
			{
				const smartSize first = d < n[1] ? 0 : d - n[1] + 1, last = d < n[0] ? d : n[0] - 1;
				work(Phase{{last - first + 1, 1, 1, 1}, {first, d - first, 0, 0}, 1});
			}
		else
		{
			const int along = dimensions - 1;
			for (smartSize start = 0, count = place.group > 0 ? place.group : n[along]; start < n[along]; start += count)
			{
				Phase p{{n[0], n[1], n[2], n[3]}, {0, 0, 0, 0}, 0};
				p.n[along] = n[along] - start < count ? n[along] - start : count;
				p.start[along] = start;
				work(p);
			}
		}
	}

	// calls the body for some steps of a phase, on the CPU
	template <int dimensions, typename Body, typename... Views>
	void runSteps(const Phase &p, smartSize from, smartSize to, const Body &body, const Views &...views)
	{
		smartSize x = from % p.n[0], rest = from / p.n[0];
		smartSize y = rest % p.n[1], z = rest / p.n[1] % p.n[2], w = rest / p.n[1] / p.n[2];
		while (from < to)
		{
			const smartSize end = to - from < p.n[0] - x ? x + to - from : p.n[0];
			from += end - x;
			for (; x < end; x++) oneStep<dimensions>(p, x, y, z, w, body, views...);
			x = 0;
			if (++y == p.n[1]) { y = 0; if (++z == p.n[2]) { z = 0; w++; } }
		}
	}

	// smartFor(...) makes one of these, and gives it the body of the loop with =
	template <int dimensions, bool anywhere, typename... Arrays> struct Loop
	{
		smartPlace place;
		Steps steps;
		std::tuple<Arrays...> arrays;

		template <typename Body> void operator=(const Body &body)
		{
			std::apply([&](Arrays &...a) {
				const smartSize *n = steps.n;
				if (n[0] < 0 || n[1] < 0 || n[2] < 0 || n[3] < 0) smartFail("sizes cannot be negative");
				if (n[0] == 0 || n[1] == 0 || n[2] == 0 || n[3] == 0) return;
				if (dimensions != 2 && place.wave) smartFail("smartWave is for 2D loops");
				int device = -1;
				(a.findDevice(device), ...);
				smartOnDevice on(device >= 0 ? device : smartCurrentDevice());

				const smartWhere where = place.where;
				if ((Arrays::shares || ...)) smartDetail::waitForOtherDevices(); // one of them may still be writing to these arrays

				if constexpr (anywhere)
				{
					if (where != smartGpu) smartWait(); // kernels may still be writing to these arrays
					if (where == smartOrderCheck)
					{
						(a.beginTrial(), ...);
						inPhases<dimensions>(place, steps, [&](const Phase &p) { runSteps<dimensions>(p, 0, p.n[0] * p.n[1] * p.n[2] * p.n[3], body, a.view()...); });
						(a.beginBackwards(), ...);
						inPhases<dimensions>(place, steps, [&](const Phase &p) {
							for (smartSize step = p.n[0] * p.n[1] * p.n[2] * p.n[3] - 1; step >= 0; step--) runSteps<dimensions>(p, step, step + 1, body, a.view()...);
						});
						int number = 0;
						(a.compareTrial(number), ...);
						(a.finishTrial(), ...);
						return;
					}
				}
				(a.begin(where == smartGpu), ...);
				if constexpr (anywhere)
				{
					if (where == smartInOrder) runSteps<dimensions>(Phase{{n[0], n[1], n[2], n[3]}, {0, 0, 0, 0}, 0}, 0, n[0] * n[1] * n[2] * n[3], body, a.view()...);
					if (where == smartCores)
						inPhases<dimensions>(place, steps, [&](const Phase &p) {
							onAllCores(p.n[0] * p.n[1] * p.n[2] * p.n[3], [&](smartSize from, smartSize to) { runSteps<dimensions>(p, from, to, body, a.view()...); });
						});
				}
				if (where == smartGpu) // kernels on the same GPU wait for each other
					inPhases<dimensions>(place, steps, [&](const Phase &p) {
						smartLaunch((forKernel<dimensions, Body, decltype(a.view())...>), smartShape(p.n[0], p.n[1], p.n[2] * p.n[3]), p, body, a.view()...);
					});
				bool copied = false;
				((copied = a.finish() || copied), ...);
				if (copied) smartWait(); // the results are back, so report problems now
			}, arrays);
		}
	};
	template <int dimensions, bool anywhere, typename... A> auto loopOver(smartPlace place, Steps steps, A &...arrays)
	{
		return Loop<dimensions, anywhere, decltype(loopArray(arrays))...>{place, steps, std::tuple<decltype(loopArray(arrays))...>(loopArray(arrays)...)};
	}
}

SMART_END

// the arrays get the same names inside the loop, where they are a smartView
#define SMART_NAME(a) , decltype(smartDetail::loopArray(a).view()) a
#define SMART_NAMES1(a) SMART_NAME(a)
#define SMART_NAMES2(a, ...) SMART_NAME(a) SMART_NAMES1(__VA_ARGS__)
#define SMART_NAMES3(a, ...) SMART_NAME(a) SMART_NAMES2(__VA_ARGS__)
#define SMART_NAMES4(a, ...) SMART_NAME(a) SMART_NAMES3(__VA_ARGS__)
#define SMART_NAMES5(a, ...) SMART_NAME(a) SMART_NAMES4(__VA_ARGS__)
#define SMART_NAMES6(a, ...) SMART_NAME(a) SMART_NAMES5(__VA_ARGS__)
#define SMART_NAMES7(a, ...) SMART_NAME(a) SMART_NAMES6(__VA_ARGS__)
#define SMART_NAMES8(a, ...) SMART_NAME(a) SMART_NAMES7(__VA_ARGS__)
#define SMART_CHOOSE(a, b, c, d, e, f, g, h, chosen, ...) chosen
#define SMART_NAMES(...) SMART_CHOOSE(__VA_ARGS__, SMART_NAMES8, SMART_NAMES7, SMART_NAMES6, SMART_NAMES5, SMART_NAMES4, SMART_NAMES3, SMART_NAMES2, SMART_NAMES1, )(__VA_ARGS__)

#define SMART_FOR(place, anywhere, words, i, n, ...) smartDetail::loopOver<1, anywhere>(place, smartDetail::Steps(n), __VA_ARGS__) = \
	[=] words (smartSize i [[maybe_unused]] SMART_NAMES(__VA_ARGS__))
#define SMART_FOR2D(place, anywhere, words, i, j, nx, ny, ...) smartDetail::loopOver<2, anywhere>(place, smartDetail::Steps(nx, ny), __VA_ARGS__) = \
	[=] words (smartSize i [[maybe_unused]], smartSize j [[maybe_unused]] SMART_NAMES(__VA_ARGS__))
#define SMART_FOR3D(place, anywhere, words, i, j, k, nx, ny, nz, ...) smartDetail::loopOver<3, anywhere>(place, smartDetail::Steps(nx, ny, nz), __VA_ARGS__) = \
	[=] words (smartSize i [[maybe_unused]], smartSize j [[maybe_unused]], smartSize k [[maybe_unused]] SMART_NAMES(__VA_ARGS__))
#define SMART_FOR4D(place, anywhere, words, i, j, k, w, nx, ny, nz, nw, ...) smartDetail::loopOver<4, anywhere>(place, smartDetail::Steps(nx, ny, nz, nw), __VA_ARGS__) = \
	[=] words (smartSize i [[maybe_unused]], smartSize j [[maybe_unused]], smartSize k [[maybe_unused]], smartSize w [[maybe_unused]] SMART_NAMES(__VA_ARGS__))

#define smartFor(i, n, ...) SMART_FOR(smartGpu, false, __device__, i, n, __VA_ARGS__)
#define smartFor2D(i, j, nx, ny, ...) SMART_FOR2D(smartGpu, false, __device__, i, j, nx, ny, __VA_ARGS__)
#define smartFor3D(i, j, k, nx, ny, nz, ...) SMART_FOR3D(smartGpu, false, __device__, i, j, k, nx, ny, nz, __VA_ARGS__)
#define smartFor4D(i, j, k, w, nx, ny, nz, nw, ...) SMART_FOR4D(smartGpu, false, __device__, i, j, k, w, nx, ny, nz, nw, __VA_ARGS__)
#define smartForOn(place, i, n, ...) SMART_FOR(place, true, __host__ __device__, i, n, __VA_ARGS__)
#define smartForOn2D(place, i, j, nx, ny, ...) SMART_FOR2D(place, true, __host__ __device__, i, j, nx, ny, __VA_ARGS__)
#define smartForOn3D(place, i, j, k, nx, ny, nz, ...) SMART_FOR3D(place, true, __host__ __device__, i, j, k, nx, ny, nz, __VA_ARGS__)
#define smartForOn4D(place, i, j, k, w, nx, ny, nz, nw, ...) SMART_FOR4D(place, true, __host__ __device__, i, j, k, w, nx, ny, nz, nw, __VA_ARGS__)
