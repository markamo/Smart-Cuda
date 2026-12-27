/*
 *  SMART CUDA 0.3.0: a for loop that runs on the GPU
 *
 *      std::vector<float> a(n), b(n), c(n);
 *      smartFor(i, n, a, b, c) { c[i] = a[i] * factor + b[i]; };    // note the ; at the end
 *
 *      smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * 2; };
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
// in 2D, these are rows: a step may use the results of rows at least count above it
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
		smartMemory<T, location> memory;
		smartMemory<Value, location == smartDevice ? smartHost : smartDevice> copy;
		smartMemory<Value, smartHost> trial, forwards; // for smartOrderCheck
		T *used;

		explicit LoopArray(smartMemory<T, location> &&m) : memory(std::move(m)), used(memory.data()) {}
		void findDevice(int &device) const { smartDetail::findDevice(device, memory); }
		smartView<T> view() const { return smartView<T>(used, memory.sizeX(), memory.sizeY(), memory.sizeZ(), memory.sizeW()); }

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

	// steps that can run at the same time: i = left + x, j = top + y - slope * x
	struct Phase { smartSize nx, ny, left, top, slope; };

	template <int dimensions, typename Body, typename... Views>
	smartAnywhere void oneStep(const Phase &p, smartSize x, smartSize y, const Body &body, const Views &...views)
	{
		if constexpr (dimensions == 1) body(p.left + x, views...);
		else body(p.left + x, p.top + y - p.slope * x, views...);
	}
#ifdef SMART_CUDA
	// the loops of smartFor can only be called on the GPU
	template <int dimensions, typename Body, typename... Views>
	__device__ void oneGpuStep(const Phase &p, smartSize x, smartSize y, const Body &body, const Views &...views)
	{
		if constexpr (dimensions == 1) body(p.left + x, views...);
		else body(p.left + x, p.top + y - p.slope * x, views...);
	}
#endif
	template <typename Body, typename... Views>
	smartCompute forKernel(Phase phase, Body body, Views... views)
	{
#ifdef SMART_CUDA
		if (smartX() < phase.nx) oneGpuStep<1>(phase, smartX(), 0, body, views...);
#else
		if (smartX() < phase.nx) oneStep<1>(phase, smartX(), 0, body, views...);
#endif
	}
	template <typename Body, typename... Views>
	smartCompute forKernel2D(Phase phase, Body body, Views... views)
	{
#ifdef SMART_CUDA
		if (smartX() < phase.nx && smartY() < phase.ny) oneGpuStep<2>(phase, smartX(), smartY(), body, views...);
#else
		if (smartX() < phase.nx && smartY() < phase.ny) oneStep<2>(phase, smartX(), smartY(), body, views...);
#endif
	}

	// calls work(phase) for each group of steps, in order
	template <int dimensions, typename F> void inPhases(smartPlace place, smartShape shape, const F &work)
	{
		const smartSize rows = dimensions == 1 ? shape.x : shape.y; // what the groups are made of
		if (place.wave)
			for (smartSize d = 0; d < shape.x + shape.y - 1; d++)
			{
				const smartSize first = d < shape.y ? 0 : d - shape.y + 1, last = d < shape.x ? d : shape.x - 1;
				work(Phase{last - first + 1, 1, first, d - first, 1});
			}
		else
			for (smartSize start = 0, count = place.group > 0 ? place.group : rows; start < rows; start += count)
			{
				const smartSize now = rows - start < count ? rows - start : count;
				work(dimensions == 1 ? Phase{now, 1, start, 0, 0} : Phase{shape.x, now, 0, start, 0});
			}
	}

	// calls the body for some steps of a phase, on the CPU
	template <int dimensions, typename Body, typename... Views>
	void runSteps(const Phase &p, smartSize from, smartSize to, const Body &body, const Views &...views)
	{
		for (smartSize y = from / p.nx, x = from % p.nx; from < to; y++, x = 0)
			for (; x < p.nx && from < to; x++, from++) oneStep<dimensions>(p, x, y, body, views...);
	}

	// smartFor(...) makes one of these, and gives it the body of the loop with =
	template <int dimensions, bool anywhere, typename... Arrays> struct Loop
	{
		smartPlace place;
		smartShape shape;
		std::tuple<Arrays...> arrays;

		template <typename Body> void operator=(const Body &body)
		{
			std::apply([&](Arrays &...a) {
				if (shape.x < 0 || shape.y < 0) smartFail("sizes cannot be negative");
				if (shape.x == 0 || shape.y == 0) return;
				if (dimensions == 1 && place.wave) smartFail("smartWave is for 2D loops");
				int device = -1;
				(a.findDevice(device), ...);
				smartOnDevice on(device >= 0 ? device : smartCurrentDevice());

				const smartWhere where = place.where;

				if constexpr (anywhere)
				{
					if (where != smartGpu) smartWait(); // kernels may still be writing to these arrays
					if (where == smartOrderCheck)
					{
						(a.beginTrial(), ...);
						inPhases<dimensions>(place, shape, [&](const Phase &p) { runSteps<dimensions>(p, 0, p.nx * p.ny, body, a.view()...); });
						(a.beginBackwards(), ...);
						inPhases<dimensions>(place, shape, [&](const Phase &p) {
							for (smartSize step = p.nx * p.ny - 1; step >= 0; step--) runSteps<dimensions>(p, step, step + 1, body, a.view()...);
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
					if (where == smartInOrder) runSteps<dimensions>(Phase{shape.x, shape.y, 0, 0, 0}, 0, shape.x * shape.y, body, a.view()...);
					if (where == smartCores)
						inPhases<dimensions>(place, shape, [&](const Phase &p) {
							onAllCores(p.nx * p.ny, [&](smartSize from, smartSize to) { runSteps<dimensions>(p, from, to, body, a.view()...); });
						});
				}
				if (where == smartGpu) // kernels on the same GPU wait for each other
					inPhases<dimensions>(place, shape, [&](const Phase &p) {
						if constexpr (dimensions == 1) smartLaunch((forKernel<Body, decltype(a.view())...>), p.nx, p, body, a.view()...);
						else smartLaunch((forKernel2D<Body, decltype(a.view())...>), smartShape(p.nx, p.ny), p, body, a.view()...);
					});
				bool copied = false;
				((copied = a.finish() || copied), ...);
				if (copied) smartWait(); // the results are back, so report problems now
			}, arrays);
		}
	};
	template <int dimensions, bool anywhere, typename... A> auto loopOver(smartPlace place, smartShape shape, A &...arrays)
	{
		return Loop<dimensions, anywhere, decltype(loopArray(arrays))...>{place, shape, std::tuple<decltype(loopArray(arrays))...>(loopArray(arrays)...)};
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

#define SMART_FOR(place, anywhere, words, i, n, ...) smartDetail::loopOver<1, anywhere>(place, smartShape(n), __VA_ARGS__) = \
	[=] words ([[maybe_unused]] smartSize i SMART_NAMES(__VA_ARGS__))
#define SMART_FOR2D(place, anywhere, words, i, j, nx, ny, ...) smartDetail::loopOver<2, anywhere>(place, smartShape(nx, ny), __VA_ARGS__) = \
	[=] words ([[maybe_unused]] smartSize i, [[maybe_unused]] smartSize j SMART_NAMES(__VA_ARGS__))

#define smartFor(i, n, ...) SMART_FOR(smartGpu, false, __device__, i, n, __VA_ARGS__)
#define smartFor2D(i, j, nx, ny, ...) SMART_FOR2D(smartGpu, false, __device__, i, j, nx, ny, __VA_ARGS__)
#define smartForOn(place, i, n, ...) SMART_FOR(place, true, __host__ __device__, i, n, __VA_ARGS__)
#define smartForOn2D(place, i, j, nx, ny, ...) SMART_FOR2D(place, true, __host__ __device__, i, j, nx, ny, __VA_ARGS__)
