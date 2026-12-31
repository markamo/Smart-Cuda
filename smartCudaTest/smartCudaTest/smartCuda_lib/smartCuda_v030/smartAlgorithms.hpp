/*
 *  SMART CUDA 0.3.5: sums, sorting and other algorithms on whole arrays
 *
 *      double total = smartSum(a);
 *      float low = smartLowest(a), high = smartHighest(a);   // NaN is left out
 *      smartSort(a);                                         // smallest first, NaN last
 *      smartScan(a, out);                                    // running total: a[0], a[0] + a[1], ...
 *      auto big = smartFilter(a, Above{0.5f});               // the elements for which it is true, in the same order
 *
 *      struct Above { float level; smartAnywhere bool operator()(float v) const { return v > level; } };
 *
 *  They run where the data is: with Thrust on the GPU, and on all cores (with OpenMP) for CPU memory.
 *  Without Thrust, or with -DSMART_OWN_ALGORITHMS for the whole program, the GPU uses smartOwnAlgorithms.hpp.
 */

#pragma once

#include "smartMemory.hpp"
#include "smartLaunch.hpp"
#include "smartOwnAlgorithms.hpp"
#include <algorithm>
#include <limits>
#if defined(SMART_CUDA) && !defined(SMART_OWN_ALGORITHMS)
#if __has_include(<thrust/copy.h>) && __has_include(<thrust/count.h>) && __has_include(<thrust/transform_reduce.h>) && __has_include(<thrust/transform_scan.h>)
#define SMART_THRUST
#endif
#endif
#ifdef SMART_THRUST
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>
#elif !defined(SMART_CUDA) && defined(_OPENMP) && defined(__GLIBCXX__)
#include <parallel/algorithm>
#define SMART_PARALLEL_SORT
#endif

SMART_BEGIN

namespace smartDetail
{
	// sums of many small numbers do not fit in their own type
	template <typename T> struct WideOf
	{
		static_assert(std::is_arithmetic<T>::value, "Smart CUDA: this algorithm is only for numbers");
		typedef typename std::conditional<std::is_floating_point<T>::value, double,
			typename std::conditional<std::is_signed<T>::value, long long, unsigned long long>::type>::type type;
	};

	template <typename From, typename To> struct Cast { smartAnywhere To operator()(const From &v) const { return (To)v; } };
	template <typename T> struct Add { smartAnywhere T operator()(const T &a, const T &b) const { return a + b; } };
	template <typename T> struct Lower { smartAnywhere T operator()(const T &a, const T &b) const { return a != a ? b : b != b ? a : b < a ? b : a; } };
	template <typename T> struct Higher { smartAnywhere T operator()(const T &a, const T &b) const { return a != a ? b : b != b ? a : a < b ? b : a; } };
	template <typename T> struct NanLast { bool operator()(const T &a, const T &b) const { return a < b || (b != b && a == a); } };

	template <typename T> smartCompute sameNan(smartView<T, smartWrite> a, T nan)
	{
		smartSize i = smartX();
		if (i < a.size() && a[i] != a[i]) a[i] = nan;
	}

	// result = add(result, change(element)) for all elements
	template <typename R, typename T, typename Change, typename Join>
	R reduceHost(const T *data, smartSize size, R start, const Change &change, const Join &join)
	{
		R results[hostParts];
		inParts(size, [&](int part, smartSize from, smartSize to) {
			R mine = start;
			for (smartSize i = from; i < to; i++) mine = join(mine, change(data[i]));
			results[part] = mine;
		});
		R all = start;
		for (int part = 0; part < partsFor(size); part++) all = join(all, results[part]);
		return all;
	}

#ifdef SMART_THRUST
	// runs work on the GPU of the data, and reports problems as a smartError
	template <typename F> auto withThrust(int device, const char *doing, const F &work) -> decltype(work())
	{
		smartOnDevice on(device);
		try { return work(); }
		catch (const std::exception &e)
		{
			cudaGetLastError(); // reported here
			smartFail("%s failed: %s", doing, e.what());
		}
	}
#endif

	template <typename R, typename T, int location, typename Change, typename Join>
	R reduce(const smartMemory<T, location> &data, R start, const Change &change, const Join &join, const char *doing)
	{
		if (data.size() == 0) return start;
		if constexpr (location == smartUnified) return reduce(asDevice(data), start, change, join, doing);
		beforeReading<location>();
		const typename std::remove_const<T>::type *p = data.data();
#ifdef SMART_CUDA
		if constexpr (location == smartDevice)
#ifdef SMART_THRUST
			return withThrust(data.device(), doing, [&] { return thrust::transform_reduce(thrust::device, p, p + data.size(), change, start, join); });
#else
			return ownReduce(data, start, change, join);
#endif
		else
#endif
		{
			(void)doing;
			return reduceHost(p, data.size(), start, change, join);
		}
	}

	template <typename T, int location, template <typename> class Choose>
	typename std::remove_const<T>::type extreme(const smartMemory<T, location> &data, typename std::remove_const<T>::type start, const char *doing)
	{
		typedef typename std::remove_const<T>::type Value;
		static_assert(std::is_arithmetic<Value>::value, "Smart CUDA: this algorithm is only for numbers");
		if (data.size() == 0) smartFail("%s failed: there are no elements", doing);
		if (std::is_floating_point<Value>::value) start = std::numeric_limits<Value>::quiet_NaN(); // any number replaces it
		return reduce(data, start, Cast<Value, Value>(), Choose<Value>(), doing);
	}
}

// the sum of all elements, 0 if there are none. as a double, or a 64-bit integer for integers
template <typename T, int location>
typename smartDetail::WideOf<typename std::remove_const<T>::type>::type smartSum(const smartMemory<T, location> &data)
{
	typedef typename std::remove_const<T>::type Value;
	typedef typename smartDetail::WideOf<Value>::type Wide;
	return smartDetail::reduce(data, Wide(0), smartDetail::Cast<Value, Wide>(), smartDetail::Add<Wide>(), "adding");
}

// the smallest and the largest element. NaN is left out, unless there is nothing else
template <typename T, int location>
typename std::remove_const<T>::type smartLowest(const smartMemory<T, location> &data)
{
	return smartDetail::extreme<T, location, smartDetail::Lower>(data, std::numeric_limits<typename std::remove_const<T>::type>::max(), "finding the smallest element");
}
template <typename T, int location>
typename std::remove_const<T>::type smartHighest(const smartMemory<T, location> &data)
{
	return smartDetail::extreme<T, location, smartDetail::Higher>(data, std::numeric_limits<typename std::remove_const<T>::type>::lowest(), "finding the largest element");
}

// sorts the array itself, smallest first and NaN last
template <typename T, int location>
void smartSort(const smartMemory<T, location> &data)
{
	static_assert(!std::is_const<T>::value, "Smart CUDA: this memory is read-only");
	static_assert(std::is_arithmetic<T>::value, "Smart CUDA: this algorithm is only for numbers");
	T *p = data.data();
	const smartSize n = data.size();
	if (n < 2) return;
	if constexpr (location == smartUnified) { smartSort(smartDetail::asDevice(data)); smartOnDevice on(data.device()); smartWait(); return; }
	smartDetail::beforeReading<location>();
#ifdef SMART_CUDA
	if constexpr (location == smartDevice)
	{
		// Thrust sorts by the bits, which puts negative NaN first
		if constexpr (std::is_floating_point<T>::value) smartLaunch(smartDetail::sameNan<T>, n, data, std::numeric_limits<T>::quiet_NaN());
#ifdef SMART_THRUST
		smartDetail::withThrust(data.device(), "sorting", [&] { thrust::sort(thrust::device, p, p + n); });
#else
		smartDetail::ownSort(data);
#endif
	}
	else
#endif
	{
#ifdef SMART_PARALLEL_SORT
		__gnu_parallel::sort(p, p + n, smartDetail::NanLast<T>());
#else
		std::sort(p, p + n, smartDetail::NanLast<T>());
#endif
	}
}

// running total: out[i] is the sum of data[0] to data[i], in the type of out. out can be data itself
template <typename T, typename U, int location>
void smartScan(const smartMemory<T, location> &data, const smartMemory<U, location> &out)
{
	typedef typename std::remove_const<T>::type Value;
	static_assert(!std::is_const<U>::value, "Smart CUDA: this memory is read-only");
	static_assert(std::is_arithmetic<Value>::value && std::is_arithmetic<U>::value, "Smart CUDA: this algorithm is only for numbers");
	if constexpr (location == smartUnified) { smartScan(smartDetail::asDevice(data), smartDetail::asDevice(out)); smartOnDevice on(data.device()); smartWait(); return; }
	smartDetail::beforeReading<location>();
	const Value *p = data.data();
	U *q = out.data();
	const smartSize n = data.size();
	if (out.size() != n) smartFail("cannot write the running total of %lld elements to %lld", n, out.size());
	if (n == 0) return;
	const bool same = (const void *)p == (const void *)q && std::is_same<Value, U>::value;
	if (!same && (const char *)p < (const char *)(q + n) && (const char *)q < (const char *)(p + n))
		smartFail("the running total overlaps its input. use the same array, or another one");
	if (location == smartDevice && data.device() != out.device()) smartFail("the running total is on another GPU than its input. copy one of them with =");
#ifdef SMART_CUDA
	if constexpr (location == smartDevice)
#ifdef SMART_THRUST
		smartDetail::withThrust(data.device(), "adding", [&] {
			thrust::transform_inclusive_scan(thrust::device, p, p + n, q, smartDetail::Cast<Value, U>(), smartDetail::Add<U>());
		});
#else
		smartDetail::ownScan(data, out);
#endif
	else
#endif
	{
		// first the sum of each part, then the running total of each part from the end of the one before
		U before[smartDetail::hostParts + 1] = {};
		if (smartDetail::partsFor(n) > 1)
			smartDetail::inParts(n, [&](int part, smartSize from, smartSize to) {
				U sum = 0;
				for (smartSize i = from; i < to; i++) sum += (U)p[i];
				before[part + 1] = sum;
			});
		for (int part = 1; part <= smartDetail::hostParts; part++) before[part] += before[part - 1];
		smartDetail::inParts(n, [&](int part, smartSize from, smartSize to) {
			U sum = before[part];
			for (smartSize i = from; i < to; i++) { sum += (U)p[i]; q[i] = sum; }
		});
	}
}

// a new array with the elements for which wanted(element) is true, in the same order.
// wanted is a struct with a smartAnywhere operator(), or [] __device__ (float v) { ... } with nvcc --extended-lambda
template <typename T, int location, typename Wanted>
[[nodiscard]] smartMemory<typename std::remove_const<T>::type, location> smartFilter(const smartMemory<T, location> &data, const Wanted &wanted)
{
	typedef typename std::remove_const<T>::type Value;
	if constexpr (location == smartUnified)
	{
		smartOnDevice on(data.device());
		auto found = smartFilter(smartDetail::asDevice(data), wanted);
		auto result = smartOwn<Value, smartUnified>(found.size());
		result = found;
		return result;
	}
	smartDetail::beforeReading<location>();
	const Value *p = data.data();
	const smartSize n = data.size();
#ifdef SMART_CUDA
	if constexpr (location == smartDevice)
#ifdef SMART_THRUST
		return smartDetail::withThrust(data.device(), "filtering", [&] {
			auto result = smartOwn<Value>(n == 0 ? 0 : (smartSize)thrust::count_if(thrust::device, p, p + n, wanted));
			if (result.size() > 0) thrust::copy_if(thrust::device, p, p + n, result.data(), wanted);
			return result;
		});
#else
		return smartDetail::ownFilter(data, wanted);
#endif
	else
#endif
	{
		smartSize start[smartDetail::hostParts + 1] = {};
		smartDetail::inParts(n, [&](int part, smartSize from, smartSize to) {
			smartSize count = 0;
			for (smartSize i = from; i < to; i++) if (wanted(p[i])) count++;
			start[part + 1] = count;
		});
		for (int part = 1; part <= smartDetail::hostParts; part++) start[part] += start[part - 1];
		auto result = smartOwn<Value, location>(start[smartDetail::hostParts]);
		Value *q = result.data();
		smartDetail::inParts(n, [&](int part, smartSize from, smartSize to) {
			smartSize at = start[part];
			for (smartSize i = from; i < to; i++) if (wanted(p[i])) q[at++] = p[i];
		});
		return result;
	}
}

SMART_END
