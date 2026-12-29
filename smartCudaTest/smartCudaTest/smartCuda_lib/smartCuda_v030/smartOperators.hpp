/*
 *  SMART CUDA: operators for the stages of a pipeline
 *
 *      p.add("rain", smartOps::average, radar, gauges);           // one value from each layer, for every element
 *      p.add("best", smartOps::fuse, radar, radarError, gauges, gaugeError);
 *      p.add("half", smartOps::scale, soft, 0.5f);                // numbers and knobs come after the layers
 *      p.add("mine", smartCall<myFunction>, soft, lines, 0.5f);    // your own: smartAnywhere float myFunction(float, float, float)
 *
 *  NaN means that a value is missing. average, largest, smallest, first, blend and fuse leave it out.
 */

#pragma once

#include "smartLaunch.hpp"
#include <cmath>
#include <type_traits>

SMART_BEGIN

// how p.resize() finds the new values. smartSmooth: between the old ones, or their average if the layer gets smaller.
// smartNearest: one of the old ones, for classes and masks
enum smartResizing { smartSmooth, smartNearest };

namespace smartDetail
{
	template <typename T> smartAnywhere bool isMissing(const T &v) { return v != v; }
	// whole numbers are averaged as float
	template <typename... A> struct RealOf
	{
		static_assert((std::is_arithmetic<A>::value && ...), "Smart CUDA: this operator works with numbers. for other types, write your own function");
		typedef typename std::common_type<A...>::type Common;
		typedef typename std::conditional<std::is_floating_point<Common>::value, Common, float>::type type;
	};

	struct Sum { template <typename... A> smartAnywhere auto operator()(const A &...a) const { return (a + ...); } };
	struct Product { template <typename... A> smartAnywhere auto operator()(const A &...a) const { return (a * ...); } };
	struct Difference { template <typename A, typename B> smartAnywhere auto operator()(const A &a, const B &b) const { return a - b; } };
	struct Ratio { template <typename A, typename B> smartAnywhere typename RealOf<A, B>::type operator()(const A &a, const B &b) const { typedef typename RealOf<A, B>::type R; return (R)a / (R)b; } };

	struct Average
	{
		template <typename... A> smartAnywhere typename RealOf<A...>::type operator()(const A &...a) const
		{
			typedef typename RealOf<A...>::type R;
			const R v[] = {(R)a...};
			R sum = 0;
			int count = 0;
			for (const R x : v) if (!isMissing(x)) { sum += x; count++; }
			return count > 0 ? sum / count : (R)NAN;
		}
	};
	template <bool largest> struct Extreme
	{
		template <typename... A> smartAnywhere typename std::common_type<A...>::type operator()(const A &...a) const
		{
			typedef typename std::common_type<A...>::type R;
			const R v[] = {(R)a...};
			R best = v[0];
			for (const R x : v) if (isMissing(best) || (largest ? x > best : x < best)) best = x;
			return best;
		}
	};
	struct First
	{
		template <typename... A> smartAnywhere typename std::common_type<A...>::type operator()(const A &...a) const
		{
			typedef typename std::common_type<A...>::type R;
			const R v[] = {(R)a...};
			for (const R x : v) if (!isMissing(x)) return x;
			return v[0];
		}
	};
	struct Pick
	{
		template <typename M, typename V> smartAnywhere V operator()(const M &mask, const V &yes, const V &no) const { return mask != 0 && !isMissing(mask) ? yes : no; }
	};
	// values, then their weights, which are numbers or layers. with one weight less, the last value gets the rest: 1 - the others.
	// the weight of a missing value goes to the others
	struct Blend
	{
		template <typename... A> smartAnywhere typename RealOf<A...>::type operator()(const A &...a) const
		{
			static_assert(sizeof...(A) >= 3, "Smart CUDA: blend needs the layers, and then a weight for each. the last weight can be left out");
			typedef typename RealOf<A...>::type R;
			const R v[] = {(R)a...};
			const int n = (sizeof...(A) + 1) / 2;
			R rest = 1, sum = 0, all = 0, used = 0;
			for (int i = n; i < (int)sizeof...(A); i++) rest -= v[i];
			bool missing = false;
			for (int i = 0; i < n; i++)
			{
				const R weight = n + i < (int)sizeof...(A) ? v[n + i] : rest;
				all += weight;
				if (isMissing(v[i])) missing = true;
				else { sum += v[i] * weight; used += weight; }
			}
			return !missing ? sum : used != 0 ? sum * (all / used) : (R)NAN;
		}
	};
	// value, error, value, error... the errors are standard deviations, and must be independent of each other.
	// the weight is 1 / error^2. it is compared with the smallest error, so very small ones and 0 work too
	template <bool error> struct Fuse
	{
		template <typename... A> smartAnywhere typename RealOf<A...>::type operator()(const A &...a) const
		{
			static_assert(sizeof...(A) >= 2 && sizeof...(A) % 2 == 0, "Smart CUDA: fuse needs value, error, value, error...");
			typedef typename RealOf<A...>::type R;
			const R v[] = {(R)a...};
			const int n = sizeof...(A) / 2;
			R lowest = -1;
			for (int i = 0; i < n; i++) if (valid(v[2 * i], v[2 * i + 1]) && (lowest < 0 || v[2 * i + 1] < lowest)) lowest = v[2 * i + 1];
			if (lowest < 0) return (R)NAN;
			R sum = 0, weights = 0;
			for (int i = 0; i < n; i++)
			{
				if (!valid(v[2 * i], v[2 * i + 1])) continue;
				const R ratio = v[2 * i + 1] == lowest ? (R)1 : lowest / v[2 * i + 1];
				sum += v[2 * i] * ratio * ratio;
				weights += ratio * ratio;
			}
			return error ? lowest / std::sqrt(weights) : sum / weights;
		}
		template <typename R> static smartAnywhere bool valid(R value, R deviation) { return !isMissing(value) && deviation >= 0; }
	};

	struct Scale
	{
		template <typename A, typename B> smartAnywhere auto operator()(const A &a, const B &factor) const { return a * factor; }
		template <typename A, typename B, typename C> smartAnywhere auto operator()(const A &a, const B &factor, const C &offset) const { return a * factor + offset; }
	};
	struct Saxpy { template <typename A, typename B, typename C> smartAnywhere auto operator()(const A &x, const B &y, const C &factor) const { return factor * x + y; } };
	struct Power { template <typename A, typename B> smartAnywhere typename RealOf<A, B>::type operator()(const A &a, const B &exponent) const { typedef typename RealOf<A, B>::type R; return std::pow((R)a, (R)exponent); } };
	struct Absolute { template <typename A> smartAnywhere A operator()(const A &a) const { return a < 0 ? (A)-a : a; } };
	struct Root { template <typename A> smartAnywhere typename RealOf<A>::type operator()(const A &a) const { return std::sqrt((typename RealOf<A>::type)a); } };
	struct Exponential { template <typename A> smartAnywhere typename RealOf<A>::type operator()(const A &a) const { return std::exp((typename RealOf<A>::type)a); } };
	struct Logarithm { template <typename A> smartAnywhere typename RealOf<A>::type operator()(const A &a) const { return std::log((typename RealOf<A>::type)a); } };
	struct Sine { template <typename A> smartAnywhere typename RealOf<A>::type operator()(const A &a) const { return std::sin((typename RealOf<A>::type)a); } };
	struct Cosine { template <typename A> smartAnywhere typename RealOf<A>::type operator()(const A &a) const { return std::cos((typename RealOf<A>::type)a); } };
	struct Limit { template <typename A, typename B, typename C> smartAnywhere A operator()(const A &a, const B &low, const C &high) const { return a < low ? (A)low : a > high ? (A)high : a; } };
	struct Above { template <typename A, typename B> smartAnywhere int operator()(const A &a, const B &level) const { return a > level; } };
	struct Below { template <typename A, typename B> smartAnywhere int operator()(const A &a, const B &level) const { return a < level; } };
	struct Valid { template <typename A> smartAnywhere int operator()(const A &a) const { return !isMissing(a); } };
	template <typename U> struct Convert { template <typename A> smartAnywhere U operator()(const A &a) const { return (U)a; } };

	template <auto function> struct FunctionOf
	{
		template <typename... A> smartAnywhere auto operator()(const A &...a) const -> decltype(function(a...)) { return function(a...); }
	};
}

// a normal smartAnywhere function, to give to a pipeline: p.add("mix", smartCall<mix>, a, b);
template <auto function> inline constexpr smartDetail::FunctionOf<function> smartCall{};

namespace smartOps
{
	// any number of layers
	inline constexpr smartDetail::Sum sum{};
	inline constexpr smartDetail::Product product{};
	inline constexpr smartDetail::Average average{};
	inline constexpr smartDetail::Extreme<true> largest{};
	inline constexpr smartDetail::Extreme<false> smallest{};
	inline constexpr smartDetail::First first{};           // the first one that is not missing
	inline constexpr smartDetail::Blend blend{};           // a, b, weight of a, weight of b. or a, b, w: a * w + b * (1 - w)
	inline constexpr smartDetail::Fuse<false> fuse{};      // a, error of a, b, error of b
	inline constexpr smartDetail::Fuse<true> fuseError{};  // the error that is left
	// two or three
	inline constexpr smartDetail::Difference difference{}; // a - b
	inline constexpr smartDetail::Ratio ratio{};           // a / b
	inline constexpr smartDetail::Pick pick{};             // mask, a, b: a where the mask is not 0
	inline constexpr smartDetail::Saxpy saxpy{};           // x, y, factor: factor * x + y
	// one
	inline constexpr smartDetail::Absolute abs{};
	inline constexpr smartDetail::Root sqrt{};
	inline constexpr smartDetail::Exponential exp{};
	inline constexpr smartDetail::Logarithm log{};
	inline constexpr smartDetail::Sine sin{};
	inline constexpr smartDetail::Cosine cos{};
	// one, and numbers
	inline constexpr smartDetail::Power pow{};             // a to the power of a number, or of another layer
	inline constexpr smartDetail::Scale scale{};           // a * factor, or a * factor + offset
	inline constexpr smartDetail::Limit limit{};           // between low and high
	inline constexpr smartDetail::Above above{};           // 1 where a > level, else 0
	inline constexpr smartDetail::Below below{};
	inline constexpr smartDetail::Valid valid{};           // 0 where a value is missing
	template <typename U> inline constexpr smartDetail::Convert<U> convert{};
}

namespace smartDetail
{
	// a function with the numbers that follow the values of the layers
	template <typename F, typename... E> struct Bound;
	template <typename F> struct Bound<F>
	{
		F function;
		explicit Bound(const F &f) : function(f) {}
		template <typename... A> smartAnywhere auto call(const A &...a) const { return function(a...); }
	};
	template <typename F, typename E, typename... Rest> struct Bound<F, E, Rest...>
	{
		E number;
		Bound<F, Rest...> rest;
		Bound(const F &f, const E &e, const Rest &...r) : number(e), rest(f, r...) {}
		template <typename... A> smartAnywhere auto call(const A &...a) const { return rest.call(a..., number); }
	};

	// a layer with one element is used everywhere
	template <typename Out, typename Function, typename... In>
	smartCompute elementsKernel(smartView<Out, smartWrite> out, Function function, smartView<In>... in)
	{
		const smartSize i = smartX();
		if (i < out.size()) out[i] = (Out)function.call(in[in.size() == 1 ? 0 : i]...);
	}

	// matrices: x is the column, y is the row. z and w are more of them
	template <typename T>
	smartCompute multiplyKernel(smartView<T> a, smartView<T> b, smartView<T, smartWrite> out, bool vector)
	{
		smartSize i = smartX();
		if (i >= out.size()) return;
		T &result = out[i];
		smartSize x = i % out.sizeX(); i /= out.sizeX();
		smartSize y = i % out.sizeY(); i /= out.sizeY();
		const smartSize z = i % out.sizeZ(), w = i / out.sizeZ();
		if (vector) { y = x; x = 0; } // the result has one column, written as a 1D array
		const T *row = &a(0, y, a.sizeZ() == 1 ? 0 : z, a.sizeW() == 1 ? 0 : w);
		const T *column = &b(vector ? 0 : x, 0, b.sizeZ() == 1 ? 0 : z, b.sizeW() == 1 ? 0 : w);
		const smartSize step = vector ? 1 : b.sizeX(), n = a.sizeX();
		T sum = 0;
		for (smartSize k = 0; k < n; k++, column += step) sum += row[k] * *column;
		result = sum;
	}
	template <typename T>
	smartCompute transposeKernel(smartView<T> in, smartView<T, smartWrite> out)
	{
		smartSize i = smartX();
		if (i >= out.size()) return;
		T &result = out[i];
		const smartSize x = i % out.sizeX(); i /= out.sizeX();
		const smartSize y = i % out.sizeY(); i /= out.sizeY();
		result = in(y, x, i % out.sizeZ(), i / out.sizeZ());
	}
	// sums in several rounds: each element of out is the sum of every out.size()-th element
	template <typename T, typename S>
	smartCompute dotKernel(smartView<T> a, smartView<T> b, smartView<S, smartWrite> out)
	{
		const smartSize i = smartX();
		if (i >= out.size()) return;
		S sum = 0;
		for (smartSize k = i; k < a.size(); k += out.size()) sum += (S)a[k] * (S)b[k];
		out[i] = sum;
	}
	template <typename S, typename Out>
	smartCompute addUpKernel(smartView<S> in, smartView<Out, smartWrite> out)
	{
		const smartSize i = smartX();
		if (i >= out.size()) return;
		S sum = 0;
		for (smartSize k = i; k < in.size(); k += out.size()) sum += in[k];
		out[i] = (Out)sum;
	}

	// puts an array into a larger one, starting at this position in one direction
	template <typename T>
	smartCompute placeKernel(smartView<T> in, smartView<T, smartWrite> out, int direction, smartSize start)
	{
		smartSize i = smartX();
		if (i >= in.size()) return;
		const T value = in[i];
		smartSize at[4];
		at[0] = i % in.sizeX(); i /= in.sizeX();
		at[1] = i % in.sizeY(); i /= in.sizeY();
		at[2] = i % in.sizeZ(); i /= in.sizeZ();
		at[3] = i;
		at[direction] += start;
		out(at[0], at[1], at[2], at[3]) = value;
	}

	// which old elements make the new element i, in one direction
	struct Reach
	{
		smartSize first, count, size;
		double from, to, share;
		int kind; // 0: one element, 1: between two, 2: the average of several
		smartAnywhere Reach(smartSize i, smartSize before, smartSize now, bool nearest) : first(i), count(1), size(before), from(0), to(0), share(0), kind(0)
		{
			if (before == now) return;
			const double step = (double)before / now;
			if (nearest) { first = (smartSize)((i + 0.5) * step); if (first >= before) first = before - 1; }
			else if (before < now)
			{
				const double x = (i + 0.5) * step - 0.5, down = std::floor(x);
				kind = 1; first = (smartSize)down; share = x - down; count = 2;
			}
			else
			{
				kind = 2; from = i * step; to = (i + 1) * step;
				first = (smartSize)from;
				count = (smartSize)std::ceil(to) - first;
				if (first + count > before) count = before - first;
			}
		}
		smartAnywhere smartSize index(smartSize k) const { const smartSize x = first + k; return x < 0 ? 0 : x >= size ? size - 1 : x; }
		smartAnywhere double weight(smartSize k) const
		{
			if (kind == 0) return 1;
			if (kind == 1) return k == 0 ? 1 - share : share;
			const double low = (double)(first + k), high = low + 1;
			const double w = (high < to ? high : to) - (low > from ? low : from);
			return w > 1e-9 ? w : 0;
		}
	};
	template <typename T>
	smartCompute resizeKernel(smartView<T> in, smartView<T, smartWrite> out, bool nearest)
	{
		smartSize i = smartX();
		if (i >= out.size()) return;
		T &result = out[i];
		const Reach x(i % out.sizeX(), in.sizeX(), out.sizeX(), nearest); i /= out.sizeX();
		const Reach y(i % out.sizeY(), in.sizeY(), out.sizeY(), nearest); i /= out.sizeY();
		const Reach z(i % out.sizeZ(), in.sizeZ(), out.sizeZ(), nearest); i /= out.sizeZ();
		const Reach w(i, in.sizeW(), out.sizeW(), nearest);
		if constexpr (std::is_arithmetic<T>::value)
		{
			if (!nearest)
			{
				double sum = 0, weights = 0;
				for (smartSize d = 0; d < w.count; d++) for (smartSize c = 0; c < z.count; c++) for (smartSize b = 0; b < y.count; b++) for (smartSize a = 0; a < x.count; a++)
				{
					const double share = x.weight(a) * y.weight(b) * z.weight(c) * w.weight(d);
					const T v = in(x.index(a), y.index(b), z.index(c), w.index(d));
					if (share > 0 && !isMissing(v)) { sum += share * (double)+v; weights += share; }
				}
				if constexpr (std::is_integral<T>::value) result = (T)std::floor(sum / weights + 0.5);
				else result = weights > 0 ? (T)(sum / weights) : (T)NAN;
				return;
			}
		}
		result = in(x.first, y.first, z.first, w.first);
	}
}

SMART_END
