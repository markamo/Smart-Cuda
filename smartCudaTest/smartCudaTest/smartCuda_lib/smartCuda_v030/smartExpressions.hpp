/*
 *  SMART CUDA 0.3: calculating with whole arrays, element by element
 *
 *      c = a + 2 * b;                              // one kernel, without arrays in between
 *      a += b;
 *      chosen = size > 10 && brightness > 0.5f;    // 0 or 1 for each element
 *      smartMemory<float> d = a - b;               // new memory
 *
 *  + - * / and - a, += -= *= /=, < > <= >= == !=, && || !
 *  for arrays of the same shape, and numbers on either side. a * b is not the product of two matrices.
 *
 *  a + 2 * b does no work: it is a description, and = runs it. so it cannot be kept with auto: write the type, as for d.
 *
 *  a function or lambda that returns a + b needs the type smartMemory<float> too, not auto: its arrays are gone when it ends.
 *
 *  Copyright (c) 2013-2026 Mark Amo-Boateng. MIT License, see LICENSE.
 */

#pragma once

#include "smartLaunch.hpp"
#include <type_traits>
#include <utility>

SMART_BEGIN

namespace smartDetail
{
	enum { forGpu = 1, forCpu = 2 }; // who can read all arrays of an expression

	// ---- the parts of an expression: each can calculate one element

	template <typename T> struct ArrayPart
	{
		typedef T Type;
		const T *p;
		smartAnywhere T at(smartSize i) const { return p[i]; }
		// is some of its memory written before it is read? the same place is fine
		bool disturbed(const void *from, const void *to, size_t bytes, smartSize n) const { return !(p == from && sizeof(T) == bytes) && (const char *)p < (const char *)to && (const char *)from < (const char *)(p + n); }
	};
	template <typename T> struct NumberPart
	{
		typedef T Type;
		T v;
		smartAnywhere T at(smartSize) const { return v; }
		bool disturbed(const void *, const void *, size_t, smartSize) const { return false; }
	};
	struct Both { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a != 0 && b != 0; } };
	struct Either { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a != 0 || b != 0; } };
	template <typename Op, typename A, typename B> struct PairPart
	{
		A a; B b;
		typedef decltype(Op::of(typename A::Type(), typename B::Type())) Type;
		smartAnywhere Type at(smartSize i) const
		{
			// as in a loop, the right side is only calculated if it matters: b != 0 && a / b > 3
			if constexpr (std::is_same<Op, Both>::value) return a.at(i) != 0 && b.at(i) != 0;
			else if constexpr (std::is_same<Op, Either>::value) return a.at(i) != 0 || b.at(i) != 0;
			else return Op::of(a.at(i), b.at(i));
		}
		bool disturbed(const void *from, const void *to, size_t bytes, smartSize n) const { return a.disturbed(from, to, bytes, n) || b.disturbed(from, to, bytes, n); }
	};
	template <typename Op, typename A> struct SinglePart
	{
		A a;
		typedef decltype(Op::of(typename A::Type())) Type;
		smartAnywhere Type at(smartSize i) const { return Op::of(a.at(i)); }
		bool disturbed(const void *from, const void *to, size_t bytes, smartSize n) const { return a.disturbed(from, to, bytes, n); }
	};
	struct Plus { template <typename A, typename B> smartAnywhere static auto of(A a, B b) { return a + b; } };
	struct Minus { template <typename A, typename B> smartAnywhere static auto of(A a, B b) { return a - b; } };
	struct Times { template <typename A, typename B> smartAnywhere static auto of(A a, B b) { return a * b; } };
	struct Divided { template <typename A, typename B> smartAnywhere static auto of(A a, B b) { return a / b; } };
	struct Less { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a < b; } };
	struct More { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a > b; } };
	struct LessOrEqual { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a <= b; } };
	struct MoreOrEqual { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a >= b; } };
	struct Equal { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a == b; } };
	struct NotEqual { template <typename A, typename B> smartAnywhere static bool of(A a, B b) { return a != b; } };
	struct Negative { template <typename A> smartAnywhere static auto of(A a) { return -a; } };
	struct Not { template <typename A> smartAnywhere static bool of(A a) { return a == 0; } };

	template <typename T, typename Part>
	smartCompute calculate(T *out, Part part, smartSize n)
	{
		const smartSize i = smartX();
		if (i < n) out[i] = (T)part.at(i);
	}

	template <typename A> struct IsArray : std::false_type {};
	template <typename T, int location> struct IsArray<smartMemory<T, location>> : std::true_type {};
	template <typename A> struct IsExpression : std::false_type {};
	template <typename P, int places> struct IsExpression<smartExpression<P, places>> : std::true_type {};
	template <typename A> using Plain = typename std::decay<A>::type;
	template <typename A> constexpr bool isWhole = IsArray<Plain<A>>::value || IsExpression<Plain<A>>::value;
	template <typename A> constexpr bool isPart = isWhole<A> || std::is_arithmetic<Plain<A>>::value;
	template <typename A, typename B> using Together2 = typename std::enable_if<(isWhole<A> || isWhole<B>) && isPart<A> && isPart<B>>::type;
}

// what a + b is until = runs it. it points to the memory of a and b
template <typename Part, int places>
class [[nodiscard]] smartExpression
{
	Part part;
	smartSize n[4];
	int gpu;     // that holds its arrays. -1: any
	bool shared; // has pinned or unified memory, which other GPUs and the CPU can use too

	template <typename P, int l> friend class smartExpression;
	friend struct smartExpressionMaker;
	template <typename T, int location> friend class smartMemory;
	smartExpression(const Part &_part, const smartSize *_n, int _gpu, bool _shared) : part(_part), n{_n[0], _n[1], _n[2], _n[3]}, gpu(_gpu), shared(_shared) {}

	// only for =, which does not take an expression that was kept
	template <typename T, int location> void into(const smartMemory<T, location> &out) const
	{
		static_assert(std::is_arithmetic<T>::value, "Smart CUDA: operators work with numbers, not with types such as float3");
		const bool onGpu = location == smartDevice || (location == smartUnified && (places & smartDetail::forGpu) != 0) || (places & smartDetail::forCpu) == 0;
		static_assert(location != smartDevice || (places & smartDetail::forGpu) != 0, "Smart CUDA: this expression has CPU memory, and its result is on the GPU. copy the array to the GPU first, with =");
		static_assert(location != smartHost || (places & smartDetail::forCpu) != 0, "Smart CUDA: this expression has GPU memory, and its result is on the CPU. calculate on the GPU, and copy the result with =");
		if (out.sizeX() != n[0] || out.sizeY() != n[1] || out.sizeZ() != n[2] || out.sizeW() != n[3])
			smartFail("the result of these operators has the shape %lld x %lld x %lld x %lld, and does not fit into %lld x %lld x %lld x %lld", n[0], n[1], n[2], n[3], out.sizeX(), out.sizeY(), out.sizeZ(), out.sizeW());
		if (size() == 0) return;
		const bool anyShared = shared || location == smartPinnedHost || location == smartUnified;
		const int here = onGpu || anyShared ? smartCurrentDevice() : 0, run = location == smartDevice ? out.device() : gpu >= 0 ? gpu : here;
		if (part.disturbed(out.data(), out.data() + size(), sizeof(T), size())) // overlapping slices
		{
			if constexpr (location == smartHost) // no GPU has to do with it
			{
				auto between = smartOwn<T, location>(n[0], n[1], n[2], n[3]);
				into(between);
				memcpy(out.data(), between.data(), (size_t)size() * sizeof(T));
			}
			else
			{
				smartOnDevice on(run);
				auto between = smartOwn<T, location>(n[0], n[1], n[2], n[3]);
				into(between);
				if (location != smartDevice) smartWait();
				out.borrow() = between;
				if (anyShared && run != here) smartWait();
			}
			return;
		}
		if constexpr (onGpu)
		{
			if (location == smartDevice && gpu >= 0 && gpu != out.device()) smartFail("the arrays of these operators are on GPU %d, and the result is on GPU %d. copy them to one GPU with =", gpu, out.device());
			smartOnDevice on(run);
			if (anyShared) smartDetail::waitForOtherDevices(); // one of them can still write it
			smartLaunch((smartDetail::calculate<T, Part>), size(), out.data(), part, size());
			if (anyShared && run != here) smartWait(); // what comes next only waits for the current GPU
		}
		else
		{
			if (anyShared) { smartWait(); smartDetail::waitForOtherDevices(); } // a kernel can still use it
			T *to = out.data();
			const Part &from = part;
			const long long count = size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count > 100000)
#endif
			for (long long i = 0; i < count; i++) to[i] = (T)from.at(i);
		}
	}

public:
	typedef typename Part::Type Type;
	smartExpression(const smartExpression &) = delete;
	smartExpression &operator=(const smartExpression &) = delete;

	smartSize size() const { return n[0] * n[1] * n[2] * n[3]; }
	const smartSize *sizes() const { return n; }
	int device() const { return gpu; }

	template <typename T = Type> explicit operator bool() const
	{
		static_assert(sizeof(T) == 0, "Smart CUDA: a == b compares each element, so it is not one yes or no. to compare whole arrays: a.toVector() == b.toVector(), or bench.check(a, b)");
		return false;
	}
};

struct smartExpressionMaker // of the operators below
{
	template <typename T, int location> static auto of(const smartMemory<T, location> &a)
	{
		typedef typename std::remove_const<T>::type Value;
		static_assert(std::is_arithmetic<Value>::value, "Smart CUDA: operators work with numbers, not with types such as float3");
		const smartSize n[4] = {a.sizeX(), a.sizeY(), a.sizeZ(), a.sizeW()};
		constexpr int places = location == smartHost ? smartDetail::forCpu : location == smartDevice ? smartDetail::forGpu : smartDetail::forCpu | smartDetail::forGpu;
		return smartExpression<smartDetail::ArrayPart<Value>, places>({a.data()}, n, location == smartDevice && a.data() != NULL ? a.device() : -1, location == smartPinnedHost || location == smartUnified);
	}
	template <typename P, int places> static smartExpression<P, places> of(const smartExpression<P, places> &e) { return smartExpression<P, places>(e.part, e.n, e.gpu, e.shared); }

	// a number takes the type of an array with a floating point type: a * 2.0 stays float
	template <typename Other, typename S> static auto number(S v)
	{
		typedef typename std::conditional<std::is_floating_point<Other>::value, Other, S>::type T;
		return smartDetail::NumberPart<T>{(T)v};
	}
	// auto r = a + b; r is no array, and may point to memory that is gone
	template <typename A> static constexpr void check()
	{
		static_assert(!(smartDetail::IsExpression<smartDetail::Plain<A>>::value && std::is_lvalue_reference<A>::value), "Smart CUDA: the result of an operator cannot be kept with auto. write smartMemory<float> r = a + b;");
	}
	template <typename Op, typename A, typename B> static auto pair(A &&a, B &&b)
	{
		check<A>(); check<B>();
		if constexpr (!smartDetail::isWhole<B>)
		{
			auto x = of(a);
			auto y = number<typename decltype(x)::Type>(b);
			return smartExpression<smartDetail::PairPart<Op, decltype(x.part), decltype(y)>, placesOf(&x)>({x.part, y}, x.n, x.gpu, x.shared);
		}
		else if constexpr (!smartDetail::isWhole<A>)
		{
			auto y = of(b);
			auto x = number<typename decltype(y)::Type>(a);
			return smartExpression<smartDetail::PairPart<Op, decltype(x), decltype(y.part)>, placesOf(&y)>({x, y.part}, y.n, y.gpu, y.shared);
		}
		else
		{
			auto x = of(a);
			auto y = of(b);
			constexpr int places = placesOf((decltype(x) *)NULL) & placesOf((decltype(y) *)NULL);
			static_assert(places != 0, "Smart CUDA: one array is on the CPU and the other on the GPU. copy one of them first, with =");
			for (int k = 0; k < 4; k++) if (x.n[k] != y.n[k])
				smartFail("operators need arrays of the same shape, not %lld x %lld x %lld x %lld and %lld x %lld x %lld x %lld", x.n[0], x.n[1], x.n[2], x.n[3], y.n[0], y.n[1], y.n[2], y.n[3]);
			if (x.gpu >= 0 && y.gpu >= 0 && x.gpu != y.gpu) smartFail("the arrays of these operators are on different GPUs (%d and %d). copy them to one GPU with =", x.gpu, y.gpu);
			return smartExpression<smartDetail::PairPart<Op, decltype(x.part), decltype(y.part)>, places>({x.part, y.part}, x.n, x.gpu >= 0 ? x.gpu : y.gpu, x.shared || y.shared);
		}
	}
	template <typename Op, typename A> static auto single(A &&a)
	{
		check<A>();
		auto x = of(a);
		return smartExpression<smartDetail::SinglePart<Op, decltype(x.part)>, placesOf((decltype(x) *)NULL)>({x.part}, x.n, x.gpu, x.shared);
	}
	template <typename P, int places> static constexpr int placesOf(const smartExpression<P, places> *) { return places; }
};

#define SMART_PAIR(sign, Op) \
	template <typename A, typename B, typename = smartDetail::Together2<A, B>> \
	auto operator sign(A &&a, B &&b) { return smartExpressionMaker::pair<smartDetail::Op>(std::forward<A>(a), std::forward<B>(b)); }
SMART_PAIR(+, Plus)
SMART_PAIR(-, Minus)
SMART_PAIR(*, Times)
SMART_PAIR(/, Divided)
SMART_PAIR(<, Less)
SMART_PAIR(>, More)
SMART_PAIR(<=, LessOrEqual)
SMART_PAIR(>=, MoreOrEqual)
SMART_PAIR(==, Equal)
SMART_PAIR(!=, NotEqual)
SMART_PAIR(&&, Both)
SMART_PAIR(||, Either)
#undef SMART_PAIR
template <typename A, typename = typename std::enable_if<smartDetail::isWhole<A>>::type>
auto operator-(A &&a) { return smartExpressionMaker::single<smartDetail::Negative>(std::forward<A>(a)); }
template <typename A, typename = typename std::enable_if<smartDetail::isWhole<A>>::type>
auto operator!(A &&a) { return smartExpressionMaker::single<smartDetail::Not>(std::forward<A>(a)); }

SMART_END
