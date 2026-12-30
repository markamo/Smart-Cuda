/*
 *  SMART CUDA 0.3.3: algorithms without Thrust. Included by smartAlgorithms.hpp
 *
 *  They are the backup for places where Thrust does not exist or does not compile. Thrust is faster.
 *  They only use smartLaunch, smartView and smartX(): no shared memory, atomics or barriers, so that they can
 *  run on every target. Each thread works on a group of elements, one after the other.
 *
 *  To use them instead of Thrust, define SMART_OWN_ALGORITHMS for the whole program (-DSMART_OWN_ALGORITHMS).
 */

#pragma once

#include "smartMemory.hpp"
#include "smartLaunch.hpp"

SMART_BEGIN

namespace smartDetail
{
	inline smartSize groupsFor(smartSize n, smartSize group) { return (n + group - 1) / group; }

	////////////////////////////////////////////////////////////////////////////
	// sums and extremes: each thread joins a group, until one value is left.
	// the elements of a group are spread out, so that neighbouring threads read neighbouring elements

	template <typename R, typename T, typename Change, typename Join>
	smartCompute joinGroups(smartView<T> in, smartView<R, smartWrite> out, R start, Change change, Join join)
	{
		const smartSize i = smartX();
		if (i >= out.size()) return;
		R mine = start;
		for (smartSize k = i; k < in.size(); k += out.size()) mine = join(mine, change(in[k]));
		out[i] = mine;
	}
	template <typename R> struct Keep { smartAnywhere R operator()(const R &v) const { return v; } };

	// start must not change anything when it is joined: 0 for a sum
	template <typename R, typename T, typename Change, typename Join>
	R ownReduce(const smartMemory<T> &data, R start, const Change &change, const Join &join)
	{
		typedef typename std::remove_const<T>::type Value;
		if (data.size() == 0) return start;
		smartOnDevice on(data.device());
		auto results = smartOwn<R>(groupsFor(data.size(), 256));
		smartLaunch((joinGroups<R, Value, Change, Join>), results.size(), data, results, start, change, join);
		while (results.size() > 1)
		{
			auto next = smartOwn<R>(groupsFor(results.size(), 256));
			smartLaunch((joinGroups<R, R, Keep<R>, Join>), next.size(), results, next, start, Keep<R>(), join);
			swap(results, next);
		}
		return results.get(0);
	}

	////////////////////////////////////////////////////////////////////////////
	// running total: the total of each group, the running total of those, and then each group from there

	const smartSize scanGroup = 8;
	// the + in (U)+in[i] makes an int of a short first: CuMetal 0.9.5 loses the minus sign from short to double

	template <typename T, typename U>
	smartCompute addGroups(smartView<T> in, smartView<U, smartWrite> totals)
	{
		const smartSize g = smartX();
		if (g >= totals.size()) return;
		const smartSize end = (g + 1) * scanGroup < in.size() ? (g + 1) * scanGroup : in.size();
		U sum = 0;
		for (smartSize i = g * scanGroup; i < end; i++) sum += (U)+in[i];
		totals[g] = sum;
	}
	// before has the running total of the groups. in and out can be the same array
	template <typename T, typename U>
	smartCompute scanGroups(smartView<T> in, smartView<U> before, smartView<U, smartWrite> out)
	{
		const smartSize g = smartX();
		if (g >= before.size()) return;
		const smartSize end = (g + 1) * scanGroup < in.size() ? (g + 1) * scanGroup : in.size();
		U sum = g > 0 ? before[g - 1] : U(0);
		for (smartSize i = g * scanGroup; i < end; i++) { sum += (U)+in[i]; out[i] = sum; }
	}
	template <typename T, typename U> void ownScan(const smartMemory<T> &data, const smartMemory<U> &out)
	{
		typedef typename std::remove_const<T>::type Value;
		if (data.size() == 0) return;
		smartOnDevice on(data.device());
		auto totals = smartOwn<U>(groupsFor(data.size(), scanGroup));
		if (totals.size() > 1) // the first group needs no total
		{
			smartLaunch((addGroups<Value, U>), totals.size(), data, totals);
			ownScan(totals, totals);
		}
		smartLaunch((scanGroups<Value, U>), totals.size(), data, totals, out);
	}

	////////////////////////////////////////////////////////////////////////////
	// filter: count in each group, the running total says where each group writes

	const smartSize filterGroup = 16;

	template <typename T, typename Wanted>
	smartCompute countWanted(smartView<T> in, smartView<smartSize, smartWrite> counts, Wanted wanted)
	{
		const smartSize g = smartX();
		if (g >= counts.size()) return;
		const smartSize end = (g + 1) * filterGroup < in.size() ? (g + 1) * filterGroup : in.size();
		smartSize count = 0;
		for (smartSize i = g * filterGroup; i < end; i++) if (wanted(in[i])) count++;
		counts[g] = count;
	}
	template <typename T, typename Wanted>
	smartCompute writeWanted(smartView<T> in, smartView<smartSize> ends, smartView<T, smartWrite> out, Wanted wanted)
	{
		const smartSize g = smartX();
		if (g >= ends.size()) return;
		smartSize at = g > 0 ? ends[g - 1] : 0;
		const smartSize last = ends[g];
		for (smartSize i = g * filterGroup; at < last; i++) if (wanted(in[i])) out[at++] = in[i];
	}
	template <typename T, typename Wanted>
	smartMemory<typename std::remove_const<T>::type> ownFilter(const smartMemory<T> &data, const Wanted &wanted)
	{
		typedef typename std::remove_const<T>::type Value;
		if (data.size() == 0) return smartOwn<Value>(0);
		smartOnDevice on(data.device());
		auto ends = smartOwn<smartSize>(groupsFor(data.size(), filterGroup));
		smartLaunch((countWanted<Value, Wanted>), ends.size(), data, ends, wanted);
		ownScan(ends, ends);
		auto result = smartOwn<Value>(ends.get(ends.size() - 1));
		if (result.size() > 0) smartLaunch((writeWanted<Value, Wanted>), ends.size(), data, ends, result, wanted);
		return result;
	}

	////////////////////////////////////////////////////////////////////////////
	// radix sort: for 4 bits at a time, from the lowest, count each digit in each group. the running total of the
	// counts says where each group writes its elements with that digit. equal digits keep their order

	const smartSize sortGroup = 128;
	const int sortBits = 4, sortDigits = 1 << sortBits;

	template <size_t bytes> struct BitsOf;
	template <> struct BitsOf<1> { typedef unsigned char type; };
	template <> struct BitsOf<2> { typedef unsigned short type; };
	template <> struct BitsOf<4> { typedef unsigned int type; };
	template <> struct BitsOf<8> { typedef unsigned long long type; };

	// 4 bits of a number, changed so that a larger number always has larger bits
	template <typename T> smartAnywhere int digitOf(T v, int shift)
	{
		typedef typename BitsOf<sizeof(T)>::type Bits;
		const Bits top = (Bits)((Bits)1 << (sizeof(T) * 8 - 1));
		if (v == T(0)) v = T(0); // -0 and 0 are equal
		Bits bits;
		memcpy(&bits, &v, sizeof(T));
		if (std::is_floating_point<T>::value) bits = (Bits)(bits & top ? ~bits : bits | top);
		else if (std::is_signed<T>::value) bits = (Bits)(bits ^ top);
		return (int)((bits >> shift) & (sortDigits - 1));
	}
	// counts has one row for each digit, and one column for each group
	template <typename T, typename Count>
	smartCompute countDigits(smartView<T> in, smartView<Count, smartWrite> counts, int shift)
	{
		const smartSize g = smartX();
		if (g >= counts.sizeX()) return;
		const smartSize end = (g + 1) * sortGroup < in.size() ? (g + 1) * sortGroup : in.size();
		int mine[sortDigits];
		for (int d = 0; d < sortDigits; d++) mine[d] = 0;
		for (smartSize i = g * sortGroup; i < end; i++) mine[digitOf(in[i], shift)]++;
		for (int d = 0; d < sortDigits; d++) counts(g, d) = (Count)mine[d];
	}
	template <typename T, typename Count>
	smartCompute moveDigits(smartView<T> in, smartView<Count> ends, smartView<T, smartWrite> out, int shift)
	{
		const smartSize g = smartX();
		if (g >= ends.sizeX()) return;
		const smartSize end = (g + 1) * sortGroup < in.size() ? (g + 1) * sortGroup : in.size();
		Count at[sortDigits];
		for (int d = 0; d < sortDigits; d++) { const smartSize k = g + ends.sizeX() * d; at[d] = k > 0 ? ends[k - 1] : Count(0); }
		for (smartSize i = g * sortGroup; i < end; i++) { const T v = in[i]; out[at[digitOf(v, shift)]++] = v; }
	}
	template <typename Count, typename T> void sortWith(const smartMemory<T> &data)
	{
		const smartSize n = data.size();
		smartMemory<T> a(data.data(), n, 1, 1, 1, data.device()); // the same memory, as one row
		auto b = smartOwn<T>(n);
		auto counts = smartOwn<Count>(groupsFor(n, sortGroup), sortDigits);
		for (int shift = 0; shift < (int)sizeof(T) * 8; shift += 2 * sortBits) // there and back, so the result ends in data
		{
			smartLaunch((countDigits<T, Count>), counts.sizeX(), a, counts, shift);
			ownScan(counts, counts);
			smartLaunch((moveDigits<T, Count>), counts.sizeX(), a, counts, b, shift);
			smartLaunch((countDigits<T, Count>), counts.sizeX(), b, counts, shift + sortBits);
			ownScan(counts, counts);
			smartLaunch((moveDigits<T, Count>), counts.sizeX(), b, counts, a, shift + sortBits);
		}
	}
	// NaN must have the same bits everywhere, without a minus: see sameNan
	template <typename T> void ownSort(const smartMemory<T> &data)
	{
		if (data.size() < 2) return;
		smartOnDevice on(data.device());
		if (data.size() < 4000000000LL) sortWith<unsigned int>(data);
		else sortWith<smartSize>(data);
	}
}

SMART_END
