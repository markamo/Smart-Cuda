/*
 *  SMART CUDA 0.3.5: measuring time
 *
 *      smartTimer timer;                    // starts now
 *      ...any work, on the CPU or the GPU...
 *      timer.print("my work");              // waits for the GPU, and prints the time
 *
 *      smartLabel label("blur");            // names everything until the end of the scope in NVIDIA Nsight
 *
 *      smartBenchmark bench("blur, 1024 x 1024");
 *      bench.add("before", [&] { ... });    // each must do the same work every time it is called
 *      bench.add("after", [&] { ... });
 *      bench.run();                         // many rounds, in which they take turns
 *      bench.check(before, after, 1e-5);    // are the results the same?
 *      bench.print();
 *      bench.save("report.csv");
 */

#pragma once

#include "smartMemory.hpp"
#include <math.h>
#include <time.h>
#include <type_traits>

SMART_BEGIN

namespace smartDetail
{
	// how far apart are two values of one type? 0 only if they are the same, or both NaN. NaN if one of them is.
	// whole numbers are not converted first: as double, 2^53 and 2^53 + 1 would be the same
	template <typename T> smartAnywhere double apart(T a, T b)
	{
		if constexpr (std::is_integral<T>::value) return (double)(a > b ? (unsigned long long)a - (unsigned long long)b : (unsigned long long)b - (unsigned long long)a);
		else if constexpr (sizeof(T) > sizeof(double)) // long double, on the CPU
		{
			if (a == b || (a != a && b != b)) return 0;
			const double d = (double)(a > b ? a - b : b - a);
			return d == 0 ? 4.9406564584124654e-324 : d; // it has smaller ones than double
		}
		else return a == b || (a != a && b != b) ? 0 : fabs((double)a - (double)b);
	}

	// the sum of a few numbers, without losing anything on the way (Shewchuk 1997). its sign is exact.
	// Real is double, or long double if one of the numbers is
	template <typename Real> struct ExactSum
	{
		Real parts[12];
		int count = 0;
		void addPart(Real x)
		{
			int kept = 0;
			for (int i = 0; i < count; i++)
			{
				const Real sum = x + parts[i], back = sum - x, rest = (x - (sum - back)) + (parts[i] - back);
				if (rest != 0) parts[kept++] = rest;
				x = sum;
			}
			if (x != 0) parts[kept++] = x;
			count = kept;
		}
		// any number that is not NaN or infinite. a 64-bit one does not fit into one double, but into two
		template <typename T> void add(T value, int sign)
		{
			if constexpr (std::is_integral<T>::value)
			{
				typedef typename std::conditional<std::is_signed<T>::value, long long, unsigned long long>::type Wide;
				const Wide wide = (Wide)value, low = (Wide)((unsigned long long)wide & 0xffffffffULL);
				addPart(sign * (Real)(wide - low));
				addPart(sign * (Real)low);
			}
			else addPart(sign * (Real)value);
		}
		int sign() const { return count == 0 ? 0 : parts[count - 1] > 0 ? 1 : -1; } // the last part is larger than all others together
		Real total() const { Real t = 0; for (int i = 0; i < count; i++) t += parts[i]; return t; } // from small to large
	};
	// two results of any types: are they the same, up to the tolerance? decided before anything is rounded.
	// gap is how far they are apart, to show it: 0 only if they are the same, infinite if only one is NaN or infinite, or if it is too large for double
	template <typename T, typename U> bool closeEnough(T a, U b, double tolerance, double &gap)
	{
		typedef typename std::conditional<(std::is_floating_point<T>::value && sizeof(T) > sizeof(double)) || (std::is_floating_point<U>::value && sizeof(U) > sizeof(double)), long double, double>::type Real;
		const Real x = (Real)a, y = (Real)b;
		gap = 0;
		if (x != x && y != y) return true;
		const Real d = x > y ? x - y : y - x;
		if (!(d < INFINITY)) // NaN, infinite, or too far apart for this type
		{
			if (x == y) return true;
			gap = INFINITY;
			return d == d && tolerance == INFINITY;
		}
		constexpr bool small = (!std::is_integral<T>::value || sizeof(T) <= 4) && (!std::is_integral<U>::value || sizeof(U) <= 4) && sizeof(T) <= 8 && sizeof(U) <= 8;
		if (small) // both are exact as double. only close to the tolerance can the difference be on the wrong side of it
		{
			gap = (double)d;
			if (d == 0) return true;
			if (d > tolerance * (1 + 1e-15)) return false;
			if (d < tolerance * (1 - 1e-15)) return true;
		}
		ExactSum<Real> exact;
		exact.add(a, 1);
		exact.add(b, -1);
		if (exact.sign() == 0) return true;
		if (exact.sign() < 0) for (int i = 0; i < exact.count; i++) exact.parts[i] = -exact.parts[i];
		gap = (double)exact.total();
		if (gap == 0) gap = 4.9406564584124654e-324; // long double has smaller ones than double
		if (!(tolerance >= 0 && tolerance < INFINITY)) return tolerance == INFINITY;
		exact.add(tolerance, -1); // from a positive gap, so it cannot become too large
		return exact.sign() <= 0;
	}
}

// what the program is running on
struct smartMachine
{
	char device[256];   // the current GPU, or the CPU
	char software[256]; // versions
	smartMachine()
	{
		smartDetail::describeDevice(device, sizeof(device));
		smartDetail::describeSoftware(software, sizeof(software));
	}
};

// the time since it was made or restarted
class smartTimer
{
	smartDetail::Mark first;
	double start;
public:
	smartTimer() { restart(); }
	void restart()
	{
		smartWait(); // earlier work does not count
		first.record();
		start = smartDetail::seconds();
	}
	// everything, on the CPU and the current GPU. waits for the kernels
	double milliseconds() const
	{
		smartWait();
		return (smartDetail::seconds() - start) * 1000;
	}
	// from the first to the last work of the GPU, as measured by the GPU: for short kernels. on the same GPU as the start
	double gpuMilliseconds() const
	{
		smartDetail::Mark last;
		last.record();
		return smartDetail::Mark::milliseconds(first, last);
	}
	double print(const char *name = "Elapsed time") const
	{
		double ms = milliseconds();
		printf("%s: %.4g ms\n", name, ms);
		return ms;
	}
};

// names a part of the program in NVIDIA Nsight, until the end of the scope. does nothing without the profiler
class [[nodiscard]] smartLabel
{
public:
	explicit smartLabel(const char *name) { smartDetail::beginLabel(name); }
	~smartLabel() { smartDetail::endLabel(); }
	smartLabel(const smartLabel &) = delete;
	smartLabel &operator=(const smartLabel &) = delete;
};

// compares ways of doing the same work. the first one added is what the others are compared with
class smartBenchmark
{
	struct Work
	{
		virtual ~Work() {}
		virtual void run() = 0;
	};
	template <typename F> struct WorkOf : Work
	{
		F function;
		explicit WorkOf(F f) : function(std::move(f)) {}
		void run() override { function(); }
	};
	struct Version
	{
		char name[64];
		Work *work;
		int repeats;               // calls in each round
		std::vector<double> times; // milliseconds for one call, sorted
	};
	std::vector<Version> versions;
	char title[128];
	int rounds, repeats;
	bool ran = false;
	int checks = 0;
	double tolerated = 0, difference = 0;
	bool same = true;

	static double timeOf(Version &v, int calls)
	{
		smartLabel label(v.name);
		smartWait();
		double start = smartDetail::seconds();
		for (int i = 0; i < calls; i++) v.work->run();
		smartWait();
		return (smartDetail::seconds() - start) * 1000;
	}
	const Version &version(int i) const
	{
		if (!ran) smartFail("run the benchmark first");
		if (i < 0 || i >= (int)versions.size()) smartFail("this benchmark has versions 0 to %d, not %d", (int)versions.size() - 1, i);
		return versions[i];
	}
	static void quoted(FILE *file, const char *text)
	{
		fputc('"', file);
		for (; *text; text++) { if (*text == '"') fputc('"', file); fputc(*text, file); }
		fputc('"', file);
	}
	const char *verdict() const { return checks == 0 ? "not checked" : same ? "same" : "DIFFERENT"; }

	void write(const char *path, bool add) const
	{
		version(0);
		FILE *file = fopen(path, add ? "a" : "w");
		if (file == NULL) smartFail("cannot write %s", path);
		fseek(file, 0, SEEK_END);
		if (ftell(file) == 0)
			fprintf(file, "benchmark,version,median_ms,low_ms,high_ms,times_faster,clear,rounds,calls_per_round,results,largest_difference,tolerance,index_checks,device,software,date\n");
		smartMachine machine;
		char date[32] = "";
		time_t now = time(NULL);
		strftime(date, sizeof(date), "%Y-%m-%d %H:%M", localtime(&now));
		for (int i = 0; i < size(); i++)
		{
			quoted(file, title); fputc(',', file);
			quoted(file, versions[i].name);
			typedef smartDetail::NumberText Text;
			fprintf(file, ",%s,%s,%s,%s,%s,%d,%d,%s,", Text("%.6g", milliseconds(i)).text, Text("%.6g", low(i)).text, Text("%.6g", high(i)).text, Text("%.4g", timesFaster(i)).text,
				i == 0 ? "" : clear(i) ? "yes" : "no", rounds, versions[i].repeats, verdict());
			if (checks > 0) fprintf(file, "%s,%s", Text("%.3g", difference).text, Text("%.3g", tolerated).text); else fputc(',', file);
#ifdef NDEBUG
			fprintf(file, ",off,");
#else
			fprintf(file, ",on,");
#endif
			quoted(file, machine.device); fputc(',', file);
			quoted(file, machine.software);
			fprintf(file, ",%s\n", date);
		}
		bool failed = ferror(file) != 0;
		if (fclose(file) != 0 || failed) smartFail("cannot write %s", path);
	}

public:
	// without a number of repeats, short work is called often enough in each round to be measured well
	explicit smartBenchmark(const char *_title, int _rounds = 31, int _repeats = 0) : rounds(_rounds), repeats(_repeats)
	{
		if (rounds < 1 || repeats < 0) smartFail("a benchmark needs at least 1 round");
		snprintf(title, sizeof(title), "%s", _title);
	}
	~smartBenchmark() { for (Version &v : versions) delete v.work; }
	smartBenchmark(const smartBenchmark &) = delete;
	smartBenchmark &operator=(const smartBenchmark &) = delete;

	template <typename F> void add(const char *name, F work)
	{
		Version v;
		snprintf(v.name, sizeof(v.name), "%s", name);
		v.work = new WorkOf<F>(std::move(work));
		v.repeats = repeats;
		versions.push_back(std::move(v));
		ran = false;
	}

	void run()
	{
		if (versions.empty()) smartFail("there is nothing to measure. use add() first");
		smartLabel label(title);
		ran = false;
		checks = 0; same = true; difference = tolerated = 0;
		for (Version &v : versions)
		{
			v.times.clear();
			timeOf(v, repeats > 0 ? repeats : 1); // the first time is often slower
			if (repeats > 0) continue;
			const double wanted = 2; // milliseconds for a round
			for (v.repeats = 1; v.repeats < 100000; v.repeats *= 2)
			{
				double ms = timeOf(v, v.repeats);
				if (ms >= wanted) break;
			}
		}
		const int count = (int)versions.size();
		for (int round = 0; round < rounds; round++)
			for (int i = 0; i < count; i++) // another one starts each round
			{
				Version &v = versions[(i + round) % count];
				double ms = timeOf(v, v.repeats) / v.repeats;
				size_t at = v.times.size();
				v.times.push_back(ms);
				for (; at > 0 && v.times[at - 1] > ms; at--) v.times[at] = v.times[at - 1];
				v.times[at] = ms;
			}
		ran = true;
	}

	// after run(): are these results the same, up to a difference for each element? returns the answer, and adds it to the report
	template <typename T, int A, typename U, int B>
	bool check(const smartMemory<T, A> &before, const smartMemory<U, B> &after, double tolerance = 0)
	{
		if (!ran) smartFail("run the benchmark first, then check the results");
		auto a = before.toVector();
		auto b = after.toVector();
		typedef typename std::remove_const<T>::type First;
		typedef typename std::remove_const<U>::type Second;
		bool equal = a.size() == b.size();
		const bool sameSize = equal;
		double largest = equal ? 0 : INFINITY;
		for (size_t i = 0; sameSize && i < a.size(); i++)
		{
			double d;
			if (!smartDetail::closeEnough((First)a[i], (Second)b[i], tolerance, d)) equal = false;
			if (d > largest) largest = d;
		}
		checks++;
		equal = equal && tolerance >= 0;
		same = same && equal;
		if (largest > difference) difference = largest;
		if (tolerance > tolerated) tolerated = tolerance;
		return equal;
	}
	bool passed() const { return checks > 0 && same; } // checked, and the same

	int size() const { return (int)versions.size(); }
	// for one call: the median, and the range that holds the middle 80 % of the rounds
	double milliseconds(int i) const { const Version &v = version(i); return (v.times[(rounds - 1) / 2] + v.times[rounds / 2]) / 2; }
	double low(int i) const { return version(i).times[rounds / 10]; }
	double high(int i) const { return version(i).times[rounds - 1 - rounds / 10]; }
	double timesFaster(int i) const { return milliseconds(0) / milliseconds(i); }
	bool clear(int i) const { return high(i) < low(0) || low(i) > high(0); } // is the difference larger than the noise?

	void print() const
	{
		version(0);
		smartMachine machine;
		printf("%s\n", title);
		for (int i = 0; i < size(); i++)
		{
			printf("  %-28s %10.4g ms  (%.4g - %.4g)", versions[i].name, milliseconds(i), low(i), high(i));
			if (i > 0 && !clear(i)) printf("  no clear difference");
			else if (i > 0 && timesFaster(i) >= 1) printf("  %.3g times faster", timesFaster(i));
			else if (i > 0) printf("  %.3g times slower", 1 / timesFaster(i));
			printf("\n");
		}
		printf("  results: %s", verdict());
		if (checks > 0) printf(", largest difference %.3g", difference);
		printf("\n  median of %d rounds on %s\n  %s", rounds, machine.device, machine.software);
#ifndef NDEBUG
		printf(", index checks on: define NDEBUG for full speed");
#endif
		printf("\n");
	}
	// a table for a spreadsheet. append adds to a table from before
	void save(const char *path) const { write(path, false); }
	void append(const char *path) const { write(path, true); }
};

SMART_END
