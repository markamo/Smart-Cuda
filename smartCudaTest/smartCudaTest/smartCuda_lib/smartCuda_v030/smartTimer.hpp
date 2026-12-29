/*
 *  SMART CUDA 0.3.2: measuring time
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

SMART_BEGIN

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
			fprintf(file, ",%.6g,%.6g,%.6g,%.4g,%s,%d,%d,%s,", milliseconds(i), low(i), high(i), timesFaster(i),
				i == 0 ? "" : clear(i) ? "yes" : "no", rounds, versions[i].repeats, verdict());
			if (checks > 0) fprintf(file, "%.3g,%.3g", difference, tolerated); else fputc(',', file);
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
		bool equal = a.size() == b.size();
		double largest = equal ? 0 : INFINITY;
		for (size_t i = 0; equal && i < a.size(); i++)
		{
			if (a[i] == b[i] || (a[i] != a[i] && b[i] != b[i])) continue; // two NaN are the same too
			double d = fabs((double)a[i] - (double)b[i]);
			if (d != d) d = INFINITY;
			if (d > largest) largest = d;
		}
		checks++;
		equal = equal && largest <= tolerance;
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
