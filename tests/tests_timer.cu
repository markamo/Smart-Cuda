// Tests for smartTimer, smartLabel and smartBenchmark
#include "smartCuda_lib/smartCuda_030.h"
#include <clocale>

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

static void busy(double ms) { double end = smartDetail::seconds() + ms / 1000; while (smartDetail::seconds() < end) {} }

smartCompute slow(smartView<float, smartWrite> a, int steps)
{
	smartSize i = smartX();
	if (i >= a.size()) return;
	float v = a[i];
	for (int s = 0; s < steps; s++) v = v * 0.999f + 0.5f;
	a[i] = v;
}

static void testTimer()
{
	auto a = smartOwn<float>(100000);
	smartTimer timer;
	busy(20);
	double first = timer.milliseconds();
	CHECK(first >= 20);
	busy(0.1); // some clocks only move once in a microsecond
	CHECK(timer.milliseconds() > first);
	timer.restart();
	CHECK(timer.milliseconds() < first);

	// kernels are not waited for: the timer must do that. ten times the work must take much longer
#ifdef SMART_CUDA
	const int steps = 100000;
#else
	const int steps = 200;
#endif
	double all[2], gpu[2];
	for (int i = 0; i < 2; i++)
	{
		all[i] = gpu[i] = 1e9;
		for (int again = 0; again < 5; again++) // the fastest, because other programs disturb
		{
			timer.restart();
			smartLaunch(slow, a.size(), a, i == 0 ? steps : steps * 10);
			double g = timer.gpuMilliseconds(), w = timer.milliseconds();
			if (g < gpu[i]) gpu[i] = g;
			if (w < all[i]) all[i] = w;
		}
	}
	printf("work x 1: %.3f ms, on the GPU %.3f. work x 10: %.3f ms, on the GPU %.3f\n", all[0], gpu[0], all[1], gpu[1]);
	CHECK(gpu[1] > gpu[0] && all[1] > all[0] && all[1] >= gpu[1] * 0.99);
#ifdef SMART_CUDA // on the CPU, other programs use the same cores
	CHECK(gpu[1] > 5 * gpu[0] && gpu[1] < 15 * gpu[0]);
#endif
	{ smartLabel label("a \"label\""); smartLabel inner("inside"); }
	smartMachine machine;
	CHECK(strlen(machine.device) > 3 && strlen(machine.software) > 3);
}

static void testBenchmark()
{
	smartBenchmark bench("slow, \"quoted\"", 11);
	CHECK_ERROR(bench.run()); // nothing to do
	auto a = smartOwn<int>(3), b = smartOwn<int>(3);
	bench.add("slow", [&] { a = {1, 2, 3}; busy(6); });
	CHECK_ERROR(bench.print());
	bench.add("fast", [&] { b = {1, 2, 3}; busy(2); });
	bench.add("same", [&] { busy(6); });
	CHECK_ERROR(bench.check(a, b)); // not run yet
	bench.run();
	CHECK(bench.size() == 3 && bench.milliseconds(0) >= 6 && bench.milliseconds(1) >= 2 && bench.low(1) <= bench.milliseconds(1) && bench.high(1) >= bench.milliseconds(1));
	CHECK(bench.timesFaster(1) > 1.5 && bench.timesFaster(1) < 6 && bench.timesFaster(0) == 1);
	CHECK(!bench.passed()); // nothing was checked
	CHECK(bench.check(a, b) && bench.passed());
	bench.print();
	CHECK_ERROR(bench.milliseconds(3));

	const char *path = "smart_benchmark_test.csv";
	bench.save(path);
	bench.save(path); // replaces the table
	b = {1, 2, 5};
	CHECK(bench.check(a, b, 2) && bench.passed() && !bench.check(a, b, 1) && !bench.passed());
	bench.append(path); // adds to it
	FILE *file = fopen(path, "r");
	char line[1024];
	int lines = 0, different = 0;
	while (file != NULL && fgets(line, sizeof(line), file) != NULL)
	{
		if (lines == 0) CHECK(strstr(line, "benchmark,version,median_ms") == line);
		else CHECK(strstr(line, "\"slow, \"\"quoted\"\"\",\"") == line);
		if (strstr(line, ",DIFFERENT,2,2,")) different++;
		lines++;
	}
	if (file != NULL) fclose(file);
	remove(path);
	CHECK(lines == 7 && different == 3);

	// with a decimal comma, the table has as many columns as before (tested if such a language is installed)
	if (setlocale(LC_ALL, "de_DE.UTF-8") != NULL || setlocale(LC_ALL, "German") != NULL)
	{
		CHECK(bench.check(a, b, 2.5));
		bench.save(path);
		setlocale(LC_ALL, "C");
		int commas[2] = {0, 0};
		file = fopen(path, "r");
		for (int l = 0; l < 2 && file != NULL && fgets(line, sizeof(line), file) != NULL; l++)
		{
			bool inside = false;
			for (const char *c = line; *c; c++) { if (*c == '"') inside = !inside; else if (*c == ',' && !inside) commas[l]++; }
			if (l == 1) CHECK(strstr(line, ",2.5,") != NULL);
		}
		if (file != NULL) fclose(file);
		remove(path);
		CHECK(commas[0] == 15 && commas[1] == 15);
	}
	CHECK_ERROR(bench.save("/no/such/folder/a.csv"));

	int calls[2] = {0, 0}; // with a fixed number of repeats, all are called equally often
	smartBenchmark counted("counted", 5, 10);
	counted.add("one", [&] { calls[0]++; });
	counted.add("two", [&] { calls[1]++; busy(0.05); });
	counted.run();
	CHECK(calls[0] == 60 && calls[1] == 60); // 5 rounds, and one to warm up

	auto x = smartOwn<float>(2);
	auto y = smartOwn<float, smartHost>(2), z = smartOwn<float, smartHost>(3);
	x = {NAN, 1};
	y = x;
	CHECK(counted.check(x, y));
	y(0) = 1;
	CHECK(!counted.check(x, y, 1e30)); // NaN on one side only
	CHECK(!counted.check(x, z, 1e30)); // another size
}

// a difference that a conversion to double would hide must not pass
template <typename T, typename U> static bool same(smartBenchmark &bench, T a, U b, double tolerance = 0)
{
	auto x = smartOwn<T>(3);
	auto y = smartOwn<U>(3);
	x = std::vector<T>{T(1), a, T(1)};
	y = std::vector<U>{U(1), b, U(1)};
	const bool one = bench.check(x, y, tolerance), other = bench.check(y, x, tolerance);
	CHECK(one == other); // in both orders
	return one;
}
static void testExactChecks()
{
	const long long big = 1LL << 53, lowest = (-9223372036854775807LL - 1);
	const unsigned long long highest = ~0ULL;
	smartBenchmark bench("exact", 1, 1);
	bench.add("nothing", [] {});
	bench.run();
	CHECK(same(bench, big + 1, big + 1) && same(bench, -1, -1) && same(bench, 7, 7u) && same(bench, lowest, lowest) && same(bench, highest, highest));
	CHECK(bench.passed());
	CHECK(!same(bench, big, big + 1) && same(bench, big, big + 1, 1));
	CHECK(!bench.passed());
	CHECK(!same(bench, big, big * 2 + 1, (double)big) && same(bench, big, big * 2, (double)big)); // the tolerance is exact too
	CHECK(!same(bench, -1, 4294967295u) && !same(bench, -1, 4294967295u, 4294967295.0) && same(bench, -1, 4294967295u, 4294967296.0));
	CHECK(!same(bench, -1LL, highest) && !same(bench, -1LL, highest, 1e19) && same(bench, -1LL, highest, 1e20));
	CHECK(!same(bench, lowest, highest) && !same(bench, lowest, 9223372036854775807LL, 1e18));
	CHECK(!same(bench, (signed char)-1, (unsigned char)255, 255) && same(bench, (signed char)-1, (unsigned char)255, 256));
	CHECK(!same(bench, big + 1, (double)big) && same(bench, big + 1, (double)big, 1) && same(bench, big, (double)big)); // whole numbers and others
	CHECK(!same(bench, 3, 3.25f) && same(bench, 3, 3.25f, 0.25) && !same(bench, 3, NAN, 1e30));
	const double two64 = 18446744073709551616.0;
	CHECK(!same(bench, highest, two64) && same(bench, highest, two64, 1) && !same(bench, highest, two64, 0.999) && !same(bench, highest, (float)two64));
	CHECK(!same(bench, big + 1, (double)big - 1, 1) && same(bench, big + 1, (double)big - 1, 2));
	CHECK(!same(bench, big + 1, 0.0, (double)big) && same(bench, big + 1, 0.0, (double)big + 2));
	CHECK(!same(bench, -2LL, highest, two64) && same(bench, -2LL, highest, two64 + 4096) && same(bench, -1LL, highest, two64)); // 2^64 + 1, and 2^64
	CHECK(!same(bench, lowest, highest, two64 * 1.5 - 4096) && same(bench, lowest, highest, two64 * 1.5));
	CHECK(!same(bench, 9223372036854775807LL, two64 / 2) && same(bench, 9223372036854775807LL, two64 / 2, 1) && same(bench, lowest, -two64 / 2));
	CHECK(!same(bench, highest, 1e30) && !same(bench, highest, -1e30, 1e30) && same(bench, highest, 1e30, 1e30));
	CHECK(!same(bench, 1.0, 1e-30, 1.0 - 1e-16) && same(bench, 1.0, 1e-30, 1.0) && !same(bench, 1.0, -1e-30, 1.0)); // 1 + 1e-30 is more than 1
	const double most = 1.7976931348623157e308;
	CHECK(same(bench, 1e308, 0.0, 1e308) && same(bench, -1e308, 0.0, 1e308) && same(bench, most, 0.0, most) && same(bench, most, most / 4, most) && same(bench, most, 0LL, most));
	CHECK(same(bench, most, 1LL, most) && !same(bench, most, -1LL, most) && !same(bench, -most, 1LL, most) && same(bench, most / 2, -most / 2, most) && !same(bench, 1e308, 0.0, 9.9e307));
	if (sizeof(long double) > sizeof(double)) // on the CPU only
	{
		auto x = smartOwn<long double, smartHost>(1), y = smartOwn<long double, smartHost>(1);
		x(0) = 1; y(0) = 1 + ldexpl(1, -60);
		CHECK(!bench.check(x, y) && bench.check(x, y, ldexp(1.0, -60)) && bench.check(x, x));
		x(0) = ldexpl(1, 5000); y(0) = ldexpl(1, 5001);
		CHECK(!bench.check(x, y) && bench.check(x, x));
		x(0) = ldexpl(1, -5000); y(0) = 0;
		CHECK(!bench.check(x, y) && bench.check(x, y, 1e-300));
		// what long double has and double does not must also count together with a tolerance
		auto both = [&](long double a, long double b, double tolerance) { x(0) = a; y(0) = b; const bool answer = bench.check(x, y, tolerance); CHECK(bench.check(y, x, tolerance) == answer); return answer; };
		const long double large = ldexpl(1, 1024), next = nextafterl(large, large * 2), tiny = ldexpl(1, -5000), least = 4.9406564584124654e-324;
		const double step = (double)(next - large);
		CHECK(both(large, next, step) && !both(large, next, step / 2) && both(large, most, ldexp(1.0, 971)) && !both(large, most, ldexp(1.0, 970)));
		CHECK(!both(1, -tiny, 1) && both(1, tiny, 1) && !both(1.25L * least, 0, (double)least) && both(0.75L * least, 0, (double)least));
		CHECK(!both(large, 0, most) && both(large, 0, INFINITY) && !both(INFINITY, large, most) && both(INFINITY, INFINITY, 0) && both(NAN, NAN, 0) && !both(NAN, large, most));
		CHECK(smartDetail::apart(1.0L, 1 + ldexpl(1, -60)) == ldexp(1.0, -60) && smartDetail::apart(tiny, 0.0L) > 0 && smartDetail::apart(next, large) == step && smartDetail::apart(large, large) == 0);
	}
	CHECK(!same(bench, 1.7e308, -1.7e308, 1.7e308) && same(bench, 1.7e308, -1.7e308, (double)INFINITY));
	CHECK(!same(bench, 0.0, 1e-300) && same(bench, 0.0, 1e-300, 1e-300) && same(bench, 0.0, -0.0) && same(bench, (double)INFINITY, (double)INFINITY) && !same(bench, 1.0, (double)INFINITY, 1e300));
}

int main()
{
	try { testTimer(); testBenchmark(); testExactChecks(); smartWait(); }
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All timer tests passed\n", failures);
	return failures ? 1 : 0;
}
