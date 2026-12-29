// Tests for smartTimer, smartLabel and smartBenchmark
#include "smartCuda_lib/smartCuda_030.h"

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

int main()
{
	try { testTimer(); testBenchmark(); smartWait(); }
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All timer tests passed\n", failures);
	return failures ? 1 : 0;
}
