// Tutorial 3: measuring and checking. See 3_speed.md
#include "smartCuda_lib/smartCuda_030.h"

// some work for each element
smartAnywhere float work(float x)
{
	float sum = 0;
	for (int k = 1; k <= 200; k++) sum += sinf(x * k) / k;
	return sum;
}

int main()
{
	const int n = 100000;
	std::vector<float> in(n), before(n);
	for (int i = 0; i < n; i++) in[i] = i * 0.001f;
	auto gpuIn = smartOwn<float>(n), after = smartOwn<float>(n);
	gpuIn = in;

	smartTimer timer;                                     // the simple way
	smartFor(i, n, gpuIn, after) { after[i] = work(gpuIn[i]); };
	timer.print("one loop");                              // waits until the GPU is done

	smartBenchmark bench("work", 7);                      // the careful way: 7 rounds
	bench.add("normal loop", [&] { for (int i = 0; i < n; i++) before[i] = work(in[i]); });
	bench.add("GPU", [&] { smartFor(i, n, gpuIn, after) { after[i] = work(gpuIn[i]); }; });
	bench.add("GPU, with both copies", [&] { gpuIn = in; smartFor(i, n, gpuIn, after) { after[i] = work(gpuIn[i]); }; std::vector<float> back = after.toVector(); });
	bench.run();
	bench.check(smartBorrow(before), after, 1e-4);                    // fast and wrong is worth nothing
	bench.print();
	return bench.passed() ? 0 : 1;
}
