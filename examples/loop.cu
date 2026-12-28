// Turns normal loops into GPU loops, and shows when that is worth it.
//
//     loopExample                      on the GPU
//     loopExampleCpu                   on all cores of the CPU
#include "smartCuda_lib/smartCuda_030.h"

// a little work for each element: moving the data takes longer than the work
void light(int n)
{
	std::vector<float> a(n, 1.5f), b(n), c(n);
	char title[64];
	snprintf(title, sizeof(title), "light work, %d elements", n);
	smartBenchmark bench(title, 11);

	bench.add("for", [&] { for (int i = 0; i < n; i++) b[i] = a[i] * 2 + 1; });
	bench.add("smartForOn, one core", [&] { smartForOn(smartInOrder, i, n, a, c) { c[i] = a[i] * 2 + 1; }; });
	bench.add("smartFor", [&] { smartFor(i, n, a, c) { c[i] = a[i] * 2 + 1; }; });

	auto x = smartOwn<float>(n), y = smartOwn<float>(n);
	x = a;
	bench.add("smartFor, data on the GPU", [&] { smartFor(i, n, x, y) { y[i] = x[i] * 2 + 1; }; });

	bench.run();
	bench.check(smartBorrow(b), smartBorrow(c));
	bench.check(smartBorrow(b), y);
	bench.print();
}

// a lot of work for each element: a sum of 200 waves
smartAnywhere float waves(float x)
{
	float sum = 0;
	for (int k = 1; k <= 200; k++) sum += sinf(x * k) / k;
	return sum;
}
void heavy(int n)
{
	std::vector<float> before(n), after(n), cores(n);
	char title[64];
	snprintf(title, sizeof(title), "heavy work, %d elements", n);
	smartBenchmark bench(title, 5);

	bench.add("for", [&] { for (int i = 0; i < n; i++) before[i] = waves(i * 6.0f / n); });
	bench.add("smartForOn, all cores", [&] { smartForOn(smartCores, i, n, cores) { cores[i] = waves(i * 6.0f / n); }; });
	bench.add("smartFor", [&] { smartFor(i, n, after) { after[i] = waves(i * 6.0f / n); }; });

	bench.run();
	bench.check(smartBorrow(before), smartBorrow(cores), 1e-4); // the GPU rounds a little differently
	bench.check(smartBorrow(before), smartBorrow(after), 1e-4);
	bench.print();
}

// steps that need earlier ones: how many changes turn one text into another? each cell needs three neighbours,
// so one diagonal runs at a time
void dependent(int n)
{
	std::vector<int> s(n), t(n), before(n * n);
	for (int i = 0; i < n; i++) { s[i] = i * 7 % 13 % 4; t[i] = i * 5 % 11 % 4; }
	auto grid = smartOwn<int>(n, n);
	char title[64];
	snprintf(title, sizeof(title), "dependent steps, %d x %d elements", n, n);
	smartBenchmark bench(title, 5);

	bench.add("for", [&] {
		for (int j = 0; j < n; j++)
			for (int i = 0; i < n; i++)
			{
				int left = i > 0 ? before[i - 1 + n * j] : j + 1, above = j > 0 ? before[i + n * (j - 1)] : i + 1;
				int corner = i > 0 && j > 0 ? before[i - 1 + n * (j - 1)] : i > 0 ? i : j;
				int best = corner + (s[i] != t[j]), other = (left < above ? left : above) + 1;
				before[i + n * j] = best < other ? best : other;
			}
	});
	bench.add("smartWave", [&] {
		smartForOn2D(smartWave(), i, j, n, n, grid, s, t)
		{
			int left = i > 0 ? grid(i - 1, j) : (int)j + 1, above = j > 0 ? grid(i, j - 1) : (int)i + 1;
			int corner = i > 0 && j > 0 ? grid(i - 1, j - 1) : i > 0 ? (int)i : (int)j;
			int best = corner + (s[i] != t[j]), other = (left < above ? left : above) + 1;
			grid(i, j) = best < other ? best : other;
		};
	});

	bench.run();
	bench.check(smartBorrow(before), grid);
	bench.print();
}

int main()
try
{
	light(1000);
	light(1000000);
	light(10000000);
	heavy(1000);
	heavy(100000);
	dependent(1000);
	dependent(8000);
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
