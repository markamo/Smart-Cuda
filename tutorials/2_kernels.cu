// Tutorial 2: kernels and loops. See 2_kernels.md
#include "smartCuda_lib/smartCuda_algorithms.h"

// each element becomes the average of itself and its neighbours
smartCompute smooth(smartView<float> in, smartView<float, smartWrite> out)
{
	smartSize i = smartX();
	if (i >= in.size()) return;           // there can be a few threads too many
	float left = i > 0 ? in[i - 1] : in[i], right = i < in.size() - 1 ? in[i + 1] : in[i];
	out[i] = (left + in[i] + right) / 3;
}

int main()
{
	const int n = 1000000;
	auto a = smartOwn<float>(n), b = smartOwn<float>(n);

	// a loop that runs on the GPU. all steps at the same time
	smartFor(i, n, a) { a[i] = i % 100 == 0 ? 1.0f : 0.0f; };

	// a kernel, 10 times. it reads neighbours, so it writes to another array
	for (int round = 0; round < 10; round++)
	{
		smartLaunch(smooth, n, a, b);
		swap(a, b);                       // exchanges them without copying
	}
	printf("sum %.0f, highest %.3f\n", smartSum(a), smartHighest(a));

	// the same kind of loop with a normal vector: copied to the GPU and back
	std::vector<int> v(1000, 1);
	smartFor(i, 1000, v) { v[i] += (int)i; };
	printf("v[10] = %d\n", v[10]);

	// does a loop depend on the order? let it check
	try { smartForOn(smartOrderCheck, i, 999, v) { v[i + 1] = v[i]; }; }
	catch (const smartError &e) { printf("this loop needs its order:\n%s\n", e.what()); }
}
