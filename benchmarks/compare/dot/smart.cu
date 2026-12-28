#include "smartCuda_lib/smartCuda_algorithms.h"

double run(const std::vector<float> &x, const std::vector<float> &y)
{
	auto each = smartOwn<double>(x.size());
	smartFor(i, x.size(), x, y, each) { each[i] = (double)x[i] * y[i]; };
	return smartSum(each);
}
