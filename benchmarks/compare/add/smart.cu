#include "smartCuda_lib/smartCuda_030.h"

std::vector<float> run(float a, const std::vector<float> &x, std::vector<float> y)
{
	smartFor(i, x.size(), x, y) { y[i] += a * x[i]; };
	return y;
}
