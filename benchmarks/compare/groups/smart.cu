#include "smartCuda_lib/smartCuda_030.h"

smartCompute collect(smartView<int> group, smartView<float> value, smartView<float, smartWrite> sum, smartView<int, smartWrite> count)
{
	smartSize i = smartX();
	if (i >= group.size()) return;
	atomicAdd(&sum[group[i]], value[i]);
	atomicAdd(&count[group[i]], 1);
}

std::vector<float> run(const std::vector<int> &group, const std::vector<float> &value, int groups)
{
	smartMemory<int> ggroup;
	smartMemory<float> gvalue;
	ggroup = group;
	gvalue = value;
	auto sum = smartOwn<float>(groups);
	auto count = smartOwn<int>(groups);
	smartLaunch(collect, ggroup.size(), ggroup, gvalue, sum, count);
	smartFor(g, groups, sum, count) { sum[g] /= count[g]; };
	return sum.toVector();
}
