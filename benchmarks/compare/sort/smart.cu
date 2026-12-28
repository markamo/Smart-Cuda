#include "smartCuda_lib/smartCuda_algorithms.h"

struct Above
{
	float level;
	smartAnywhere bool operator()(float v) const { return v > level; }
};

std::vector<float> run(const std::vector<float> &values, float level)
{
	smartMemory<float> in;
	in = values;
	auto out = smartFilter(in, Above{level});
	smartSort(out);
	return out.toVector();
}
