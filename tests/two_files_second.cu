#include "two_files.h"

void addInSecondFile(smartMemory<float> &a)
{
	smartLaunch(addShared, a.size(), a, 1.0f);
	smartFor(i, a.size(), a) { a[i] += 10; };
}
smartMemory<int> keepInSecondFile() { return smartKeep<int>(10); }
size_t keptInSecondFile() { return smartKeptCount(); }
double sumInSecondFile(const smartMemory<float> &a) { return smartSum(a); }

static smartCompute plus(smartView<float> in, smartView<float, smartWrite> out, float v) { if (smartX() < out.size()) out[smartX()] = in[smartX()] + v; }
float compareInSecondFile(smartMemory<float> &a)
{
	smartPipeline<float> p;
	auto v = p.knob("v", 1, 0, 10);
	p.add("plus", plus, p.input(), v);
	p.run(a);
	auto before = p.settings();
	v = 3;
	return (float)p.compare(before, "plus").largest;
}
