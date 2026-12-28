// Compares a normal loop with a kernel, checks that both give the same result, and writes a report.
//
//     benchmarkExample                 on the GPU
//     benchmarkExampleCpu              the same kernel on all cores of the CPU
#include "smartCuda_lib/smartCuda_030.h"

const int radius = 4;

// the average of the pixels around one pixel, for the loop and for the kernel
smartAnywhere float averageAround(const float *in, smartSize w, smartSize h, smartSize i, smartSize j)
{
	float sum = 0;
	int count = 0;
	for (smartSize y = j - radius; y <= j + radius; y++)
		for (smartSize x = i - radius; x <= i + radius; x++)
			if (x >= 0 && y >= 0 && x < w && y < h) { sum += in[x + w * y]; count++; }
	return sum / count;
}

smartCompute blur(smartView<float> in, smartView<float, smartWrite> out)
{
	smartSize i = smartX(), j = smartY();
	if (i < in.sizeX() && j < in.sizeY()) out(i, j) = averageAround(in.data(), in.sizeX(), in.sizeY(), i, j);
}

int main(int argc, char **argv)
try
{
	const char *report = argc > 1 ? argv[1] : "report.csv";
	const int w = 1024, h = 1024;
	std::vector<float> picture(w * h), before(w * h), after(w * h);
	for (int i = 0; i < w * h; i++) picture[i] = (i % 1000 * 7919 % 1000) * 0.001f;
	auto in = smartOwn<float>(w, h), out = smartOwn<float>(w, h);

	smartBenchmark bench("blur, 1024 x 1024", 11);
	bench.add("loop on one core", [&] {
		for (int j = 0; j < h; j++)
			for (int i = 0; i < w; i++) before[i + w * j] = averageAround(picture.data(), w, h, i, j);
	});
	bench.add("kernel", [&] { smartLaunch(blur, in.shape(), in, out); });
	bench.add("kernel, with both copies", [&] {
		in = picture;
		smartLaunch(blur, in.shape(), in, out);
		smartBorrow(after) = out;
	});
	bench.run();
	bench.check(smartBorrow(before), smartBorrow(after), 1e-5);
	bench.print();
	bench.append(report);
	return bench.passed() ? 0 : 1;
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
