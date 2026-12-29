// When does shared memory help? The same work with and without it.
//
//     blocksExample                    measures, and checks that the results are the same
//
// The threads of a block can share a small, fast memory, and wait for each other: with smartBarrier() as in CUDA,
// or with a kernel in parts (smartTogether), which is as fast on a GPU, and much faster on the CPU.
#include "smartCuda_lib/smartCuda_030.h"

smartAnywhere smartSize inside(smartSize i, smartSize n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }

// ---- 1. a histogram: how many elements have each of 256 values

// every thread changes the result. many of them want the same counter, and have to wait
smartCompute histogram(smartView<int> in, smartView<int, smartWrite> counts)
{
	if (smartX() < in.size()) atomicAdd(&counts[in[smartX()]], 1);
}
// each block counts for itself first, and adds its counts to the result once. each thread reads 64 elements
const int each = 64;
smartCompute histogramBlocks(smartView<int> in, smartView<int, smartWrite> counts)
{
	smartShared int mine[256];
	mine[smartXlocal()] = 0;                                  // 256 threads, 256 counters
	smartBarrier();
	for (smartSize i = smartX() * each; i < smartX() * each + each && i < in.size(); i++) atomicAdd(&mine[in[i]], 1);
	smartBarrier();
	if (mine[smartXlocal()] > 0) atomicAdd(&counts[smartXlocal()], mine[smartXlocal()]);
}

smartCompute histogramTogether(smartView<int> in, smartView<int, smartWrite> counts)
{
	smartShared int mine[256];
	smartTogether { mine[smartXlocal()] = 0; };
	smartTogether { for (smartSize i = smartX() * each; i < smartX() * each + each && i < in.size(); i++) atomicAdd(&mine[in[i]], 1); };
	smartTogether { if (mine[smartXlocal()] > 0) atomicAdd(&counts[smartXlocal()], mine[smartXlocal()]); };
}

// ---- 2. a blur: the average of the neighbours up to 8 elements away

const int reach = 8, tile = 32, wide = tile + 2 * reach;
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float sum = 0;
	for (int y = -reach; y <= reach; y++)
		for (int x = -reach; x <= reach; x++) sum += in(inside(i + x, in.sizeX()), inside(j + y, in.sizeY()));
	out(i, j) = sum / ((2 * reach + 1) * (2 * reach + 1));
}
// each block first copies its part of the picture and the edge around it to shared memory
smartCompute blurBlocks(smartView<float> in, smartView<float, smartWrite> out)
{
	smartShared float near[wide][wide];
	const smartSize left = smartXblock() * tile - reach, top = smartYblock() * tile - reach;
	for (int k = smartXlocal() + tile * smartYlocal(); k < wide * wide; k += tile * tile)
		near[k / wide][k % wide] = in(inside(left + k % wide, in.sizeX()), inside(top + k / wide, in.sizeY()));
	smartBarrier();
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float sum = 0;
	for (int y = 0; y <= 2 * reach; y++)
		for (int x = 0; x <= 2 * reach; x++) sum += near[smartYlocal() + y][smartXlocal() + x];
	out(i, j) = sum / ((2 * reach + 1) * (2 * reach + 1));
}
// the same in two parts. each ends when all threads of the block are done with it, and no barrier is needed
smartCompute blurTogether(smartView<float> in, smartView<float, smartWrite> out)
{
	smartShared float near[wide][wide];
	const smartSize left = smartXblock() * tile - reach, top = smartYblock() * tile - reach;
	smartTogether
	{
		for (int k = smartXlocal() + tile * smartYlocal(); k < wide * wide; k += tile * tile)
			near[k / wide][k % wide] = in(inside(left + k % wide, in.sizeX()), inside(top + k / wide, in.sizeY()));
	};
	smartTogether
	{
		const smartSize i = smartX(), j = smartY();
		if (i >= out.sizeX() || j >= out.sizeY()) return;
		float sum = 0;
		for (int y = 0; y <= 2 * reach; y++)
			for (int x = 0; x <= 2 * reach; x++) sum += near[smartYlocal() + y][smartXlocal() + x];
		out(i, j) = sum / ((2 * reach + 1) * (2 * reach + 1));
	};
}
#ifdef SMART_CUDA
// the same in plain CUDA
__global__ void blurCuda(const float *in, float *out, int w, int h)
{
	__shared__ float near[wide][wide];
	const int left = blockIdx.x * tile - reach, top = blockIdx.y * tile - reach;
	for (int k = threadIdx.x + tile * threadIdx.y; k < wide * wide; k += tile * tile)
	{
		const int x = left + k % wide, y = top + k / wide;
		near[k / wide][k % wide] = in[(x < 0 ? 0 : x >= w ? w - 1 : x) + w * (y < 0 ? 0 : y >= h ? h - 1 : y)];
	}
	__syncthreads();
	const int i = threadIdx.x + tile * blockIdx.x, j = threadIdx.y + tile * blockIdx.y;
	if (i >= w || j >= h) return;
	float sum = 0;
	for (int y = 0; y <= 2 * reach; y++)
		for (int x = 0; x <= 2 * reach; x++) sum += near[threadIdx.y + y][threadIdx.x + x];
	out[i + w * j] = sum / ((2 * reach + 1) * (2 * reach + 1));
}
const int n = 1 << 24, w = 2048, h = 2048;
#else
const int n = 1 << 22, w = 512, h = 512;
#endif

int main()
try
{
	auto even = smartOwn<int>(n), same = smartOwn<int>(n), counts = smartOwn<int>(256), counts2 = smartOwn<int>(256), counts3 = smartOwn<int>(256);
	smartFor(i, n, even, same) { even[i] = (int)((i * 7919) & 255); same[i] = i % 16 == 0 ? (int)(i / 16 & 255) : 42; };

	bool good = true;
	auto compare = [&](const char *name, const smartMemory<int> &data) {
		smartBenchmark bench(name, 15);
		bench.add("smartLaunch", [&] { counts = std::vector<int>(256, 0); smartLaunch(histogram, n, data, counts); });
		bench.add("smartLaunchBlocks, shared memory", [&] { counts2 = std::vector<int>(256, 0); smartLaunchBlocks(histogramBlocks, (n + each - 1) / each, 256, data, counts2); });
		bench.add("smartLaunchBlocks, smartTogether", [&] { counts3 = std::vector<int>(256, 0); smartLaunchBlocks(histogramTogether, (n + each - 1) / each, 256, data, counts3); });
		bench.run();
		bench.check(counts, counts2, 0);
		bench.check(counts, counts3, 0);
		bench.print();
		good = good && bench.passed();
	};
	compare("Histogram, all values equally often", even);
	compare("Histogram, most elements have the same value", same);

	auto in = smartOwn<float>(w, h), out = smartOwn<float>(w, h), out2 = smartOwn<float>(w, h), out4 = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, in) { in(i, j) = (float)((i * 31 + j * 17) % 101); };
	smartBenchmark bench("Blur, 17 x 17", 15);
	bench.add("smartLaunch", [&] { smartLaunch(blur, in.shape(), in, out); });
	bench.add("smartLaunchBlocks, shared memory", [&] { smartLaunchBlocks(blurBlocks, in.shape(), {tile, tile}, in, out2); });
	bench.add("smartLaunchBlocks, smartTogether", [&] { smartLaunchBlocks(blurTogether, in.shape(), {tile, tile}, in, out4); });
#ifdef SMART_CUDA
	auto out3 = smartOwn<float>(w, h);
	bench.add("plain CUDA, shared memory", [&] { blurCuda<<<dim3(w / tile, h / tile), dim3(tile, tile)>>>(in.data(), out3.data(), w, h); });
#endif
	bench.run();
	bench.check(out, out2, 0);
	bench.check(out, out4, 0);
#ifdef SMART_CUDA
	bench.check(out, out3, 0);
#endif
	bench.print();
	return good && bench.passed() ? 0 : 1;
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
