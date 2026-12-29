// Tutorial 13: threads that work together. See 13_blocks.md
#include "smartCuda_lib/smartCuda_030.h"

// ---- 1. where am I? one number for each question
smartCompute whoAmI(smartView<int4, smartWrite> out)
{
	if (smartX() < out.size()) out[smartX()] = make_int4((int)smartXglobal(), (int)smartXblock(), smartXlocal(), smartXblockSize());
}

// ---- 2. the sum of each block, in parts
smartCompute blockSum(smartView<int> a, smartView<int, smartWrite> sums)
{
	smartShared int part[8];                          // one array for the 8 threads of a block

	smartTogether { part[smartXlocal()] = smartX() < a.size() ? a[smartX()] : 0; };
	for (int half = 4; half > 0; half /= 2)           // 8 numbers, then 4, then 2, then 1
		smartTogether { if (smartXlocal() < half) part[smartXlocal()] += part[smartXlocal() + half]; };
	smartTogether { if (smartXlocal() == 0) sums[smartXblock()] = part[0]; };
}

// ---- 3. a variable that lives through several parts: is an element above the average of its block?
smartCompute aboveAverage(smartView<int> a, smartView<int, smartWrite> out)
{
	smartShared int sum[1];
	smartCarry<int> mine;                             // one for each thread

	smartTogether { mine = smartX() < a.size() ? a[smartX()] : 0; if (smartXlocal() == 0) sum[0] = 0; };
	smartTogether { atomicAdd(&sum[0], mine); };
	smartTogether { if (smartX() < out.size()) out[smartX()] = mine * smartXblockSize() > sum[0] ? 1 : 0; };
}

// ---- 4. what is it good for? count how often each value occurs, first without blocks
smartCompute count(smartView<int> a, smartView<int, smartWrite> counts)
{
	if (smartX() < a.size()) atomicAdd(&counts[a[smartX()]], 1);
}
const int each = 64;                                  // elements for each thread
smartCompute countInBlocks(smartView<int> a, smartView<int, smartWrite> counts)
{
	smartShared int mine[256];                        // the counts of this block
	smartTogether { mine[smartXlocal()] = 0; };
	smartTogether { for (smartSize i = smartX() * each; i < (smartX() + 1) * each && i < a.size(); i++) atomicAdd(&mine[a[i]], 1); };
	smartTogether { if (mine[smartXlocal()] > 0) atomicAdd(&counts[smartXlocal()], mine[smartXlocal()]); };
}

int main()
{
	auto places = smartOwn<int4>(20);
	smartLaunchBlocks(whoAmI, 20, 8, places);         // 20 elements, in blocks of 8 threads
	for (int i : {0, 7, 8, 19})
	{
		const int4 p = places.get(i);
		printf("thread %2d is number %d of block %d, which has %d threads\n", p.x, p.z, p.y, p.w);
	}

	auto a = smartOwn<int>(16), sums = smartOwn<int>(2), above = smartOwn<int>(16);
	a = {1, 2, 3, 4, 5, 6, 7, 8, 10, 10, 10, 10, 10, 10, 10, 90};
	smartLaunchBlocks(blockSum, a.size(), 8, a, sums);
	printf("sums of the blocks: %d %d\n", sums.get(0), sums.get(1));

	smartLaunchBlocks(aboveAverage, a.size(), 8, a, above);
	printf("above the average of the block:");
	for (int v : above.toVector()) printf(" %d", v);
	printf("\n\n");

	const int n = 1 << 22;
	auto data = smartOwn<int>(n), before = smartOwn<int>(256), after = smartOwn<int>(256);
	smartFor(i, n, data) { data[i] = (int)(i * 7919 % 256); };
	const std::vector<int> zeros(256, 0);
	smartBenchmark bench("Counting values", 7);
	bench.add("smartLaunch", [&] { before = zeros; smartLaunch(count, n, data, before); });
	bench.add("smartLaunchBlocks", [&] { after = zeros; smartLaunchBlocks(countInBlocks, (n + each - 1) / each, 256, data, after); });
	bench.run();
	bench.check(before, after, 0);
	bench.print();
	return bench.passed() ? 0 : 1;
}
