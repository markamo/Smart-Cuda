// Tests for smartLaunchBlocks: positions in a block, shared memory and barriers, on the GPU and on the CPU
#include "smartCuda_lib/smartCuda_030.h"

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
template <typename F> void checkError(const F &f, const char *word, int line)
{
	try { f(); }
	catch (const smartError &e)
	{
		if (strstr(e.what(), word) == NULL) { failures++; printf("FAILED line %d: another error: %s\n", line, e.what()); }
		return;
	}
	failures++;
	printf("FAILED line %d: no error\n", line);
}

// every number about the position, for each thread
smartCompute positions(smartView<int, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i >= out.sizeX() || j >= out.sizeY() || k >= out.sizeZ()) return;
	const bool same = smartXglobal() == i && smartYglobal() == j && smartZglobal() == k
		&& smartXblock() * smartXblockSize() + smartXlocal() == i && smartYblock() * smartYblockSize() + smartYlocal() == j && smartZblock() * smartZblockSize() + smartZlocal() == k
		&& smartXlocal() < smartXblockSize() && smartYlocal() < smartYblockSize() && smartZlocal() < smartZblockSize();
	out(i, j, k) = same ? smartXlocal() + 100 * smartYlocal() + 10000 * smartZlocal() : -1;
}
void testPositions()
{
	auto line = smartOwn<int>(1000);
	smartLaunchBlocks(positions, line.shape(), 64, line);
	CHECK(line.get(0) == 0 && line.get(63) == 63 && line.get(64) == 0 && line.get(999) == 999 % 64);
	auto box = smartOwn<int>(21, 13, 9);
	smartLaunchBlocks(positions, box.shape(), {8, 5, 4}, box);
	const std::vector<int> v = box.toVector();
	int wrong = 0;
	for (int k = 0; k < 9; k++) for (int j = 0; j < 13; j++) for (int i = 0; i < 21; i++) wrong += v[i + 21 * (j + 13 * k)] != i % 8 + 100 * (j % 5) + 10000 * (k % 4);
	CHECK(wrong == 0);
}

// a tree of sums, with a barrier in every round. two shared arrays of the same type must not be the same
template <typename T> smartCompute blockSum(smartView<T> a, smartView<T, smartWrite> sums, smartView<T, smartWrite> largest)
{
	smartShared T part[256];
	smartShared T most[256];
	const int t = smartXlocal();
	part[t] = most[t] = smartX() < a.size() ? a[smartX()] : 0;
	for (int half = 128; half > 0; half /= 2)
	{
		smartBarrier();
		if (t < half)
		{
			part[t] += part[t + half];
			if (most[t + half] > most[t]) most[t] = most[t + half];
		}
	}
	if (t == 0) { sums[smartXblock()] = part[0]; largest[smartXblock()] = most[0]; }
}
// a 2D blur with the block and its neighbours in shared memory, and the same without it
const int reach = 3, tile = 16, wide = tile + 2 * reach;
smartAnywhere int inside(smartSize i, smartSize n) { return (int)(i < 0 ? 0 : i >= n ? n - 1 : i); }
smartCompute blurShared(smartView<int> in, smartView<int, smartWrite> out)
{
	smartShared int near[wide][wide];
	const smartSize x0 = smartXblock() * tile - reach, y0 = smartYblock() * tile - reach;
	for (int k = smartXlocal() + tile * smartYlocal(); k < wide * wide; k += tile * tile)
		near[k / wide][k % wide] = in(inside(x0 + k % wide, in.sizeX()), inside(y0 + k / wide, in.sizeY()));
	smartBarrier();
	if (smartX() >= out.sizeX() || smartY() >= out.sizeY()) return;
	int sum = 0;
	for (int y = 0; y <= 2 * reach; y++) for (int x = 0; x <= 2 * reach; x++) sum += near[smartYlocal() + y][smartXlocal() + x];
	out(smartX(), smartY()) = sum;
}
smartCompute blurPlain(smartView<int> in, smartView<int, smartWrite> out)
{
	if (smartX() >= out.sizeX() || smartY() >= out.sizeY()) return;
	int sum = 0;
	for (int y = -reach; y <= reach; y++) for (int x = -reach; x <= reach; x++) sum += in(inside(smartX() + x, in.sizeX()), inside(smartY() + y, in.sizeY()));
	out(smartX(), smartY()) = sum;
}
void testShared()
{
	for (int n : {1, 256, 257, 100000})
	{
		std::vector<int> a(n);
		for (int i = 0; i < n; i++) a[i] = (int)(i * 7919LL % 1000);
		const int blocks = (n + 255) / 256;
		auto in = smartOwn<int>(n), sums = smartOwn<int>(blocks), largest = smartOwn<int>(blocks);
		in = a;
		smartLaunchBlocks(blockSum<int>, n, 256, in, sums, largest);
		const std::vector<int> s = sums.toVector(), l = largest.toVector();
		int wrong = 0;
		for (int b = 0; b < blocks; b++)
		{
			int sum = 0, most = 0;
			for (int i = b * 256; i < n && i < b * 256 + 256; i++) { sum += a[i]; most = std::max(most, a[i]); }
			wrong += s[b] != sum || l[b] != most;
		}
		CHECK(wrong == 0);
	}
	const int w = 203, h = 91;
	auto in = smartOwn<int>(w, h), one = smartOwn<int>(w, h), two = smartOwn<int>(w, h);
	smartFor2D(i, j, w, h, in) { in(i, j) = (int)((i * 31 + j * 17) % 101); };
	smartLaunchBlocks(blurShared, in.shape(), {tile, tile}, in, one);
	smartLaunch(blurPlain, in.shape(), in, two);
	CHECK(one.toVector() == two.toVector());
}

// threads that return early do not hold up the others
smartCompute someLeave(smartView<int, smartWrite> out)
{
	smartShared int count[1];
	if (smartXlocal() == 0) count[0] = 0;
	smartBarrier();
	if (smartXlocal() % 2 == 1) return;
	atomicAdd(&count[0], 1);
	smartBarrier();
	if (smartXlocal() == 0) out[smartXblock()] = count[0];
}
smartCompute needsBlocks(smartView<int, smartWrite> out) { smartBarrier(); if (smartX() < out.size()) out[smartX()] = smartXlocal(); }
#ifdef SMART_CPU
struct Counted { static int alive; Counted() { alive++; } ~Counted() { alive--; } };
int Counted::alive = 0;
smartCompute oneFails(smartView<int, smartWrite>) { Counted c; smartBarrier(); if (smartXlocal() == 7) smartFail("thread 7"); smartBarrier(); }
#endif
void testRest()
{
	auto out = smartOwn<int>(50);
	smartLaunchBlocks(someLeave, 50 * 32, 32, out);
	CHECK(out.toVector() == std::vector<int>(50, 16));
	smartLaunchBlocks(someLeave, 0, 32, out); // nothing to do
	checkError([&] { smartLaunchBlocks(someLeave, 100, 0, out); }, "1 to 1024", __LINE__);
	checkError([&] { smartLaunchBlocks(someLeave, 100, {64, 32}, out); }, "1 to 1024", __LINE__);
	checkError([&] { smartLaunchBlocks(someLeave, -1, 32, out); }, "negative", __LINE__);
	auto many = smartOwn<int>(1024);
	smartLaunchBlocks(needsBlocks, 1024, 1024, many);
	CHECK(many.get(1023) == 1023);
#ifdef SMART_CPU
	checkError([&] { smartLaunch(needsBlocks, 10, out); }, "smartLaunchBlocks", __LINE__);
	for (int round = 0; round < 3; round++) checkError([&] { smartLaunchBlocks(oneFails, 16, 16, out); }, "thread 7", __LINE__);
	CHECK(Counted::alive == 0); // everything in the kernels was cleaned up
	smartLaunchBlocks(someLeave, 50 * 32, 32, out); // works again after an error
	CHECK(out.get(49) == 16);
#endif
}

// parts: every thread keeps its own sum over the rounds, and reads what its neighbours wrote in the part before
smartCompute rounds(smartView<int, smartWrite> out, int times)
{
	smartShared int now[24];
	smartCarry<int> sum, mine;
	smartCarry<float2> pair;
	smartTogether { sum = 0; mine = smartXlocal() + 4 * smartYlocal() + 12 * smartZlocal(); now[mine] = mine; pair = make_float2(1, 2); };
	for (int r = 0; r < times; r++)
	{
		smartTogether { sum += now[(mine + 1) % 24]; pair->x += 1; };
		smartTogether { now[mine] = sum; };
	}
	smartTogether
	{
		if (smartX() >= out.sizeX() || smartY() >= out.sizeY() || smartZ() >= out.sizeZ()) return;
		out(smartX(), smartY(), smartZ()) = sum() * 100 + (int)(pair().x + pair().y);
	};
}
template <typename T> smartCompute blockSumTogether(smartView<T> a, smartView<T, smartWrite> sums)
{
	smartShared T part[256];
	smartTogether { part[smartXlocal()] = smartX() < a.size() ? a[smartX()] : 0; };
	for (int half = 128; half > 0; half /= 2)
		smartTogether { if (smartXlocal() < half) part[smartXlocal()] += part[smartXlocal() + half]; };
	smartTogether { if (smartXlocal() == 0) sums[smartXblock()] = part[0]; };
}
#ifdef SMART_CPU
smartCompute mixed(smartView<int, smartWrite>) { smartTogether {}; smartBarrier(); }
smartCompute inner(smartView<int, smartWrite>) { smartTogether { smartTogether {}; }; }
smartCompute halfOfThem(smartView<int, smartWrite>) { if (smartXlocal() > 0) smartTogether {}; }
smartCompute between(smartView<int, smartWrite> out) { smartTogether {}; out[0] = smartXlocal(); }
smartCompute partFails(smartView<int, smartWrite>) { Counted c; smartCarry<int> v; smartTogether { v = 1; }; smartTogether { if (smartXlocal() == 7) smartFail("thread 7"); }; }
smartCompute noBlocks(smartView<int, smartWrite>) { smartTogether {}; }
#ifndef NDEBUG
smartCompute before(smartView<int, smartWrite> out) { const smartSize i = smartX(); smartTogether { out[i] = 1; }; }
#endif
#endif
void testTogether()
{
	const int times = 5;
	auto out = smartOwn<int>(10, 7, 5);
	smartLaunchBlocks(rounds, out.shape(), {4, 3, 2}, out, times);
	int now[24], sum[24] = {};
	for (int t = 0; t < 24; t++) now[t] = t;
	for (int r = 0; r < times; r++)
	{
		for (int t = 0; t < 24; t++) sum[t] += now[(t + 1) % 24];
		for (int t = 0; t < 24; t++) now[t] = sum[t];
	}
	const std::vector<int> v = out.toVector();
	int wrong = 0;
	for (int k = 0; k < 5; k++) for (int j = 0; j < 7; j++) for (int i = 0; i < 10; i++)
		wrong += v[i + 10 * (j + 7 * k)] != sum[i % 4 + 4 * (j % 3) + 12 * (k % 2)] * 100 + 1 + times + 2;
	CHECK(wrong == 0);

	auto in = smartOwn<int>(100000), sums = smartOwn<int>(391), sums2 = smartOwn<int>(391), largest = smartOwn<int>(391);
	smartFor(i, 100000, in) { in[i] = (int)(i * 7919 % 1000); };
	smartLaunchBlocks(blockSum<int>, in.size(), 256, in, sums, largest);
	smartLaunchBlocks(blockSumTogether<int>, in.size(), 256, in, sums2);
	CHECK(sums.toVector() == sums2.toVector());
#ifdef SMART_CPU
	auto a = smartOwn<int>(64);
	checkError([&] { smartLaunchBlocks(mixed, 64, 16, a); }, "not both", __LINE__);
	checkError([&] { smartLaunchBlocks(inner, 64, 16, a); }, "inside of another", __LINE__);
	checkError([&] { smartLaunchBlocks(between, 64, 16, a); }, "inside the parts", __LINE__);
	checkError([&] { smartLaunchBlocks(halfOfThem, 64, 16, a); }, "smartTogether", __LINE__);
	checkError([&] { smartLaunch(noBlocks, 64, a); }, "smartLaunchBlocks", __LINE__);
	for (int round = 0; round < 3; round++) checkError([&] { smartLaunchBlocks(partFails, 64, 16, a); }, "thread 7", __LINE__);
	CHECK(Counted::alive == 0);
#ifndef NDEBUG
	checkError([&] { smartLaunchBlocks(before, 64, 16, a); }, "inside the parts", __LINE__);
#endif
	smartLaunchBlocks(rounds, out.shape(), {4, 3, 2}, out, times); // works again after the errors
	CHECK(out.toVector() == v);
#endif
}

int main()
try
{
	testPositions();
	testShared();
	testRest();
	testTogether();
	smartWait();
	printf(failures == 0 ? "All tests with blocks passed\n" : "%d FAILED\n", failures);
	return failures != 0;
}
catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); return 1; }
