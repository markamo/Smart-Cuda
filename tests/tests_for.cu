// Tests for smartFor in 1 to 4 directions, on the GPU and on the CPU
#include "smartCuda_lib/smartCuda_030.h"

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

static int smartSumOf(const smartMemory<int> &a) { int sum = 0; for (int v : a.toVector()) sum += v; return sum; }
smartAnywhere float half(float v) { return v / 2; }

void testVectors()
{
	for (int n : {1, 255, 256, 257, 100003})
	{
		std::vector<float> a(n), c(n + 1, -1.0f);
		const std::vector<float> b(n, 2.0f); // const: not copied back
		for (int i = 0; i < n; i++) a[i] = (float)i;
		float factor = 3;
		smartFor(i, n, a, b, c) { c[i] = a[i] * factor + half(b[i]); };
		int wrong = 0;
		for (int i = 0; i < n; i++) wrong += c[i] != i * 3.0f + 1 || a[i] != i;
		CHECK(wrong == 0 && c[n] == -1); // every step, and not one more
	}
	int plain[4] = {1, 2, 3, 4};
	smartFor(k, 4, plain) { plain[k] *= 10; };
	CHECK(plain[0] == 10 && plain[3] == 40);
	smartFor(k, 0, plain) { plain[k] = 0; };
	CHECK(plain[0] == 10);
	CHECK_ERROR((smartFor(k, -1, plain) { plain[k] = 0; }));

	std::vector<int> v(3, 1); // the most arrays, and a loop inside a loop
	auto &a = v; auto b = v, c = v, d = v, e = v, f = v, g = v, h = v;
	for (int round = 0; round < 3; round++)
		smartFor(i, 3, a, b, c, d, e, f, g, h) { h[i] += a[i] + b[i] + c[i] + d[i] + e[i] + f[i] + g[i] + round; };
	CHECK(h == std::vector<int>({25, 25, 25}));
}

void testMemory()
{
	const int w = 37, hh = 21;
	auto in = smartOwn<float>(w, hh), out = smartOwn<float>(w, hh);
	auto pinned = smartOwn<float, smartPinnedHost>(w, hh);
	auto host = smartOwn<float, smartHost>(w, hh);
	float *before = out.data();
	smartFor2D(i, j, w, hh, in, pinned, host) { in(i, j) = i + 100 * j; pinned(i, j) = 1; host(i, j) = 2; };
	smartFor2D(i, j, w, hh, in, out, pinned, host)
	{
		if (i == 0) return; // skips this step
		out(i, j) = in(i - 1, j) + pinned(i, j) + host(i, j);
	};
	std::vector<float> v = out.toVector();
	int wrong = 0;
	for (int j = 0; j < hh; j++) for (int i = 0; i < w; i++) wrong += v[i + w * j] != (i == 0 ? 0 : i + 2 + 100 * j);
	CHECK(wrong == 0 && out.data() == before);

	auto row = out.slice(1, 1);
	smartFor(i, w, row) { row[i] = -5; };
	CHECK(out.get(3, 1) == -5 && out.get(3, 2) == 205);
	auto count = smartOwn<int>(1);
	smartFor(i, 1000, count) { atomicAdd(&count[0], 1); };
	CHECK(count.get(0) == 1000);

	if (smartDeviceCount() < 2) return;
	int current = smartCurrentDevice();
	smartMemory<int> there;
	{ smartOnDevice gpu(current == 0 ? 1 : 0); there = {1, 2, 3}; }
	std::vector<int> add = {10, 20, 30};
	smartFor(i, 3, there, add) { there[i] += add[i]; }; // on the GPU that has the array
	CHECK(there.get(2) == 33 && smartCurrentDevice() == current);
	CHECK_ERROR((smartFor(i, 1, there, count) { there[i] = count[i]; }));
}

void testUnified()
{
	auto a = smartOwn<int, smartUnified>(50000);
	for (smartPlace place : {smartGpu, smartCores, smartInOrder, smartOrderCheck})
	{
		for (int i = 0; i < 50000; i++) a(i) = i;
		smartForOn(place, i, 50000, a) { a[i] = a[i] * 2; };
		int wrong = 0; // no smartWait needed after a loop
		for (int i = 0; i < 50000; i++) wrong += a(i) != i * 2;
		CHECK(wrong == 0);
	}
	auto pinned = smartOwn<int, smartPinnedHost>(3000000);
	smartFor(i, 3000000, pinned) { pinned[i] = 7; };
	CHECK(pinned(2999999) == 7);
}

void testPlaces()
{
	const int w = 301, h = 400, n = w * h;
	for (smartPlace place : {smartGpu, smartCores, smartInOrder, smartOrderCheck})
	{
		std::vector<int> v(n, 1);
		const std::vector<int> fixed(n, 5);
		auto gpu = smartOwn<int>(w, h);
		auto pinned = smartOwn<int, smartPinnedHost>(w, h);
		int extra = 2;
		smartForOn2D(place, i, j, w, h, v, fixed, gpu, pinned)
		{
			gpu(i, j) = (int)(i + 1000 * j);
			pinned(i, j) = fixed[i + 301 * j] + extra;
			v[i + 301 * j] += 1;
		};
		smartForOn(place, i, n, v, gpu) { v[i] += gpu[i]; };
		smartWait();
		std::vector<int> g = gpu.toVector();
		int wrong = 0;
		for (int j = 0; j < h; j++)
			for (int i = 0; i < w; i++) wrong += g[i + w * j] != i + 1000 * j || pinned(i, j) != 7 || v[i + w * j] != g[i + w * j] + 2;
		CHECK(wrong == 0);
		CHECK_ERROR((smartForOn(place, i, -1, v) { v[i] = 0; }));
	}

	// steps that depend on the one before
	std::vector<double> a(1000, 1.0), before = a;
	smartForOn(smartInOrder, i, 1000, a) { if (i > 0) a[i] = a[i - 1] * 0.5 + 1; };
	double expected = 1;
	for (int i = 1; i < 1000; i++) expected = expected * 0.5 + 1;
	CHECK(a[999] == expected && a[1] == 1.5);
	a = before;
	CHECK_ERROR((smartForOn(smartOrderCheck, i, 1000, a) { if (i > 0) a[i] = a[i - 1] * 0.5 + 1; }));
	CHECK(a == before); // nothing changes if the check fails
	auto gpu = smartOwn<int>(10);
	CHECK_ERROR((smartForOn(smartOrderCheck, i, 10, gpu) { gpu[0] = (int)i; })); // all write to the same element
	CHECK_ERROR((smartForOn2D(smartOrderCheck, i, j, 5, 2, gpu) { if (j > 0) gpu[i + 5] = gpu[i] + (int)i; else gpu[i] = 3; }));
	CHECK(gpu.toVector() == std::vector<int>(10, 0));

	// each row needs the row above: rows in order, and the elements of a row at the same time
	auto grid = smartOwn<int>(50, 20);
	for (int j = 1; j < 20; j++) smartFor(i, 50, grid) { grid(i, j) = grid(i, j - 1) + 1; };
	CHECK(grid.get(49, 19) == 19 && grid.get(0, 1) == 1);
}

void testPhases()
{
	const int n = 1003, w = 90, h = 61;
	std::vector<int> want(n, 1);
	for (int i = 7; i < n; i++) want[i] = want[i - 7] * 3 % 1000 + i;
	std::vector<unsigned char> s(w), t(h);
	for (int i = 0; i < w; i++) s[i] = i * i % 7 % 4;
	for (int j = 0; j < h; j++) t[j] = j * j % 11 % 4;
	std::vector<int> edits(w * h); // how many changes turn one text into the other
	for (int j = 0; j < h; j++)
		for (int i = 0; i < w; i++)
		{
			int left = i > 0 ? edits[i - 1 + w * j] : j + 1, above = j > 0 ? edits[i + w * (j - 1)] : i + 1;
			int corner = i > 0 && j > 0 ? edits[i - 1 + w * (j - 1)] : i > 0 ? i : j;
			int best = corner + (s[i] != t[j]);
			if (left + 1 < best) best = left + 1;
			if (above + 1 < best) best = above + 1;
			edits[i + w * j] = best;
		}

	for (smartWhere where : {smartGpu, smartCores, smartInOrder, smartOrderCheck})
	{
		for (int size : {1, 3, 7}) // smaller groups are fine too
		{
			std::vector<int> a(n, 1);
			smartForOn(smartGroups(size, where), i, n, a) { if (i >= 7) a[i] = a[i - 7] * 3 % 1000 + (int)i; };
			CHECK(a == want);
		}
		auto grid = smartOwn<int>(w, h);
		smartForOn2D(smartWave(where), i, j, w, h, grid, s, t)
		{
			int left = i > 0 ? grid(i - 1, j) : (int)j + 1, above = j > 0 ? grid(i, j - 1) : (int)i + 1;
			int corner = i > 0 && j > 0 ? grid(i - 1, j - 1) : i > 0 ? (int)i : (int)j;
			int best = corner + (s[i] != t[j]);
			if (left + 1 < best) best = left + 1;
			if (above + 1 < best) best = above + 1;
			grid(i, j) = best;
		};
		CHECK(grid.toVector() == edits);
		auto rows = smartOwn<int>(5, 30); // each row needs the one two above
		smartForOn2D(smartGroups(2, where), i, j, 5, 30, rows) { rows(i, j) = j < 2 ? 1 : rows(4 - i, j - 2) + 1; };
		CHECK(rows.get(3, 29) == 15 && rows.get(0, 0) == 1 && smartSumOf(rows) == 5 * 2 * 120);
		std::vector<int> one = {0};
		smartForOn2D(smartWave(where), i, j, 1, 1, one) { one[0] += 1; };
		smartForOn2D(smartWave(where), i, j, 1, 9, one) { one[0] += 1; };
		smartForOn2D(smartWave(where), i, j, 9, 1, one) { one[0] += 1; };
		CHECK(one[0] == 19);
	}
	std::vector<int> a(n, 1);
	CHECK_ERROR((smartForOn(smartGroups(8, smartOrderCheck), i, n, a) { if (i >= 7) a[i] = a[i - 7] * 3 % 1000 + (int)i; })); // one too many
	CHECK_ERROR((void)smartGroups(0));
	CHECK_ERROR((smartForOn(smartWave(), i, n, a) { a[i] = 1; }));
}

// every position exactly once, with the right numbers, in 3D and 4D
void testMoreDirections()
{
	for (smartWhere where : {smartGpu, smartCores, smartInOrder, smartOrderCheck})
	{
		const int nx = 19, ny = 18, nz = 7, nw = 5; // not the size of blocks
		auto a = smartOwn<int>(nx, ny, nz);
		smartForOn3D(where, i, j, k, nx, ny, nz, a) { a(i, j, k) += (int)(1 + i + 100 * j + 10000 * k); };
		auto b = smartOwn<int>(nx, ny, nz, nw);
		smartForOn4D(where, i, j, k, w, nx, ny, nz, nw, b) { b(i, j, k, w) += (int)(1 + i + 100 * j + 10000 * k + 1000000 * w); };
		std::vector<int> u = a.toVector(), v = b.toVector();
		int wrong = 0;
		for (int w = 0, at = 0; w < nw; w++) for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++, at++)
		{
			if (w == 0) wrong += u[at] != 1 + i + 100 * j + 10000 * k;
			wrong += v[at] != 1 + i + 100 * j + 10000 * k + 1000000 * w;
		}
		CHECK(wrong == 0);

		// groups are planes in 3D and volumes in 4D
		auto planes = smartOwn<int>(3, 4, 11);
		smartForOn3D(smartGroups(2, where), i, j, k, 3, 4, 11, planes) { planes(i, j, k) = k < 2 ? 1 : planes(2 - i, 3 - j, k - 2) + 1; };
		CHECK(planes.get(2, 3, 10) == 6 && planes.get(0, 0, 9) == 5 && smartSumOf(planes) == 12 * (2 * 15 + 6));
		auto volumes = smartOwn<int>(3, 4, 5, 6);
		smartForOn4D(smartGroups(1, where), i, j, k, w, 3, 4, 5, 6, volumes) { volumes(i, j, k, w) = w < 1 ? 1 : volumes(2 - i, 3 - j, 4 - k, w - 1) + 1; };
		CHECK(volumes.get(2, 3, 4, 5) == 6 && smartSumOf(volumes) == 60 * 21);

		CHECK_ERROR((smartForOn3D(smartWave(where), i, j, k, 3, 4, 11, planes) { planes(i, j, k) = 1; }));
		CHECK_ERROR((smartForOn4D(where, i, j, k, w, 3, 4, 5, -1, volumes) { volumes(i, j, k, w) = 1; }));
		smartForOn4D(where, i, j, k, w, 3, 4, 0, 6, volumes) { volumes(i, j, k, w) = 0; }; // no steps
		smartForOn3D(where, i, j, k, 1, 1, 1, volumes) { volumes(i, j, k) = 9; };
		CHECK(smartSumOf(volumes) == 60 * 21 + 8);
	}
	std::vector<int> order(60);
	CHECK_ERROR((smartForOn3D(smartOrderCheck, i, j, k, 3, 4, 5, order) { order[i + 3 * (j + 4 * k)] = i > 0 ? order[i - 1 + 3 * (j + 4 * k)] + 1 : 1; }));

	// arrays from the CPU, and the neighbours in a volume
	const int n = 12;
	std::vector<float> before(n * n * n);
	for (int i = 0; i < n * n * n; i++) before[i] = (float)(i * 7 % 13);
	auto now = smartOwn<float>(n, n, n), next = smartOwn<float>(n, n, n);
	now = before;
	smartFor3D(i, j, k, n, n, n, now, next)
	{
		if (i < 1 || j < 1 || k < 1 || i >= n - 1 || j >= n - 1 || k >= n - 1) return;
		next(i, j, k) = now(i - 1, j, k) + now(i + 1, j, k) + now(i, j - 1, k) + now(i, j + 1, k) + now(i, j, k - 1) + now(i, j, k + 1);
	};
	std::vector<float> after(n * n * n);
	smartFor3D(i, j, k, n, n, n, before, after)
	{
		if (i < 1 || j < 1 || k < 1 || i >= n - 1 || j >= n - 1 || k >= n - 1) return;
		const smartSize at = i + n * (j + n * k);
		after[at] = before[at - 1] + before[at + 1] + before[at - n] + before[at + n] + before[at - n * n] + before[at + n * n];
	};
	CHECK(next.toVector() == after && after[1 + n * (1 + n)] == before[n + n * n] + before[2 + n + n * n] + before[1 + n * n] + before[1 + 2 * n + n * n] + before[1 + n] + before[1 + n + 2 * n * n]);

	auto many = smartOwn<int>(3, 2, 300, 250); // more than one direction of a kernel is usually used for
	smartFor4D(i, j, k, w, 3, 2, 300, 250, many) { many(i, j, k, w) = 1; };
	CHECK(smartSumOf(many) == 3 * 2 * 300 * 250);
}

int main()
{
	try { testVectors(); testMemory(); testUnified(); testPlaces(); testPhases(); testMoreDirections(); smartWait(); }
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All loop tests passed\n", failures);
	return failures ? 1 : 0;
}
