// c = a + 2 * b: operators for whole arrays, against loops on the CPU
#include "smartCuda_lib/smartCuda_030.h"
#include <chrono>
#include <cmath>
#include <limits>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); failures++; } } while (0)
template <typename F> static bool fails(F what, const char *with)
{
	try { what(); }
	catch (const smartError &e) { if (strstr(e.what(), with) == NULL) printf("another message: %s\n", e.what()); return strstr(e.what(), with) != NULL; }
	printf("no error, but expected: %s\n", with);
	return false;
}

const int count = 1000;
template <typename T> static std::vector<T> numbers(int seed, bool zero = true)
{
	std::vector<T> v(count);
	unsigned s = (unsigned)seed;
	for (T &x : v) { s = s * 1664525u + 1013904223u; const int k = (int)(s >> 8) % 21 - (std::is_signed<T>::value ? 10 : 0); x = (T)(zero || k != 0 ? k : 3); if (std::is_floating_point<T>::value) x = (T)(x * (T)0.37); }
	if constexpr (std::is_floating_point<T>::value) if (zero) { v[5] = (T)NAN; v[6] = (T)INFINITY; v[7] = (T)-0.0; }
	return v;
}
template <typename T> static bool sameNumbers(const std::vector<T> &a, const std::vector<T> &b, double off = 0)
{
	if (a.size() != b.size()) return false;
	for (size_t i = 0; i < a.size(); i++)
		if (!(a[i] == b[i] || (a[i] != a[i] && b[i] != b[i]) || (off > 0 && std::abs((double)a[i] - (double)b[i]) <= off))) { printf("element %d: %.17g and %.17g\n", (int)i, (double)a[i], (double)b[i]); return false; }
	return true;
}
// result = the expression with arrays a and b, and with their elements x and y
#define SAME(R, expression, elements) NEARLY(R, expression, elements, 0)
#define NEARLY(R, expression, elements, off) do { \
	smartMemory<R, location> r; r = expression; \
	std::vector<R> e(count); \
	for (int i = 0; i < count; i++) { const T x = va[i], y = vb[i]; (void)x; (void)y; e[i] = (R)(elements); } \
	if (!sameNumbers(r.toVector(), e, off)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #expression); failures++; } } while (0)

template <typename T, int location> static void testAll()
{
	const std::vector<T> va = numbers<T>(1), vb = numbers<T>(2, false);
	smartMemory<T, location> a = smartOwn<T, location>(count), b = smartOwn<T, location>(count);
	a = va; b = vb;
	const T two = (T)2;
	SAME(T, a + b, x + y); SAME(T, a - b, x - y); SAME(T, a * b, x * y);
	if (std::is_floating_point<T>::value) SAME(T, a / b, x / y);
	SAME(T, a + two, x + two); SAME(T, two - a, two - x); SAME(T, 3 * a, 3 * x); SAME(T, b / 2, y / 2); SAME(T, 7 / b, 7 / y);
	SAME(T, -a, -x);
	// the GPU rounds a * b + c once, the CPU can round twice
	const double off = std::is_floating_point<T>::value ? 200 * (double)std::numeric_limits<T>::epsilon() : 0;
	NEARLY(T, -(a - b) * (a + 2 * b) + 1, -(x - y) * (x + 2 * y) + 1, off);
	SAME(unsigned char, a < b, x < y); SAME(unsigned char, a > b, x > y); SAME(unsigned char, a <= b, x <= y); SAME(unsigned char, a >= b, x >= y);
	SAME(unsigned char, a == b, x == y); SAME(unsigned char, a != b, x != y);
	SAME(unsigned char, a > 1 && b < 3, x > 1 && y < 3); SAME(unsigned char, a > 1 || b < 3, x > 1 || y < 3); SAME(unsigned char, !(a > 1), !(x > 1));
	SAME(unsigned char, a && !b, x != 0 && y == 0);
	SAME(double, a + b, x + y); SAME(int, a > b, x > y); // another type
	std::vector<T> e = va;
	auto c = a.copy();
	c += b; for (int i = 0; i < count; i++) e[i] = (T)(e[i] + vb[i]);
	c -= 1; for (T &x : e) x = (T)(x - 1);
	c *= a - b; for (int i = 0; i < count; i++) e[i] = (T)(e[i] * (va[i] - vb[i]));
	if (std::is_floating_point<T>::value) { c /= b; for (int i = 0; i < count; i++) e[i] = (T)(e[i] / vb[i]); }
	CHECK(sameNumbers(c.toVector(), e));
}

template <int location> static void testMemory()
{
	auto a = smartOwn<float, location>(6), b = smartOwn<float, location>(6);
	a = {1, 2, 3, 4, 5, 6}; b = {10, 20, 30, 40, 50, 60};
	const float *place = b.data();
	b = a + b;
	CHECK(b.data() == place && (b.toVector() == std::vector<float>{11, 22, 33, 44, 55, 66})); // its own memory is kept
	auto live = b.borrow();
	live = a * 2;
	CHECK(b.data() == place && b.get(5) == 12);                 // borrowed: written into the array
	b.slice(1, 2) = a.slice(3, 2) - 1.0;
	b.slice(4, 2) += 100;
	CHECK((b.toVector() == std::vector<float>{2, 3, 4, 8, 110, 112}));
	// overlapping slices, in both directions
	b = a + 0; b.slice(1, 5) = b.slice(0, 5) + b.slice(1, 5);
	CHECK((b.toVector() == std::vector<float>{1, 3, 5, 7, 9, 11}));
	b = a + 0; b.slice(0, 5) = b.slice(1, 5) * 2;
	CHECK((b.toVector() == std::vector<float>{4, 6, 8, 10, 12, 6}));
	b = a + 0; b = b * b - b;
	CHECK((b.toVector() == std::vector<float>{0, 2, 6, 12, 20, 30}));
	smartMemory<float, location> d = a / 2, empty, still;
	CHECK(d.owns() && d.size() == 6 && d.get(2) == 1.5f);
	still = empty + empty;
	CHECK(still.size() == 0);
	const auto reader = a.peek();
	d = reader + a.peek();
	CHECK(d.get(1) == 4);
	d = a.copy() + 1;                                           // a temporary lives until the statement is done
	CHECK(d.get(1) == 3);
	// shapes
	auto four = smartOwn<int, location>(2, 3, 4, 5), more = smartOwn<int, location>(2, 3, 4, 5);
	four = std::vector<int>(120, 7);
	more = four * four + 1;
	CHECK(more.get(1, 2, 3, 4) == 50 && more.sizeW() == 5);
	smartMemory<int, location> fresh = four - 1;
	CHECK(fresh.sizeX() == 2 && fresh.sizeY() == 3 && fresh.sizeZ() == 4 && fresh.sizeW() == 5);
	auto wide = smartOwn<int, location>(3, 2), high = smartOwn<int, location>(2, 3);
	CHECK(fails([&] { wide = wide + high; }, "same shape, not 3 x 2 x 1 x 1 and 2 x 3 x 1 x 1"));
	CHECK(fails([&] { wide = high + 1; }, "does not fit into 3 x 2"));
}

static void testPlaces()
{
	// whole numbers above the limits of float, and numbers that are not exact
	auto a = smartOwn<float>(3), b = smartOwn<float>(3);
	a = {0.1f, 0.2f, 16777216.0f};
	b = a * 0.1; CHECK(b.get(0) == 0.1f * 0.1f);                // calculated as float
	auto k = smartOwn<unsigned char>(3);
	k = a == 0.1; CHECK(k.get(0) == 1 && k.get(1) == 0);
	auto i = smartOwn<int>(3);
	i = {1, 2, 3};
	smartMemory<double> half = i * 0.5; CHECK(half.get(0) == 0.5 && half.get(2) == 1.5);
	b = 1 / i; CHECK(b.get(0) == 1 && b.get(1) == 0);           // as in C++
	b = 1.0f / i; CHECK(b.get(1) == 0.5f);
	// memory that both can use
	auto u = smartOwn<float, smartUnified>(3);
	auto p = smartOwn<float, smartPinnedHost>(3);
	p = {1, 2, 3};
	u = a + p; smartWait(); CHECK(u(0) == 1.1f && u(1) == 2.2f);
	b = u + p; CHECK(b.get(1) == 4.2f);
	p = p * 2; CHECK(p(2) == 6);
	p = b + 1; smartWait(); CHECK(p(1) == 5.2f);
	auto h = smartOwn<float, smartHost>(3);
	h = p - 1; CHECK(h(1) == p(1) - 1);
	std::vector<float> v = {1, 2, 3};
	smartBorrow(v) = smartBorrow(v) * 2; CHECK(v[2] == 6);
	if (smartDeviceCount() > 1)
	{
		smartMemory<float> other;
		{ smartOnDevice gpu(1); other = smartOwn<float>(3); }
		auto two = [] { smartOnDevice gpu(1); return smartOwn<float>(3); }();
		two = {1, 2, 3};
		CHECK(two.device() == 1);
		smartMemory<float> sum = two + 1;                       // where its arrays are
		CHECK(sum.device() == 1 && sum.get(2) == 4 && smartCurrentDevice() == 0);
		two.slice(1, 2) = two.slice(0, 2) + 0; CHECK(two.get(2) == 2);
		CHECK(fails([&] { a = a + two; }, "on different GPUs (0 and 1)"));
		CHECK(fails([&] { a = two + 1; }, "are on GPU 1, and the result is on GPU 0"));
	}
	// large, and more than one direction
	auto big = smartOwn<int>(3000, 1000);
	smartFor2D(x, y, 3000, 1000, big) { big(x, y) = (int)(x + y); };
	big = big * 2 - 1;
	CHECK(big.get(2999, 999) == 2 * 3998 - 1 && big.get(0, 0) == -1);
}

// only what matters is calculated, empty arrays keep their shape
static void testGuards()
{
	auto a = smartOwn<int, smartHost>(4), b = smartOwn<int, smartHost>(4), c = smartOwn<int, smartHost>(4);
	a = {10, 10, 10, 10}; b = {0, 2, 0, 5};
	c = b != 0 && a / b > 3; CHECK((c.toVector() == std::vector<int>{0, 1, 0, 0}));
	c = b == 0 || a / b > 3; CHECK((c.toVector() == std::vector<int>{1, 1, 1, 0}));
	c = b != 0 && (b != 5 && a / b > 3); CHECK((c.toVector() == std::vector<int>{0, 1, 0, 0}));
	auto none = smartOwn<float>(0, 5);
	smartMemory<float> d = none + 1.0f;
	CHECK(d.sizeX() == 0 && d.sizeY() == 5 && d.data() == NULL);
	smartMemory<float> e; e = none * 2; e = none - 1;
	CHECK(e.sizeY() == 5);
}

// memory that two GPUs and the CPU use one after the other, without smartWait
// writes its result late, so that a copy that does not wait gets the old values
static smartCompute writeLate(smartView<float, smartWrite> out, float value, int rounds)
{
	const smartSize i = smartX();
	if (i >= out.size()) return;
	float x = value;
	for (int k = 0; k < rounds; k++) x = x * 0.5f + value * 0.5f;
	out[i] = x;
}
static smartCompute addExtra(smartView<float> in, smartView<float, smartWrite> out, smartView<float> extra) { const smartSize i = smartX(); if (i < out.size()) out[i] = in[i] + extra[i]; }
static smartCompute fillExtra(smartView<float> in, smartView<float, smartWrite> out, smartView<float, smartWrite> extra) { const smartSize i = smartX(); if (i < out.size()) { out[i] = in[i]; extra[i] = -7; } }
static smartCompute addNumber(smartView<float> in, smartView<float, smartWrite> out, int k) { const smartSize i = smartX(); if (i < out.size()) out[i] = in[i] + k; }
// reads late: what it reads must not change before
static smartCompute readLate(smartView<float> in, smartView<float, smartWrite> out, int rounds)
{
	const smartSize i = smartX();
	if (i >= out.size()) return;
	float x = 0;
	for (int k = 0; k < rounds; k++) x = x * 0.5f + 0.25f;
	out[i] = x > 0.25f ? in[i] : -1;
}
// work on GPU 1 while GPU 0 is the current one, and the other way around
template <int location> static void testOtherGpu()
{
	const smartSize n = 100000;
	for (int maker = 0; maker < 2; maker++) for (int user = 0; user < 2; user++)
	{
		smartMemory<float, location> shared;
		{ smartOnDevice gpu(maker); shared = smartOwn<float, location>(n); }
		smartOnDevice gpu(user);
		smartLaunch(writeLate, n, shared, 1.0f, 1000000);
		shared.clean();                                          // waits for the kernel, also if the memory is of the other GPU
		smartWait();
	}
}
static void testTemporaryOfOtherGpu()
{
	auto make = [] { smartOnDevice gpu(1); auto u = smartOwn<float, smartUnified>(100); u = std::vector<float>(100, 5.0f); return u; };
	auto extra = [] { smartOnDevice gpu(1); auto e = smartOwn<float>(100); e = std::vector<float>(100, 10.0f); return e; }();
	smartPipeline<float> p;
	p.add("add", addExtra, extra);
	auto r = p.run(make());                                      // the copy is on the same GPU
	CHECK(r.device() == 1 && r.get(99) == 15 && p.layer(0).device() == 1);
	CHECK(p.run().get(0) == 15 && smartCurrentDevice() == 0);
	smartOnDevice gpu(1);
	auto points = smartOwn<float3>(50);
	CHECK(smartDrawPoints(points, 32, 32).device() == 1);
	CHECK(smartDrawBalls(points, 32, 32).device() == 1);
}
// plain copies, after the other GPU wrote the memory
template <int location> static void testCopies()
{
	const smartSize n = 1000000;
	auto shared = smartOwn<float, location>(n);
	auto onCpu = smartOwn<float, smartHost>(n);
	auto zero = smartOwn<float>(n);
	auto wrong = [&](const std::vector<float> &a, float v) { long long bad = 0; for (float x : a) bad += x != v; return bad; };
	float v = 0;
	for (int writer = 1; writer >= 0; writer--)
	{
	auto late = [&] { smartOnDevice gpu(writer); smartLaunch(writeLate, n, shared, ++v, 100000); };
	late(); onCpu = shared; CHECK(wrong(onCpu.toVector(), v) == 0);
	late(); zero = shared; CHECK(wrong(zero.toVector(), v) == 0);
	late(); CHECK(wrong(shared.toVector(), v) == 0);
	late(); CHECK(shared.get(n - 1) == v);
	late(); { const smartStats s = smartMeasure(shared); CHECK(s.low == v && s.high == v); }
	late(); { const auto copy = shared.copy(); CHECK(wrong(copy.toVector(), v) == 0); }
	// loops, textures, files and algorithms
	std::vector<float> out((size_t)n);
	late(); smartFor(i, n, shared, zero) { zero[i] = shared[i]; }; CHECK(wrong(zero.toVector(), v) == 0);
	late(); smartForOn(smartCores, i, n, shared, out) { out[i] = shared[i]; }; CHECK(wrong(out, v) == 0);
	late(); smartForOn(smartInOrder, i, n, shared, out) { out[i] = shared[i]; }; CHECK(wrong(out, v) == 0);
	{
		const auto plane = smartBorrow<location>(shared.data(), 1000, 1000);
		late(); smartTexture<float> t(plane); smartFor2D(i, j, 1000, 1000, t, zero) { zero[i + 1000 * j] = t((float)i, (float)j); }; CHECK(wrong(zero.toVector(), v) == 0);
		late(); t = plane; smartFor2D(i, j, 1000, 1000, t, zero) { zero[i + 1000 * j] = t((float)i, (float)j); }; CHECK(wrong(zero.toVector(), v) == 0);
	}
	// pictures of planes, and pipelines
	{
		const auto planes = smartBorrow<location>(shared.data(), 500, 500, 4);
		late(); { const auto tiles = smartTiles(planes); CHECK(wrong(tiles.toVector(), v) == 0); }
		zero = std::vector<float>((size_t)n, 0.0f);
		smartPipeline<float> p;
		p.add("extra", addExtra, shared);
		late(); CHECK(wrong(p.run(zero).toVector(), v) == 0);
		late(); CHECK(wrong(p.run().toVector(), v) == 0);
		smartPipeline<float> e;
		e.add("one", smartOps::first, e.input()); e.addVersion("one", "with", addExtra, shared); e.chooseVersion("one", "with");
		late(); CHECK(wrong(e.run(zero).toVector(), v) == 0);
		smartPipeline<float> q; // the input is used again
		auto k = q.knob("k", 0, 0, 10);
		q.add("add", addNumber, q.input(), k);
		late(); CHECK(wrong(q.run(shared).toVector(), v) == 0);
		if (location == smartUnified)
		{
			late(); CHECK(wrong(q.run().toVector(), v) == 0);
			const auto before = q.settings(); k = 2;
			late(); { const smartChange c = q.compare(before, "add"); CHECK(c.largest == 2 && c.average == 2 && wrong(q.layer("add").toVector(), v + 2) == 0); }
		}
		smartPipeline<float> w; // a stage that writes to what the other GPU still reads
		w.add("fill", fillExtra, shared);
		late(); { smartOnDevice gpu(writer); smartWait(); }
		smartMemory<float> seen; { smartOnDevice gpu(writer); seen = smartOwn<float>(n); smartLaunch(readLate, n, shared, seen, 100000); }
		(void)w.run(zero); CHECK(wrong(seen.toVector(), v) == 0); CHECK(wrong(shared.toVector(), -7) == 0);
	}
	const char *path = location == smartUnified ? "copies_unified.bin" : "copies_pinned.bin";
	late(); smartSave(shared, path); CHECK(wrong(smartLoad<float>(path).toVector(), v) == 0);
	late(); smartLoad(shared, path); { smartOnDevice gpu(writer); smartWait(); } CHECK(wrong(shared.toVector(), v - 1) == 0); // not written again after this
	remove(path);
	late(); shared = std::vector<float>((size_t)n, -1.0f); { smartOnDevice gpu(writer); smartWait(); } CHECK(wrong(shared.toVector(), -1) == 0);
	}
	// memory of the other GPU
	smartMemory<float> one;
	{ smartOnDevice gpu(1); one = smartOwn<float>(n); smartLaunch(writeLate, n, one, 5.0f, 100000); }
	onCpu = one; CHECK(wrong(onCpu.toVector(), 5) == 0);
	{ smartOnDevice gpu(1); smartLaunch(writeLate, n, one, 6.0f, 100000); }
	zero = one; CHECK(wrong(zero.toVector(), 6) == 0);
	CHECK(smartCurrentDevice() == 0);
}
// arrays of the CPU do not wait for a kernel that has nothing to do with them
static void testNoWaiting()
{
	auto busy = smartOwn<float>(1000000);
	auto h = smartOwn<float, smartHost>(1000);
	h = h + 1;
	smartLaunch(writeLate, busy.size(), busy, 1.0f, 1000000);
	const auto start = std::chrono::steady_clock::now();
	h.slice(0, 999) = h.slice(1, 999) + 1;
	const double cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	smartWait();
	const double all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	CHECK(h(0) == 2 && h(998) == 2 && h(999) == 1);
	CHECK(all < 20 || cpu < all / 2); // on the CPU, the kernel is done before
}

template <int location> static void testShared()
{
	const smartSize n = 10000000;
	auto shared = smartOwn<float, location>(n);
	auto onCpu = smartOwn<float, smartHost>(n);
	auto zero = smartOwn<float>(n);
	smartMemory<float> one;
	{ smartOnDevice gpu(1); one = smartOwn<float>(n); }
	auto wrong = [&](float v) { long long bad = 0; for (smartSize i = 0; i < n; i++) bad += onCpu(i) != v; return bad; };
	for (int k = 1; k <= 3; k++)
	{
		one = one * 0 + k; zero = zero * 0 + k;
		shared = one + 1; onCpu = shared + 10; CHECK(wrong(k + 11.0f) == 0);  // GPU 1, then the CPU
		shared = zero + 2; one = shared + 10; onCpu = one; CHECK(wrong(k + 12.0f) == 0); // GPU 0, then GPU 1
		one = shared.copy() + 1; onCpu = one; CHECK(wrong(k + 3.0f) == 0);    // a temporary, freed while GPU 0 is the current one
		shared = zero + 0;
		shared.slice(0, n - 1) = shared.slice(1, n - 1) + one.slice(0, n - 1); // overlapping, on GPU 1
		onCpu = shared + 0; CHECK(onCpu(0) == 2 * k + 3 && onCpu(n / 2) == 2 * k + 3 && onCpu(n - 2) == 2 * k + 3 && onCpu(n - 1) == k);
		{ smartOnDevice gpu(1); shared = one * 2; }
		onCpu = shared + 0; CHECK(wrong(2 * k + 6.0f) == 0);
	}
	CHECK(smartCurrentDevice() == 0);
}

class Inside // smartFor does not work in a private function
{
	smartMemory<float> state = smartOwn<float>(4);
	void step() { state = state + 1; }
public:
	Inside() { step(); state += 1; }
	float value() const { return state.get(3); }
};

int main()
{
	try
	{
		testAll<float, smartDevice>(); testAll<double, smartDevice>(); testAll<int, smartDevice>(); testAll<unsigned char, smartDevice>();
		testAll<float, smartHost>(); testAll<int, smartHost>(); testAll<short, smartUnified>(); testAll<long long, smartPinnedHost>();
		testMemory<smartDevice>(); testMemory<smartHost>(); testMemory<smartPinnedHost>(); testMemory<smartUnified>();
		testPlaces(); testGuards();
		if (smartDeviceCount() > 1) { testShared<smartPinnedHost>(); testShared<smartUnified>(); testCopies<smartPinnedHost>(); testCopies<smartUnified>();
			testOtherGpu<smartPinnedHost>(); testOtherGpu<smartUnified>(); testTemporaryOfOtherGpu(); }
#ifdef SMART_CUDA
		testNoWaiting();
#endif
		CHECK(Inside().value() == 2);
		smartWait();
	}
	catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); failures++; }
	if (failures == 0) printf("All tests with operators passed\n");
	return failures != 0;
}
