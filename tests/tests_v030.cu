// Tests for the v0.3 core: own, keep, borrow and =. Compiled for the GPU and for the CPU
#include "smartCuda_lib/smartCuda_030.h"
#include <clocale>
#ifdef SMART_CUDA
#include "smartCuda_lib/smartCuda.h" // v0.2.1 can be used in the same file
#endif

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

__global__ void add(smartView<float> a, smartView<float> b, smartView<float, smartWrite> c)
{
	smartSize i = smartX();
	if (i < c.size()) c[i] = a[i] + b[i];
}
__global__ void markCell(smartView<int, smartWrite> a) { a(1, 2) = 7; }

static_assert(!std::is_copy_constructible<smartMemory<float>>::value, "an accidental copy must not compile");
static_assert(std::is_move_constructible<smartMemory<float>>::value, "memory can be returned from functions");
static_assert(!std::is_convertible<smartMemory<float, smartHost>, smartView<float, smartWrite>>::value, "CPU memory must not reach a kernel");
static_assert(!std::is_convertible<smartMemory<const float>, smartView<float, smartWrite>>::value, "read-only memory must stay read-only");
static_assert(std::is_same<decltype(smartMemory<float>().peek()), smartMemory<const float>>::value, "peek is read-only");
static_assert(std::is_same<decltype(smartMemory<const float>().copy()), smartMemory<float>>::value, "a copy can be changed");

#ifdef SMART_CUDA
static bool onGpu(const void *p)
{
	cudaPointerAttributes info;
	return cudaPointerGetAttributes(&info, p) == cudaSuccess && info.type == cudaMemoryTypeDevice;
}
static bool freed(const void *p) { return !onGpu(p); }
#else // there is no way to ask. leaks and double frees are found with -fsanitize=address
static bool onGpu(const void *p) { return p != NULL; }
static bool freed(const void *) { return true; }
#endif

static void testOwn()
{
	void *old;
	{
		auto a = smartOwn<float>(100);
		CHECK(a.size() == 100 && a.get(99) == 0 && a.device() == smartCurrentDevice());
		old = a.data();
		CHECK(onGpu(old));
		auto b = std::move(a);
		CHECK(b.data() == old && a.data() == NULL && a.size() == 0);
		std::vector<smartMemory<float>> list; // several arrays in a container
		for (int i = 0; i < 10; i++) list.push_back(smartOwn<float>(10));
	}
	CHECK(freed(old));
	auto c = smartOwn<int>(8);
	old = c.data();
	c.clean();
	CHECK(freed(old) && c.size() == 0);
	c.clean(); // nothing left to do
	CHECK_ERROR((void)smartOwn<float>(-1));
	CHECK_ERROR((void)smartOwn<float>(1LL << 50)); // more than there is
	CHECK(smartOwn<float>(0).size() == 0);
}

static void testKeep()
{
	float *p;
	{
		auto k = smartKeep<float>(10);
		k.slice(0, 1) = {5};
		p = k.data();
	}
	CHECK(smartKeptCount() == 1 && onGpu(p) && smartBorrow(p, 10).get(0) == 5); // still alive
	smartClean(p);
	CHECK(smartKeptCount() == 0 && freed(p));
	CHECK_ERROR(smartClean(p)); // not freed twice

	auto k = smartKeep<int, smartHost>(4);
	auto l = smartKeep<int, smartPinnedHost>(4);
	k.clean();
	CHECK(smartKeptCount() == 1);
	smartCleanAll();
	CHECK(smartKeptCount() == 0);
	CHECK_ERROR(l.clean()); // already cleaned
}

static void testBorrow()
{
#ifdef SMART_CUDA
	int *device, onStack[4] = {1, 2, 3, 4};
	CHECK(cudaMalloc((void **)&device, sizeof(onStack)) == cudaSuccess);
	{
		auto d = smartBorrow(device, 4);
		auto h = smartBorrow<smartHost>(onStack, 4);
		d = h;
		h(0) = 9;
		d.clean();
		CHECK(d.data() == NULL);
	}
	CHECK(onGpu(device) && smartBorrow(device, 2, 2).get(1, 1) == 4 && onStack[0] == 9);
	CHECK_ERROR((void)smartBorrow(onStack, 4)); // a CPU pointer as GPU memory
	CHECK_ERROR((void)smartBorrow<smartHost>(device, 4));
	CHECK_ERROR((void)smartBorrow((int *)NULL, 4));
	CHECK(cudaFree(device) == cudaSuccess); // ours to free, exactly once
#endif

	const std::vector<int> fixed = {1, 2, 3};
	CHECK(smartBorrow(fixed)(2) == 3);
	auto o = smartOwn<int>(3);
	o = smartBorrow(fixed);
	auto same = o.borrow();
	same.slice(0, 1) = {8};
	CHECK(o.get(0) == 8 && o.get(2) == 3);
}

template <int A, int B> static void checkCopy()
{
	std::vector<int> v(1000);
	for (int i = 0; i < 1000; i++) v[i] = i;
	auto a = smartOwn<int, A>(1000);
	auto b = smartOwn<int, B>(1000);
	void *before = b.data();
	a = v;
	b = a;
	CHECK(b.toVector() == v && b.data() == before);
	std::vector<int> back(1000);
	smartBorrow(back) = b;
	CHECK(back == v);
}

static void testCopy()
{
	checkCopy<smartHost, smartHost>();
	checkCopy<smartHost, smartDevice>();
	checkCopy<smartHost, smartPinnedHost>();
	checkCopy<smartDevice, smartHost>();
	checkCopy<smartDevice, smartDevice>();
	checkCopy<smartDevice, smartPinnedHost>();
	checkCopy<smartPinnedHost, smartHost>();
	checkCopy<smartPinnedHost, smartDevice>();
	checkCopy<smartPinnedHost, smartPinnedHost>();
	checkCopy<smartUnified, smartUnified>();
	checkCopy<smartUnified, smartHost>();
	checkCopy<smartUnified, smartDevice>();
	checkCopy<smartUnified, smartPinnedHost>();
	checkCopy<smartHost, smartUnified>();
	checkCopy<smartDevice, smartUnified>();
	checkCopy<smartPinnedHost, smartUnified>();

	auto a = smartOwn<float>(4, 3);
	float raw[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
	a = raw;
	CHECK(a.get(3, 2) == 11 && a.get(5) == 5);
	smartMemory<float, smartHost> h; // empty: takes the shape of what is copied in
	h = a;
	CHECK(h.sizeX() == 4 && h.sizeY() == 3 && h(1, 2) == 9);
	h = smartOwn<float>(12); // = always copies data, also from a temporary
	CHECK(h(11) == 0);
	a = a;
	CHECK(a.get(11) == 11);

	auto s = smartOwn<int>(2), t = smartOwn<int>(3);
	s = {1, 2};
	t = {3, 4, 5};
	int *sBefore = s.data(), *tBefore = t.data();
	swap(s, t);
	CHECK(s.data() == tBefore && t.data() == sBefore && s.size() == 3 && s.get(2) == 5 && t.get(0) == 1);

	CHECK_ERROR(a = std::vector<float>(5));
	CHECK_ERROR((h(0, 3)));
	CHECK_ERROR(a.get(12));
	auto line = smartOwn<float>(10);
	CHECK_ERROR(line.slice(0, 5) = line.slice(2, 5)); // overlap
}

static void testSlice()
{
	auto a = smartOwn<int>(4, 5, 3);
	std::vector<int> v(60);
	for (int i = 0; i < 60; i++) v[i] = i;
	a = v;
	auto plane = a.slice(1, 1);
	CHECK(plane.size() == 20 && plane.get(0) == 20);
	auto row = plane.slice(2, 1); // a plane is 2D, so its slices are rows
	CHECK(row.size() == 4 && row.get(3) == 31);
	row = {-1, -2, -3, -4};
	CHECK(a.get(3, 2, 1) == -4 && a.get(0, 3, 1) == 32);
	CHECK_ERROR(a.slice(2, 2));
	CHECK_ERROR(a.slice(-1, 1));
}

static void testKernels()
{
	const int n = 1000;
	auto a = smartOwn<float>(n), c = smartOwn<float>(n);
	auto pinned = smartOwn<float, smartPinnedHost>(n); // the GPU can use it directly
	for (int i = 0; i < n; i++) pinned(i) = i;
	a = pinned;
	smartLaunch(add, n, a, pinned, c);
	smartWait();
	CHECK(c.get(999) == 1998);
	auto grid = smartOwn<int>(4, 5);
#ifdef SMART_CUDA
	add<<<8, 128>>>(a, c, c);
	smartWait();
	CHECK(c.get(999) == 2997);
	add<<<1, 1 << 20>>>(a, a, c); // too many threads for a block
	CHECK_ERROR(smartWait());
	smartWait(); // and only reported once
	markCell<<<1, 1>>>(grid);
#else
	smartLaunch(markCell, 1, grid);
#endif
	CHECK(grid.get(1, 2) == 7 && grid.get(9) == 7);
}

__global__ void count1(smartView<int, smartWrite> a, int by) { if (smartX() < a.size()) atomicAdd(&a[smartX()], by); }
__global__ void count2(smartView<int, smartWrite> a) { if (smartX() < a.sizeX() && smartY() < a.sizeY()) atomicAdd(&a(smartX(), smartY()), 1); }
__global__ void count3(smartView<int, smartWrite> a)
{
	if (smartX() < a.sizeX() && smartY() < a.sizeY() && smartZ() < a.sizeZ()) atomicAdd(&a(smartX(), smartY(), smartZ()), 1);
}
// a function for both, small vectors and the other atomics
smartAnywhere float lengthOf(float3 v) { return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z); }
smartCompute limits(smartView<float> a, smartView<float, smartWrite> low, smartView<float, smartWrite> high, smartView<unsigned int, smartWrite> first)
{
	smartSize i = smartX();
	if (i >= a.size()) return;
	atomicMin((int *)&low[0], (int)a[i]);
	atomicMax((int *)&high[0], (int)a[i]);
	if (atomicCAS(&first[0], 0u, (unsigned int)i + 1) == 0) atomicExch(&first[1], 1u); // only one thread gets here
	atomicSub(&first[2], 1u);
	atomicAdd(&high[1], 0.5f);
}
template <typename A, typename B> smartCompute convert(smartView<A> a, smartView<B, smartWrite> b) { if (smartX() < a.size()) b[smartX()] = (B)a[smartX()]; }
template <typename T> __global__ void twice(smartView<T, smartWrite> a) { if (smartX() < a.size()) a[smartX()] *= 2; }

static bool allEqual(const std::vector<int> &v, int value) { for (int x : v) if (x != value) return false; return !v.empty(); }

static void testLaunch()
{
	for (int n : {1, 255, 256, 257, 100003}) // every element exactly once
	{
		auto a = smartOwn<int>(n);
		smartLaunch(count1, n, a, 3);
		CHECK(allEqual(a.toVector(), 3));
	}
	auto b = smartOwn<int>(33, 1), c = smartOwn<int>(33, 17), d = smartOwn<int>(1, 40), e = smartOwn<int>(9, 17, 5);
	smartLaunch(count2, b.shape(), b);
	smartLaunch(count2, {33, 17}, c);
	smartLaunch(count2, d.shape(), d);
	smartLaunch(count3, e.shape(), e);
	CHECK(allEqual(b.toVector(), 1) && allEqual(c.toVector(), 1) && allEqual(d.toVector(), 1) && allEqual(e.toVector(), 1));
	smartLaunch(twice<int>, c.sizeX(), c.slice(16, 1)); // a temporary slice, and a template kernel
	CHECK(c.get(32, 16) == 2 && c.get(32, 15) == 1);
	auto whole = smartOwn<int>(1000);
	auto real = smartOwn<float>(1000);
	smartLaunch(count1, 1000, whole, 7);
	smartLaunch((convert<int, float>), 1000, whole, real); // parentheses, because of the comma
	CHECK(real.get(999) == 7 && lengthOf(make_float3(2, 3, 6)) == 7);
	real.slice(500, 2) = {-20, 90};
	auto low = smartOwn<float>(1), high = smartOwn<float>(2);
	auto first = smartOwn<unsigned int>(3);
	smartLaunch(limits, 1000, real, low, high, first);
	auto lowest = low.toVector(), highest = high.toVector();
	int bits[2];
	memcpy(&bits[0], &lowest[0], 4);
	memcpy(&bits[1], &highest[0], 4);
	CHECK(bits[0] == -20 && bits[1] == 90 && highest[1] == 500 && first.get(0) >= 1 && first.get(1) == 1 && first.get(2) == 0u - 1000u);
	smartLaunch(count1, 0, b, 1);
	CHECK(allEqual(b.toVector(), 1));
	CHECK_ERROR(smartLaunch(count1, -1, b, 1));
#ifdef SMART_CUDA
	CHECK_ERROR(smartLaunch(count2, {1, 1LL << 40}, b));
#endif
	CHECK_ERROR((void)smartOwn<int>(2, 2, 2, 2).shape());

	if (smartDeviceCount() < 2) return;
	int before = smartCurrentDevice();
	smartMemory<int> other;
	{ smartOnDevice gpu(before == 0 ? 1 : 0); other = std::vector<int>(1000, 1); }
	smartLaunch(count1, 1000, other, 4); // on the other GPU, by itself
	CHECK(allEqual(other.toVector(), 5) && smartCurrentDevice() == before);
	auto here = smartOwn<float>(4), result = smartOwn<float>(4);
	smartMemory<float> there;
	{ smartOnDevice gpu(before == 0 ? 1 : 0); there = here; }
	CHECK_ERROR(smartLaunch(add, 4, here, there, result));
}

static void testDevices()
{
	int before = smartCurrentDevice();
	CHECK_ERROR(smartOnDevice gpu(9999));
	CHECK(smartCurrentDevice() == before);
	smartWait(); // reported once, not again by the next call
	if (smartDeviceCount() < 2) { printf("copies between two GPUs: skipped, only one GPU\n"); return; }
	auto a = smartOwn<int>(1000);
	std::vector<int> v(1000, 42);
	a = v;
	smartMemory<int> b;
	{
		smartOnDevice gpu(before == 0 ? 1 : 0);
		b = a;
	}
	CHECK(smartCurrentDevice() == before && b.device() != a.device() && smartBorrow(b.data(), 1000).device() == b.device());
	CHECK(b.toVector() == v);
	printf("copies between two GPUs: tested\n");
}

static void testMeasure()
{
	for (int n : {1, 255, 4096, 300001}) // fewer and more elements than threads
	{
		auto a = smartOwn<int>(n);
		std::vector<int> v(n);
		for (int i = 0; i < n; i++) v[i] = i - 5;
		a = v;
		smartStats s = smartMeasure(a), h = smartMeasure(smartBorrow(v));
		CHECK(s.low == -5 && s.high == n - 6 && s.count == n && s.bad == 0 && fabs(s.mean - ((n - 1) / 2.0 - 5)) < 1e-6);
		CHECK(h.low == s.low && h.high == s.high && h.mean == s.mean && h.count == s.count);
	}
	auto b = smartOwn<float>(4);
	b = {NAN, 2, INFINITY, 4};
	auto small = smartOwn<short>(3); // negative ones too
	small = {-5, 2, -7};
	const smartStats t = smartMeasure(small);
	CHECK(t.low == -7 && t.high == 2 && t.sum == -10);
	smartStats s = smartMeasure(b);
	CHECK(s.low == 2 && s.high == 4 && s.mean == 3 && s.bad == 2 && s.count == 2);
}

__global__ void addTo(smartView<float> in, smartView<float, smartWrite> out, float value)
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i < in.sizeX() && j < in.sizeY() && k < in.sizeZ()) out(i, j, k) = in(i, j, k) + value;
}
__global__ void multiply(smartView<float> in, smartView<float, smartWrite> out, smartView<float> by)
{
	if (smartX() < in.size()) out[smartX()] = in[smartX()] * by[smartX()];
}

static void testPipeline()
{
	auto by = smartOwn<float>(4);
	by = {1, 2, 3, 4};
	int calls = 0;
	smartPipeline<float> p;
	CHECK_ERROR(p.layer(0)); // not run yet
	p.add("add", addTo, 1); // an int for a float parameter
	p.add("multiply", multiply, by);
	p.add("own function", [&calls](const smartMemory<float> &in, smartMemory<float> &out) { calls++; smartLaunch(addTo, in.shape(), in, out, 0.5f); });

	std::vector<float> input = {1, 1, 1, 1};
	auto result = p.run(smartBorrow(input)); // from the CPU
	CHECK(result.toVector() == std::vector<float>({2.5f, 4.5f, 6.5f, 8.5f}) && calls == 1);
	CHECK(p.size() == 3 && p.layer(0).get(3) == 1 && p.layer("add").get(3) == 2 && p.layer(2).get(3) == 8 && p.layer("input").get(0) == 1);
	CHECK(!strcmp(p.name(2), "multiply") && p.milliseconds(1) >= 0 && p.milliseconds() >= p.milliseconds(1));

	float *before = p.layer(1).data();
	input[0] = 9;
	auto onGpu = smartOwn<float>(4);
	onGpu = input;
	CHECK(p.run(onGpu).get(0) == 10.5f && p.layer(1).data() == before && p.layer(0).data() == onGpu.data()); // memory is used again, and the input is borrowed

	// input that goes away, or that belongs to the pipeline itself
	{
		auto temporary = smartOwn<float>(4);
		temporary = {1, 2, 3, 4};
		float *kept = temporary.data();
		p.run(std::move(temporary));
		CHECK(temporary.data() == NULL && p.layer(0).data() == kept && p.layer(0).owns() == false);
	}
	CHECK(p.layer(0).toVector() == std::vector<float>({1, 2, 3, 4}) && p.layer(3).get(3) == 20.5f);
	CHECK(p.run(p.layer(0)).get(3) == 20.5f && p.layer(0).get(3) == 4); // the input that it took over
	CHECK(p.run(p.layer(3)).get(0) == 4 && p.layer(0).get(0) == 2.5f); // its own result
	auto last = p.layer(3);
	CHECK(p.run(last).get(0) == 5.5f && p.layer(0).get(0) == 4);
	smartPipeline<float> half; // its own memory, with another shape
	half.add("add", addTo, 1.0f);
	half.run(onGpu);
	CHECK(half.run(half.layer(1).slice(0, 2)).toVector() == std::vector<float>({11, 3}));
	const std::vector<float> fixed = {1, 1, 1, 1};
	CHECK(p.run(smartBorrow(fixed)).get(3) == 8.5f && p.run(smartBorrow(input)).get(0) == 10.5f && p.run(p.layer(0)).get(0) == 10.5f);
	smartBorrow(onGpu.data(), 4) = input;
	CHECK(p.run(smartBorrow((const float *)onGpu.data(), 4)).get(0) == 10.5f && p.layer(0).data() != onGpu.data()); // read-only: copied
	CHECK(p.run(onGpu).get(0) == 10.5f && p.run(onGpu.slice(0, 4)).get(0) == 10.5f && p.layer(0).data() == onGpu.data());

	p.enable("multiply", false);
	CHECK(p.run(onGpu).get(3) == 2.5f && p.layer("multiply").data() == p.layer("add").data());
	p.enable("own function", false);
	CHECK(p.run(onGpu).get(3) == 2);
	p.enable("multiply");
	CHECK_ERROR(p.enable("nothing"));
	CHECK_ERROR(p.enable("input", false));
	CHECK_ERROR(p.layer(4));
	CHECK_ERROR(p.run(smartMemory<float>()));

	auto grid = smartOwn<float>(30, 20); // another size
	smartPipeline<float> q;
	q.add("add", addTo, 2.0f);
	q.run(onGpu);
	CHECK(q.run(grid).sizeY() == 20);
	q.add("again", addTo, 2.0f); // after a run
	CHECK(q.run(grid.slice(0, 1)).get(5) == 4);

	q.add("wrong", [](const smartMemory<float> &, smartMemory<float> &out) { (void)out.slice(0, 1000000); });
	try { q.run(grid); CHECK(false); }
	catch (const smartError &e) { CHECK(strstr(e.what(), "Smart CUDA: stage wrong: slice of") == e.what()); }
	CHECK(smartPipeline<float>().run(grid.slice(0, 2)).data() != NULL);

	if (smartDeviceCount() < 2) return;
	int current = smartCurrentDevice();
	smartMemory<float> other;
	{ smartOnDevice gpu(current == 0 ? 1 : 0); other = onGpu; }
	smartPipeline<float> r;
	r.add("add", addTo, 1.0f);
	auto there = r.run(other);
	CHECK(there.device() != current && there.get(0) == 10 && r.milliseconds() >= 0 && smartCurrentDevice() == current);
	CHECK(r.run(onGpu).device() == current); // and back
}

// stages with an output shape of their own
smartCompute half(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i < out.sizeX() && j < out.sizeY() && k < out.sizeZ()) out(i, j, k) = in(2 * i, 2 * j) + 100 * k;
}
smartCompute addRow(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i >= out.sizeX() || j >= out.sizeY() || k >= out.sizeZ()) return;
	float sum = 0;
	for (smartSize x = 0; x < in.sizeX(); x++) sum += in(x, j, k);
	out(i, j, k) = sum;
}
static void testPipelineShapes()
{
	auto a = smartOwn<float>(8, 6);
	std::vector<float> v(48);
	for (int i = 0; i < 48; i++) v[i] = (float)i;
	a = v;
	smartPipeline<float> p;
	p.add("add", addTo, 1.0f);
	p.add("half", {4, 3, 2}, half);                // to 3D
	p.add("rows", {1, 0, 0}, addRow);              // 0: the same as before
	p.add("again", addTo, 1.0f);                   // no shape: the same as before
	p.add("all", {1, 1}, [](const smartMemory<float> &in, smartMemory<float> &out) { // z is not given: 1
		float sum = 0;
		for (float x : in.toVector()) sum += x;
		out = {sum};
	});
	auto result = p.run(a);
	CHECK(p.layer("half").sizeX() == 4 && p.layer("half").sizeY() == 3 && p.layer("half").sizeZ() == 2);
	CHECK(p.layer("half").get(3, 2, 1) == 6 + 8 * 4 + 1 + 100 && p.layer(3).sizeX() == 1 && p.layer(3).sizeY() == 3 && p.layer(3).sizeZ() == 2);
	CHECK(p.layer("rows").toVector() == std::vector<float>({16, 80, 144, 416, 480, 544}));
	CHECK(p.layer("again").sizeZ() == 2 && result.size() == 1 && result.get(0) == 1686);

	CHECK(p.resizes(2) && !p.resizes(1) && !p.resizes(4) && !p.resizes(0) && !p.resizes(9));
	CHECK_ERROR(p.enable("half", false));
	p.enable("half");
	p.enable("again", false);                      // the stage after it gets what "rows" made
	CHECK(p.run(a).get(0) == 1680 && p.layer("again").data() == p.layer("rows").data());
	CHECK_ERROR(p.add("wrong", {-1}, half));
	CHECK(p.size() == 5);
	p.save("test_layers");                         // 3D layers as tiles

	auto larger = smartOwn<float>(20, 10);         // another input: only what is not given changes
	p.run(larger);
	CHECK(p.layer("add").sizeX() == 20 && p.layer("half").sizeX() == 4);

	smartPipeline<float> four;                     // 4D, with a function
	four.add("4D", {2, 2, 2, 3}, [](const smartMemory<float> &in, smartMemory<float> &out) { out = in.slice(0, 3); });
	CHECK(four.run(a).sizeW() == 3 && four.layer(1).get(1, 1, 1, 2) == 23);
	smartPipeline<float> huge;                     // too much memory: says so, and works after that
	huge.add("huge", {1LL << 40}, half);
	for (int i = 0; i < 2; i++) CHECK_ERROR(huge.run(a));

	auto cube = smartOwn<int>(2, 2, 5);
	smartFor(i, 20, cube) { cube[i] = (int)i; };
	auto tiles = smartTiles(cube, 0, -1);
	CHECK(tiles.sizeX() == 6 && tiles.sizeY() == 4 && tiles.sizeZ() == 1);
	CHECK(tiles.toVector() == std::vector<int>({0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11, 12, 13, 16, 17, -1, -1, 14, 15, 18, 19, -1, -1}));
	auto column = smartTiles(cube.peek(), 1);
	CHECK(column.sizeX() == 2 && column.sizeY() == 10 && smartTiles(cube.slice(0, 1), 7).size() == 4);
	CHECK_ERROR((void)smartTiles(cube, -1));
	CHECK_ERROR((void)smartTiles(smartMemory<int>()));
}

// branches and joins
smartCompute mixTwo(smartView<float> a, smartView<float> b, smartView<float, smartWrite> out, float how)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = a(i, j) + how * b(i, j);
}
smartCompute above(smartView<float> in, smartView<int, smartWrite> out, float level)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = in(i, j) > level;
}
smartCompute paint(smartView<int> where, smartView<float> light, smartView<uchar4, smartWrite> out, smartView<float> weights)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = make_uchar4((unsigned char)(255 * where(i, j)), (unsigned char)(light(i, j) * weights[0]), 0, 255);
}
smartCompute spin(smartView<float> in, smartView<float, smartWrite> out, int rounds) // slow on purpose
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float v = in(i, j);
	for (int r = 0; r < rounds; r++) v = v * 0.5f + 1;
	out(i, j) = v;
}
static void testPipelineGraph()
{
	auto a = smartOwn<float>(6, 4), rain = smartOwn<float>(6, 4), weights = smartOwn<float>(1);
	std::vector<float> v(24), r(24, 100.0f);
	for (int i = 0; i < 24; i++) v[i] = (float)i;
	a = v; rain = r; weights = {2};

	smartPipeline p; // float
	auto water = p.input<float>("rain");
	auto plus = p.add("plus", addTo, 1.0f);                            // reads the input, not the rain
	auto more = p.add("more", addTo, p.input(), 10.0f);                // a branch
	auto both = p.add("both", mixTwo, plus, more, 2.0f);               // joined: 3 v + 21
	auto large = p.add("large", above, both, 50.0f);                   // another type
	auto wet = p.add("wet", mixTwo, both, water, 1.0f);
	auto picture = p.add("picture", paint, large, plus, weights);      // the output has the type of the kernel
	auto count = p.add("count", {1}, [](const smartMemory<int> &in, const smartMemory<float> &, smartMemory<int> &out) {
		int sum = 0;
		for (int x : in.toVector()) sum += x;
		out = {sum};
	}, large, wet);
	static_assert(std::is_same<decltype(large), smartLayer<int>>::value && std::is_same<decltype(picture), smartLayer<uchar4>>::value && std::is_same<decltype(count), smartLayer<int>>::value, "types come from the kernel");

	CHECK_ERROR(p.run(a));                                             // no rain yet
	p.setInput(water, rain);
	auto last = p.run(a);
	CHECK(last.size() == 0 && p.size() == 8);                          // the last layer is int
	CHECK(p.layer(both).get(5, 3) == 3 * 23 + 21 && p.layer(wet).get(0) == 121 && p.layer(count).get(0) == 14);
	CHECK(p.layer(large).get(9) == 0 && p.layer(large).get(10) == 1);
	CHECK(p.layer(picture).get(5, 3).x == 255 && p.layer(picture).get(5, 3).y == 48 && p.layer(picture).get(0).x == 0);
	CHECK(p.layer<int>("large").get(23) == 1 && p.layer<uchar4>(7).size() == 24);
	CHECK_ERROR((void)p.layer("large"));                               // it is int
	CHECK(p.reads(4) == std::vector<int>({2, 3}) && p.reads(0).empty());
	CHECK(p.isNumber(5) && !p.isPicture(5) && p.isPicture(7) && p.numbers(5).get(23) == 1);
	CHECK_ERROR((void)p.numbers(7));
	for (int i = 0; i <= p.size(); i++) CHECK(p.milliseconds(i) >= 0 && p.milliseconds() >= p.milliseconds(i) * 0.999f);

	// inputs stay, and can change one at a time
	{
		std::vector<float> dry(24, 0.0f);       // from the CPU: copied
		p.setInput(water, smartBorrow<smartHost>(dry.data(), 6, 4));
	}
	p.run();
	CHECK(p.layer(wet).get(0) == 21 && p.layer(0).data() == a.data());
	p.setInput(water, smartOwn<float>(6, 4));        // taken over
	p.run();
	CHECK(p.layer(water).get(3) == 0 && p.layer(wet).get(0) == 21);
	p.setInput(water, p.layer(both));                // its own layer
	p.run();
	CHECK(p.layer(wet).get(0) == 42 && p.layer(water).data() != p.layer(both).data());
	auto shared = smartOwn<float, smartUnified>(6, 4);
	shared = std::vector<float>(24, 3.0f);
	auto temporary = [&] { auto t = smartOwn<float, smartUnified>(6, 4); t = shared; return t; };
	p.setInput(water, temporary());                  // unified: copied, because it is freed here
	shared = std::vector<float>(24, 5.0f);
	p.run();
	CHECK(p.layer(water).get(3) == 3);
	p.setInput(water, shared.borrow());              // a borrow stays live
	shared = std::vector<float>(24, 7.0f);
	p.run();
	CHECK(p.layer(water).get(3) == 7);
	{
		smartPipeline<float> direct;
		direct.add("same", [](const smartMemory<float> &in, smartMemory<float> &out) { out = in; });
		CHECK(direct.run(temporary()).get(0) == 7 && direct.run().get(23) == 7);
		auto one = smartOwn<float>(6, 4);
		one = std::vector<float>(24, 1.0f);
		CHECK(direct.run(one + one).get(5) == 2 && direct.run(one * 3).get(5) == 3); // the result of operators
	}
	auto image = smartOwn<uchar4>(6, 4);
	CHECK_ERROR(p.setInput(both, a));                // not an input
	CHECK_ERROR(p.run(smartMemory<float>()));
	p.setInput(p.input(), a);

	// a branch that is off passes its first input on
	p.enable("more", false);
	p.run();
	CHECK(p.layer(both).get(1) == 2 + 2 * 1 && p.layer(more).data() == a.data() && p.milliseconds(3) == 0);
	p.enable("more");
	CHECK(p.canDisable(4) && !p.canDisable(5) && !p.canDisable(1) && !p.canDisable(0));
	CHECK_ERROR(p.enable("large", false));      // float to int
	CHECK_ERROR(p.enable("rain", false));

	// mistakes
	smartPipeline other;
	auto foreign = other.add("plus", addTo, 1.0f);
	CHECK_ERROR(p.add("x", addTo, foreign, 1.0f));
	CHECK_ERROR(p.add("both", addTo, plus, 1.0f));                     // the name is used
	CHECK_ERROR(p.add("x", addTo, 1.0f));                              // the stage before is int
	CHECK_ERROR(p.layer(foreign));
	CHECK(p.size() == 8);

	// the graph, and all layers
	p.run();
	const std::string graph = p.graph();
	CHECK(graph.find("n2 -> n4;") != std::string::npos && graph.find("n3 -> n4;") != std::string::npos && graph.find("6 x 4 x 1 int") != std::string::npos);
	p.save("test_graph");
	FILE *table = fopen("test_graph/layers.txt", "r");
	char line[300] = "";
	bool found = false;
	while (table && fgets(line, sizeof(line), table)) if (strstr(line, "plus, more")) found = true;
	if (table) fclose(table);
	CHECK(found);
	auto all = p.overview(300, 240);
	CHECK(all.sizeX() == 300 && all.sizeY() == 240);
	auto places = p.placesFor(300, 240);
	CHECK(places.columns * places.w <= 300 && (9 + places.columns - 1) / places.columns * places.h <= 240);

	// auto parameters: types from the layers
	smartPipeline<float> q;
	auto same = q.add("same", [](const auto &in, auto &out) { out = in; });
	q.add("sum", [](const auto &x, const auto &y, auto &out) { smartLaunch(mixTwo, out.shape(), x, y, out, 1.0f); }, same, q.input());
	CHECK(q.run(a).get(5) == 10);

	// a pipeline that reads the layer of another one. on one GPU, no waiting is needed
	smartPipeline<float> next;
	next.add("plus", addTo, 5.0f);
	CHECK(next.run(p.layer(both)).get(0) == 26 && next.layer(0).data() == p.layer(both).data());
	next.wait();

	// sync: what is before it is done when the next stage starts
	std::vector<float> seen(1);
	auto pinned = smartOwn<float, smartPinnedHost>(1 << 16);
	smartPipeline<float> s;
	s.add("slow", spin, 20000);
	s.add("outside", [&](const smartMemory<float> &in, smartMemory<float> &out) { out = in; smartLaunch(spin, in.size(), in, smartBorrow(pinned.data(), 1 << 16), 20000); });
	s.sync();
	s.add("after", [&](const smartMemory<float> &in, smartMemory<float> &out) { seen[0] = pinned(65535); out = in; });
	auto big = smartOwn<float>(1 << 16);
	s.run(big);
	CHECK(fabsf(seen[0] - 2) < 1e-5f);

	// devices
	CHECK_ERROR(p.useDevice(smartDeviceCount()));
	CHECK_ERROR(p.useDevice("both", -1));
	CHECK_ERROR(p.useDevice("nothing", 0));
	if (smartDeviceCount() < 2) return;
	const int here = smartCurrentDevice(), there = here == 0 ? 1 : 0;
	const std::vector<float> expected = p.layer(wet).toVector();
	p.useDevice("more", there);
	p.useDevice("large", there);
	for (int round = 0; round < 3; round++)
	{
		p.run();
		CHECK(p.layer(more).device() == there && p.layer(large).device() == there && p.layer(both).device() == here && p.layer(picture).device() == here);
		CHECK(p.layer(wet).toVector() == expected && p.layer(count).get(0) == 14 && smartCurrentDevice() == here);
	}
	a.slice(0, 1) = {5, 5, 5, 5, 5, 5}; // the copies on the other GPU are made again
	p.run();
	CHECK(p.layer(more).get(0) == 15 && p.layer(both).get(0) == 36);
	CHECK(p.milliseconds() > 0 && p.milliseconds(3) > 0 && p.graph().find("on GPU") != std::string::npos);
	p.wait();
	(void)p.overview(300, 240);
	smartPipeline<float> moved; // all of it
	moved.useDevice(there);
	moved.add("plus", addTo, 1.0f);
	CHECK(moved.run(a).device() == there && moved.layer(1).get(0) == 6 && moved.layer(0).device() == here);
	CHECK(moved.run(smartBorrow(v)).get(3) == 4 && moved.layer(0).device() == there);
	CHECK(next.run(moved.layer(1)).device() == there && next.layer(1).get(3) == 9);
}

// knobs, versions and settings
static void testPipelineTuning()
{
	auto a = smartOwn<float>(6, 4);
	std::vector<float> v(24);
	for (int i = 0; i < 24; i++) v[i] = (float)i;
	a = v;
	smartPipeline<float> p;
	auto plus = p.knob("plus", 1.0f, 0, 50);
	auto level = p.knob("level", 10, 0, 100);
	static_assert(std::is_same<decltype(level), smartKnob<int>>::value, "a knob has the type of its start");
	auto added = p.add("added", addTo, plus);
	auto large = p.add("large", above, added, level);          // int to float, as for normal arguments
	auto sum = p.add("sum", mixTwo, added, p.input(), plus);
	auto last = p.add("last", [plus](const smartMemory<float> &in, smartMemory<float> &out) { smartLaunch(addTo, in.shape(), in, out, plus * 100); });
	CHECK(p.run(a).get(3) == 4 + 3 + 100 && p.layer(large).get(9) == 0 && p.layer(large).get(10) == 1);
	plus = 2;
	p.turn("level", 5);
	CHECK(level == 5 && plus.get() == 2 && p.knobs().size() == 2 && p.knobs()[0]->step == 0.5 && p.knobs()[1]->step == 1);
	CHECK(p.run().get(3) == 5 + 2 * 3 + 200 && p.layer(large).get(3) == 0 && p.layer(large).get(4) == 1);
	CHECK_ERROR(plus = 51.0f);
	CHECK_ERROR(plus = NAN);
	CHECK_ERROR(p.turn("level", -1));
	CHECK_ERROR(p.turn("nothing", 1));
	CHECK_ERROR(p.knob("plus", 1, 0, 2));
	CHECK_ERROR(p.knob("x", 5, 0, 2));
	CHECK_ERROR((void)smartKnob<int>().get());
	CHECK(plus == 2);

	// versions
	p.addVersion("added", "twice", [](const smartMemory<float> &in, smartMemory<float> &out) { smartLaunch(mixTwo, in.shape(), in, in, out, 1.0f); });
	p.addVersion("sum", "other", mixTwo, p.input(), p.input(), 3.0f); // reads other layers
	CHECK(p.versions(1) == 2 && p.version(1) == 0 && p.versions(2) == 1 && p.versions(0) == 0 && std::string(p.versionName(1)) == "added");
	CHECK(p.run().get(3) == 5 + 2 * 3 + 200);                  // nothing is chosen yet
	const smartSettings first = p.settings();
	p.chooseVersion("added", "twice");
	CHECK(p.run().get(3) == 6 + 6 + 200 && std::string(p.versionName(1)) == "twice");
	p.chooseVersion("sum", 1);
	p.run();
	CHECK(p.layer(sum).get(3) == 3 + 9 && p.reads(3) == std::vector<int>({0, 0}));
	CHECK_ERROR(p.chooseVersion("sum", 2));
	CHECK_ERROR(p.chooseVersion("sum", "nothing"));
	CHECK_ERROR(p.addVersion("sum", "other", mixTwo, p.input(), p.input(), 3.0f)); // the name is used
	CHECK_ERROR(p.addVersion("sum", "x", addTo, 3.0f));               // reads one layer instead of two
	CHECK_ERROR(p.addVersion("sum", "x", mixTwo, sum, p.input(), 1.0f)); // itself
	CHECK_ERROR(p.addVersion("large", "x", addTo, 1.0f));             // another type
	CHECK_ERROR(p.addVersion("nothing", "x", addTo, 1.0f));
	const auto after = p.add("after", addTo, 0.0f);                    // add() still adds
	CHECK(p.size() == 5 && p.versions(5) == 1 && p.reads(5) == std::vector<int>({4}));

	// comparing: both run on the same input, and the current settings stay
	p.run();
	const float now = p.layer(sum).get(3);
	smartChange change = p.compare(first, sum);
	CHECK(change.count == 24 && change.different == 23 && change.largest == 23 - 2 && p.layer(sum).get(3) == now); // 3 v + 2 before, 4 v now: v = 2 is the same
	CHECK(change.difference.get(5) == 3 && change.difference.sizeX() == 6 && change.before->numbers().get(5) == 17);
	CHECK(fabs(change.average - (2 + 1 + 21 * 22 / 2) / 24.0) < 1e-6);
	CHECK(change.millisecondsBefore > 0 && change.allMillisecondsNow >= change.millisecondsNow);
	CHECK(p.compare(p.settings(), "after").different == 0 && p.compare(first, 0).different == 0);
	CHECK(p.compare(first, "large").largest == 1);                     // int
	{
		smartPipeline<float> bad;
		auto shift = bad.knob("shift", 0.0f, 0, 1);
		bad.add("nan", [shift](const smartMemory<float> &in, smartMemory<float> &out) { std::vector<float> x((size_t)in.size(), 1.0f); if (shift > 0) x[2] = NAN; out = x; });
		bad.run(a);
		const auto good = bad.settings();
		shift = 1;
		CHECK(bad.compare(good, 1).different == 1 && bad.compare(good, 1).largest == INFINITY);
		CHECK(bad.compare(bad.settings(), 1).different == 0);          // NaN in both
	}

	// settings
	p.enable("added", false);
	p.saveSettings("test_settings.txt");
	const float saved = p.run().get(7);
	p.useSettings(first);
	CHECK(p.enabled(1) && p.version(3) == 0 && p.run().get(7) != saved);
	p.loadSettings("test_settings.txt");
	CHECK(!p.enabled(1) && p.version(1) == 1 && p.version(3) == 1 && p.run().get(7) == saved);
	smartSettings wrong = first;
	wrong.stages.push_back({"nothing", "x", true});
	CHECK_ERROR(p.useSettings(wrong));
	CHECK(!p.enabled(1) && p.version(3) == 1);                         // nothing changed
	CHECK_ERROR(p.compare(wrong, sum));
	CHECK(p.run().get(7) == saved);
	for (const char *text : {"knob\tplus\n", "knob\tplus\t3x\n", "hello\n", "stage\tsum\tmaybe\tsum\n", "knob\tplus\t99\n"})
	{
		FILE *f = fopen("test_settings.txt", "w");
		fputs(text, f);
		fclose(f);
		CHECK_ERROR(p.loadSettings("test_settings.txt"));
	}
	CHECK(plus == 2);
	remove("test_settings.txt");
	CHECK_ERROR(p.loadSettings("test_settings.txt"));
	p.save("test_graph");                                              // also writes the settings
	p.useSettings(first);
	p.loadSettings("test_graph/settings.txt");
	CHECK(p.version(3) == 1);
	(void)last; (void)after;

	if (smartDeviceCount() < 2) return;
	p.useSettings(first);
	p.useDevice("added", smartCurrentDevice() == 0 ? 1 : 0);
	p.run();
	p.enable("added", false); // now its layer is on this GPU, and was on the other one
	CHECK(p.compare(first, "added").largest == 2);
}

// one array for the CPU and the GPU
static void testUnified()
{
	auto a = smartOwn<float, smartUnified>(100, 30);
	CHECK(a(99, 29) == 0 && a.device() == smartCurrentDevice());
	for (int round = 0; round < 5; round++) // the CPU and the GPU take turns
	{
		for (int j = 0; j < 30; j++) for (int i = 0; i < 100; i++) a(i, j) += 1;
		smartLaunch(twice<float>, a.size(), a);
		smartWait();
	}
	CHECK(a(0, 0) == 62 && a(99, 29) == 62 && a.get(50, 3) == 62);
	smartStats s = smartMeasure(a);
	CHECK(s.low == 62 && s.count == 3000);

	auto k = smartKeep<int, smartUnified>(4);
	auto same = smartBorrow<smartUnified>(k.data(), 4);
	same(2) = 5;
	CHECK(k.get(2) == 5 && smartKeptCount() == 1);
	k.clean();
	CHECK(smartKeptCount() == 0);
#ifdef SMART_CUDA
	int onStack[4];
	auto onGpu = smartOwn<int>(4);
	CHECK_ERROR((void)smartBorrow<smartUnified>(onStack, 4));
	CHECK_ERROR((void)smartBorrow<smartUnified>(onGpu.data(), 4));
#endif

	smartPipeline<float> p;
	p.add("add", addTo, 1.0f);
	CHECK(p.run(a).get(5) == 63 && p.layer(0).data() == a.data()); // borrowed, like GPU memory
	CHECK(p.run(smartBorrow<smartUnified>((const float *)a.data(), 100, 30)).get(5) == 63);
	if (smartDeviceCount() < 2) return;
	smartOnDevice gpu(smartCurrentDevice() == 0 ? 1 : 0); // the other GPU can use it too
	smartLaunch(twice<float>, a.size(), a);
	smartWait();
	CHECK(a(7, 7) == 124);
}

static void testWithV02()
{
#ifdef SMART_CUDA
	auto a = smartOwn<int>(10);
	smartArrayWrapper<int, smartDevice> old(a.data(), 10, scopeBorrowed);
	CHECK(smartFillAsync(old.inner_ptr(), 10, 3) == cudaSuccess);
	CHECK(a.get(9) == 3);
#endif
}

// borrow is live, peek is live and read-only, copy is a snapshot. each of all or of a part
template <int location> void testLiveOrSnapshot()
{
	auto a = smartOwn<int, location>(4, 3, 2);
	std::vector<int> v(24);
	for (int i = 0; i < 24; i++) v[i] = i;
	a = v;
	auto live = a.borrow(), livePlane = a.borrow(1, 1);
	auto seen = a.peek(), seenPlane = a.peek(1, 1);
	auto kept = a.copy(), keptPlane = a.copy(1, 1);
	CHECK(live.data() == a.data() && seen.data() == a.data() && seenPlane.data() == a.data() + 12 && kept.data() != a.data());
	CHECK(kept.owns() && keptPlane.owns() && !live.owns() && !seen.owns());
	CHECK(kept.sizeX() == 4 && kept.sizeY() == 3 && kept.sizeZ() == 2 && keptPlane.sizeY() == 3 && keptPlane.sizeZ() == 1 && seenPlane.size() == 12);
	CHECK(kept.device() == a.device() && kept.toVector() == v);

	live.slice(1, 1) = std::vector<int>(12, 7); // changes a
	CHECK(a.get(0, 0, 1) == 7 && livePlane.get(0) == 7 && seen.get(23) == 7 && seenPlane.get(3, 2) == 7);
	CHECK(kept.toVector() == v && keptPlane.get(0) == 12);

	auto again = seenPlane.copy(1, 2); // a part of a read-only part
	again.slice(0, 1) = {1, 2, 3, 4};
	CHECK(again.sizeX() == 4 && again.sizeY() == 2 && again.get(3, 0) == 4 && again.get(0, 1) == 7 && a.get(0, 1, 1) == 7);
	kept.slice(1, 1) = seenPlane;      // from read-only memory
	CHECK(kept.get(23) == 7);
	CHECK(smartMemory<int, location>().copy().size() == 0 && smartMemory<int, location>().peek().size() == 0);
	CHECK_ERROR((void)a.peek(1, 2));
	CHECK_ERROR((void)a.copy(-1, 1));
}
// a view is read-only, unless it has smartWrite. a view to write is also one to read
static_assert(std::is_const<std::remove_reference<decltype(std::declval<smartView<float>>()[0])>::type>::value, "read-only");
static_assert(std::is_const<std::remove_reference<decltype(std::declval<smartView<const float>>()(0, 0))>::type>::value, "read-only");
static_assert(!std::is_const<std::remove_reference<decltype(std::declval<smartView<float, smartWrite>>()(0, 0))>::type>::value, "can be written");
static_assert(std::is_convertible<smartView<float, smartWrite>, smartView<float>>::value && !std::is_convertible<smartView<float>, smartView<float, smartWrite>>::value, "write to read only");
static_assert(std::is_convertible<const smartMemory<float> &, smartView<float, smartWrite>>::value && std::is_convertible<const smartMemory<float> &, smartView<float>>::value, "memory gives both");
static_assert(std::is_convertible<const smartMemory<const float> &, smartView<float>>::value && !std::is_convertible<const smartMemory<const float> &, smartView<float, smartWrite>>::value, "peek gives one to read");
static_assert(sizeof(smartView<float, smartWrite>) == sizeof(smartView<float>) && std::is_trivially_copyable<smartView<float, smartWrite>>::value, "small and simple");
template <typename T> smartAnywhere T twiceOf(const smartView<T> &v, smartSize i) { return v[i] * 2; }
smartCompute readBoth(smartView<const float> in, smartView<float, smartWrite> out)
{
	smartSize i = smartX();
	if (i < in.size()) out[i] = twiceOf(in, i) + twiceOf(out, i);
}
void testViews()
{
	auto a = smartOwn<float>(4), b = smartOwn<float>(4);
	a = {1, 2, 3, 4};
	b = {10, 20, 30, 40};
	smartLaunch(readBoth, 4, a.peek(), b);
	CHECK(b.get(0) == 22 && b.get(3) == 88 && a.get(3) == 4);
	CHECK(a.view().data() == a.data() && a.peek().view().data() == a.data());
}
void testPeekInKernels()
{
	auto a = smartOwn<float>(8, 4), out = smartOwn<float>(8, 4);
	a.slice(0, 1) = {1, 2, 3, 4, 5, 6, 7, 8};
	auto seen = a.peek();
	smartFor(i, 32, seen, out) { out[i] = seen[i] * 2; };
	CHECK(out.get(7) == 16);
	auto other = smartOwn<float>(8, 4);
	other = seen;
	CHECK(other.get(7) == 8 && smartMeasure(seen).high == 8);
	if (smartDeviceCount() > 1) // a copy stays on the GPU of the original
	{
		smartMemory<float> second;
		{ smartOnDevice gpu(1); second = a; }
		CHECK(second.copy().device() == 1 && second.peek(0, 1).device() == 1 && second.copy(0, 1).get(7) == 8 && smartCurrentDevice() == 0);
	}
}

// comparing must count and measure changes that float, or double for whole numbers, cannot show
template <typename T> smartCompute addNumber(smartView<T> in, smartView<T, smartWrite> out, T number)
{
	const smartSize i = smartX();
	if (i < out.size()) out[i] = (T)(in[i] + (i == 1 ? number : T(0)));
}
template <typename T> static void testExactChange(T start, T number, double expected)
{
	auto a = smartOwn<T>(4);
	a = std::vector<T>(4, start);
	smartPipeline<T> p;
	p.add("out", addNumber<T>, T(0));
	p.addVersion("out", "new", addNumber<T>, number);
	const smartSettings before = p.settings();
	p.run(a);
	p.chooseVersion("out", "new");
	const smartChange change = p.compare(before, "out");
	if (change.different != 1 || change.count != 4 || change.largest != expected || fabs(change.average / (expected / 4) - 1) > 1e-12)
		printf("%lld of %lld are different, the largest by %g, on average %g\n", (long long)change.different, (long long)change.count, change.largest, change.average);
	CHECK(change.different == 1 && change.count == 4 && change.largest == expected && fabs(change.average / (expected / 4) - 1) <= 1e-12);
	CHECK(change.difference.size() == 4 && change.difference.get(0) == 0);
	CHECK(p.compare(p.settings(), "out").different == 0);
}
static void testExactChanges()
{
	const long long big = 1LL << 53;
	testExactChange<long long>(big, 1, 1);
	testExactChange<long long>(-big - 1, 1, 1);
	testExactChange<unsigned long long>(~0ULL - 1, 1, 1);
	testExactChange<double>(0, 1e-60, 1e-60);
	testExactChange<double>(0, 1e60, 1e60);
	testExactChange<double>(0, -1e60, 1e60);
	testExactChange<float>(1, 0.5f, 0.5);
	testExactChange<unsigned char>(250, 5, 5);
}

// a knob is what it was set to, or it is an error and stays as it was
static void testExactKnobs()
{
	const long long big = 1LL << 53, most = 9223372036854775807LL;
	smartPipeline<float> p;
	CHECK_ERROR(p.knob("a", big + 1, 0, 1e16));
	CHECK_ERROR(p.knob("a", most, 0, 1e19));
	CHECK(p.knobs().empty());
	auto large = p.knob("large", big, -1e19, 1e19);
	CHECK(large.get() == big);
	large = big * 512;
	CHECK(large.get() == big * 512);
	CHECK_ERROR(large = big + 1);
	CHECK_ERROR(large = most);
	CHECK_ERROR(p.turn("large", big + 1));
	CHECK_ERROR(p.turn("large", 9223372036854775808.0));
	CHECK(large.get() == big * 512);
	large = -most - 1; // the lowest one is a power of 2
	CHECK(large.get() == -most - 1);

	auto count = p.knob("count", 1, -1e12, 1e12);
	p.turn("count", 2147483647);
	CHECK(count.get() == 2147483647);
	for (double v : {2147483648.0, 1e11, -1e11}) CHECK_ERROR(p.turn("count", v));
	CHECK(count.get() == 2147483647);
	auto positive = p.knob("positive", 3u, -10, 1e12);
	CHECK_ERROR(p.turn("positive", -1));
	CHECK_ERROR(p.turn("positive", 4294967296.0));
	p.turn("positive", 4294967295u);
	CHECK(positive.get() == 4294967295u);
	auto small = p.knob("small", 1.0f, 0, 1e300);
	CHECK_ERROR(p.turn("small", 1e200));
	CHECK(small.get() == 1);
	auto yes = p.knob("yes", true, 0, 1);
	yes = false;
	CHECK(!yes.get());

	// numbers of other types are checked before they are converted
	count = 5; positive = 5; small = 1;
	CHECK_ERROR(count = 4294967297LL);
	CHECK_ERROR(count = 4294967301u + 0ULL + 4294967296ULL);
	CHECK_ERROR(count = 3000000000u);
	CHECK_ERROR(count = 1e11);
	CHECK_ERROR(count = -1e11f);
	CHECK_ERROR(count = NAN);
	CHECK_ERROR(positive = -1);
	CHECK_ERROR(positive = -1.0);
	CHECK_ERROR(positive = 4294967296LL);
	CHECK_ERROR(small = 1e200);
	CHECK_ERROR(large = 9223372036854775808.0);
	CHECK_ERROR(large = 9223372036854775807ULL);
	CHECK_ERROR(count = large); // the value of another knob
	CHECK(count.get() == 5 && positive.get() == 5 && small.get() == 1 && large.get() == -most - 1);
	count = 7.9; positive = 8LL; small = 0.5;
	CHECK(count.get() == 7 && positive.get() == 8 && small.get() == 0.5f);
	count = positive;
	CHECK(count.get() == 8);
	yes = 2;
	CHECK(yes.get());
	yes = false;
	count = 2147483647; positive = 4294967295u;

	// whole numbers that somebody wrote into the file
	auto real = p.knob("real", 1.0, 0, 1e30);
	auto written = [&](const std::string &line) { FILE *f = fopen("test_knobs.txt", "w"); fputs((line + "\n").c_str(), f); fclose(f); p.loadSettings("test_knobs.txt"); };
	for (const char *line : {"knob\tlarge\t9007199254740993", "knob\tlarge\t-9007199254740993", "knob\tlarge\t+009007199254740993", "knob\tcount\t4294967297", "knob\tpositive\t-1",
		"knob\tlarge\t 9007199254740993", "knob\tlarge\t 5", "knob\tlarge\t5 ", "knob\tlarge\t9007199254740993.0", "knob\tlarge\t9007199254740993e0", "knob\tlarge\t9.007199254740993e15", "knob\tlarge\t90071992547409930E-1",
		"knob\tlarge\t6.99999999999999999999", "knob\tlarge\t0x20000000000001", "knob\tlarge\tnan", "knob\tlarge\tinf", "knob\tlarge\t1e400", "knob\tlarge\t1e", "knob\tlarge\t.", "knob\tlarge\t-"}) CHECK_ERROR(written(line));
	CHECK(large.get() == -most - 1 && count.get() == 2147483647 && positive.get() == 4294967295u);
	written("knob\tlarge\t-009007199254740994");
	CHECK(large.get() == -big - 2);
	written("knob\tlarge\t0");
	CHECK(large.get() == 0);
	const std::pair<const char *, long long> spellings[] = {{"9007199254740994.0", big + 2}, {"9.007199254740994e15", big + 2}, {"+90071992547409940e-1", big + 2}, {"7.9", 7}, {"-7.9", -7}, {".5", 0}, {"5.", 5}, {"1e3", 1000}, {"12e-1", 1}, {"0e999999999999", 0},
		{"9007199254740992.5", big}, {"1.152921504606847e+18", 1LL << 60}, {"-9.2233720368547758e+18", -most - 1}}; // the last two: as saved by 0.3.2
	for (const auto &s : spellings) { large = 1; written(std::string("knob\tlarge\t") + s.first); if (large.get() != s.second) printf("%s is %lld\n", s.first, large.get()); CHECK(large.get() == s.second); }
	large = 3;
	if (sizeof(long double) > sizeof(double)) CHECK_ERROR(p.turn("large", 9007199254740993.0L));
	if (std::numeric_limits<long double>::digits >= 64) // these differ from what fits only as long double
	{
		const long double edge = ldexpl(1, 63);
		CHECK_ERROR(large = -edge - 1);
		CHECK_ERROR(large = edge);
		CHECK_ERROR(large = edge - 1); // it fits into the type, but not into the knob
		CHECK_ERROR(large = 9007199254740993.0L);
		CHECK_ERROR(p.turn("large", -edge - 1));
		CHECK_ERROR(large = (long double)NAN);
		CHECK(large.get() == 3);
		large = -edge;
		CHECK(large.get() == -most - 1);
		large = -edge - 0.5L; // the fraction is left out
		CHECK(large.get() == -most - 1);
		p.turn("large", 9007199254740989.5L); // as double it would be ...990
		CHECK(large.get() == big - 3);
		large = 3;
	}
	auto open = p.knob("open", 1.0, -INFINITY, INFINITY);
	auto openFloat = p.knob("open float", 1.0f, -INFINITY, INFINITY);
	if (std::numeric_limits<long double>::max_exponent > 1024) // too large is not infinite
	{
		CHECK_ERROR(open = ldexpl(1, 1024));
		CHECK_ERROR(p.turn("open", ldexpl(1, 1024)));
	}
	CHECK_ERROR(openFloat = 1e39);
	CHECK(open.get() == 1 && openFloat.get() == 1);
	open = (long double)INFINITY;
	CHECK(open.get() == INFINITY);
	open = 1;
	CHECK_ERROR(p.turn("large", 1e30f));
	CHECK(large.get() == 3);
	p.turn("large", 9007199254740994.0L);
	CHECK(large.get() == big + 2);
	p.turn("real", 0.1L); // rounded, as always
	p.turn("small", 0.5f);
	CHECK(real.get() == 0.1 && small.get() == 0.5f);
	for (long long v : {1LL << 60, -(1LL << 61), (1LL << 56) + 16, big - 1, 123456789012345680LL}) // all that a knob can hold survives a file
	{
		large = v;
		p.saveSettings("test_knobs.txt");
		large = 1;
		p.loadSettings("test_knobs.txt");
		CHECK(large.get() == v && real.get() == 0.1);
	}
	if (setlocale(LC_ALL, "de_DE.UTF-8") != NULL || setlocale(LC_ALL, "German") != NULL) // settings are the same in every language
	{
		large = big + 2;
		p.saveSettings("test_knobs.txt");
		setlocale(LC_ALL, "C");
		real = 7;
		p.loadSettings("test_knobs.txt");
		CHECK(real.get() == 0.1 && large.get() == big + 2);
		written("knob\treal\t0,25"); // how 0.3.3 wrote it with a decimal comma
		CHECK(real.get() == 0.25);
		if (setlocale(LC_ALL, "de_DE.UTF-8") == NULL) setlocale(LC_ALL, "German");
		written("knob\treal\t0.125");
		CHECK(real.get() == 0.125);
		setlocale(LC_ALL, "C");
		CHECK_ERROR(written("knob\treal\t1,2,3"));
	}
	written("knob\treal\t9007199254740993"); // not a whole number for the program: the closest one
	CHECK(real.get() == 9007199254740992.0);
	large = -most - 1;

	// they survive saving, and settings that do not fit change nothing
	p.saveSettings("test_knobs.txt");
	const smartSettings good = p.settings();
	large = 5; count = 5; positive = 5;
	p.loadSettings("test_knobs.txt");
	CHECK(large.get() == -most - 1 && count.get() == 2147483647 && positive.get() == 4294967295u);
	remove("test_knobs.txt");
	smartSettings wrong = good;
	wrong.knobs[0].value = 7;
	wrong.knobs[1].value = 1e11;
	CHECK_ERROR(p.useSettings(wrong));
	CHECK(large.get() == -most - 1 && count.get() == 2147483647);
}

// two layers never get the same name, and what fails leaves nothing behind
static void testLayerNames()
{
	auto a = smartOwn<float>(4);
	a = {1, 2, 3, 4};
	smartPipeline<float> p;
	const std::string base(62, 'a');
	for (int length : {50, 51, 63}) p.add(std::string(length, 'n').c_str(), addTo, 1.0f);
	CHECK(p.size() == 3 && std::string(p.name(3)) == std::string(63, 'n'));
	CHECK_ERROR(p.add((base + "12").c_str(), addTo, 1.0f));
	CHECK_ERROR(p.add((base + "13").c_str(), addTo, 1.0f));
	CHECK_ERROR(p.input<float>(std::string(64, 'i').c_str()));
	CHECK(p.size() == 3);
	p.add((base + "1").c_str(), addTo, 1.0f);
	p.add((base + "2").c_str(), addTo, 1.0f);
	CHECK(p.run(a).get(0) == 6 && p.layer((base + "1").c_str()).get(0) == 5 && p.layer((base + "2").c_str()).get(0) == 6);
	p.useSettings(p.settings());

	smartPipeline<float> s;
	s.add("part 1", addTo, 1.0f);
	const float before = s.run(a).get(0);
	CHECK_ERROR(s.split("part", s.input(), 2));                                 // "part 1" is used
	CHECK_ERROR(s.split(std::string(61, 'q').c_str(), s.input(), 12));          // too long from the 11th part on
	CHECK(s.size() == 1 && s.hasRun() && s.layer(1).get(0) == before && s.run().get(0) == before);
	const auto same = s.split(s.name(0), s.input(), 3);                         // the name moves while the parts are added
	for (int i = 0; i < 3; i++) CHECK(std::string(s.name(2 + i)) == "input " + std::to_string(i) && same[i].index == 2 + i);
	const auto parts = s.split(std::string(61, 'q').c_str(), s.input(), 2);
	smartPipeline<float> t;
	const auto halves = t.split(std::string(61, 'q').c_str(), t.input(), 2);
	t.run(a);
	CHECK(s.size() == 6 && parts.size() == 2 && t.size() == 2 && t.layer(halves[0]).get(1) == 2 && t.layer(halves[1]).get(0) == 3);
}

int main(int argc, char **argv)
{
	if (argc > 1) // leaves kept memory behind on purpose: the program must say so
	{
		(void)smartKeep<float>(256);
		return 0;
	}
	try
	{
		testOwn(); testKeep(); testBorrow(); testCopy(); testSlice(); testLiveOrSnapshot<smartDevice>(); testLiveOrSnapshot<smartHost>(); testLiveOrSnapshot<smartPinnedHost>(); testLiveOrSnapshot<smartUnified>(); testViews(); testPeekInKernels(); testKernels(); testLaunch(); testDevices(); testMeasure(); testPipeline(); testPipelineShapes(); testPipelineGraph(); testPipelineTuning(); testExactChanges(); testExactKnobs(); testLayerNames(); testUnified(); testWithV02();
	}
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All v0.3 tests passed\n", failures);
	return failures ? 1 : 0;
}
