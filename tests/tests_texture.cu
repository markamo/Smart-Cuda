// Tests for smartTexture: blending, edges, types and errors, on the GPU and on the CPU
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

template <typename T> smartCompute sample(smartTextureView<T> texture, smartView<float4> at, smartView<typename smartTextureView<T>::Value, smartWrite> out)
{
	const smartSize i = smartX();
	if (i < out.size()) out[i] = texture(at[i].x, at[i].y, at[i].z);
}

// the same with normal code, one step at a time
static float element(const std::vector<float> &a, const int *n, int x, int y, int z, smartEdge edge)
{
	int p[3] = {x, y, z};
	for (int d = 0; d < 3; d++)
		while (p[d] < 0 || p[d] >= n[d])
		{
			if (edge == smartEdgeZero) return 0;
			if (edge == smartEdgeSame) p[d] = p[d] < 0 ? 0 : n[d] - 1;
			if (edge == smartEdgeWrap) p[d] += p[d] < 0 ? n[d] : -n[d];
			if (edge == smartEdgeMirror) p[d] = p[d] < 0 ? -1 - p[d] : 2 * n[d] - 1 - p[d];
		}
	return a[p[0] + n[0] * (p[1] + n[1] * p[2])];
}
static double between(double a, double b, double t) { return a + (b - a) * t; }
static double expected(const std::vector<float> &a, const int *n, float4 at, smartEdge edge, smartResizing how)
{
	if (how == smartNearest) return element(a, n, (int)floorf(at.x + 0.5f), (int)floorf(at.y + 0.5f), n[2] > 1 ? (int)floorf(at.z + 0.5f) : 0, edge);
	const int x = (int)floorf(at.x), y = (int)floorf(at.y), z = n[2] > 1 ? (int)floorf(at.z) : 0;
	const double px = at.x - x, py = at.y - y, pz = n[2] > 1 ? at.z - z : 0;
	double plane[2];
	for (int k = 0; k < 2; k++)
		plane[k] = k == 1 && n[2] == 1 ? 0 : between(between(element(a, n, x, y, z + k, edge), element(a, n, x + 1, y, z + k, edge), px),
			between(element(a, n, x, y + 1, z + k, edge), element(a, n, x + 1, y + 1, z + k, edge), px), py);
	return between(plane[0], plane[1], pz);
}

void testBlending()
{
	unsigned seed = 1;
	auto random = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 16777216.0f; }; // 0 to 1
	const int shapes[][3] = {{50, 1, 1}, {37, 21, 1}, {13, 11, 7}};
	for (auto n : shapes)
		for (smartEdge edge : {smartEdgeSame, smartEdgeWrap, smartEdgeMirror, smartEdgeZero})
			for (smartResizing how : {smartSmooth, smartNearest})
			{
				std::vector<float> a(n[0] * n[1] * n[2]);
				for (float &v : a) v = random();
				const int count = 3000;
				std::vector<float4> at(count);
				for (float4 &p : at) // also far outside
				{
					p.x = (random() * 3 - 1) * n[0]; p.y = n[1] > 1 ? (random() * 3 - 1) * n[1] : 0; p.z = (random() * 3 - 1) * n[2]; p.w = 0;
					if (how == smartNearest) for (float *v : {&p.x, &p.y, &p.z}) if (fabsf(*v - floorf(*v) - 0.5f) < 0.01f) *v += 0.1f; // exactly between two
				}
				auto data = smartOwn<float>(n[0], n[1], n[2]);
				auto places = smartOwn<float4>(count);
				auto out = smartOwn<float>(count);
				data = a; places = at;
				smartTexture<float> texture(data, edge, how);
				smartLaunch(sample<float>, count, texture, places, out);
				const std::vector<float> v = out.toVector();
				double most = 0;
				for (int i = 0; i < count; i++) most = std::max(most, fabs(v[i] - expected(a, n, at[i], edge, how)));
#ifdef SMART_CUDA
				const double allowed = how == smartNearest ? 0 : 3.5 / 512; // it blends in 256 steps, in each direction
#else
				const double allowed = how == smartNearest ? 0 : 1e-5;
#endif
				if (most > allowed) { failures++; printf("FAILED: %d x %d x %d, edge %d, how %d: off by %g\n", n[0], n[1], n[2], edge, how, most); }
			}
}

void testElements() // whole positions give the elements, without any rounding
{
	auto a = smartOwn<float>(300, 200), same = smartOwn<float>(300, 200);
	smartFor2D(i, j, 300, 200, a) { a(i, j) = sqrtf((float)(i + 300 * j)); };
	smartTexture<float> t(a);
	smartFor2D(i, j, 300, 200, t, same) { same(i, j) = t((float)i, (float)j); };
	CHECK(same.toVector() == a.toVector());
	CHECK(t.sizeX() == 300 && t.sizeY() == 200 && t.sizeZ() == 1);

	smartFor2D(i, j, 300, 200, a) { a(i, j) = 7; };
	t = a; // new data
	smartFor2D(i, j, 300, 200, t, same) { same(i, j) = t((float)i, (float)j); };
	CHECK(same.get(299, 199) == 7);
	smartTexture<float> other(std::move(t));
	smartFor(i, 10, other, same) { same[i] = other(5) + 1; };
	CHECK(same.get(3) == 8);
	checkError([&] { smartTextureView<float> v = t; (void)v; }, "moved", __LINE__);

	std::vector<float> host(100, 2.5f); // from the CPU
	smartTexture<float> fromCpu(smartBorrow(host));
	auto unified = smartOwn<float, smartUnified>(100);
	for (int i = 0; i < 100; i++) unified(i) = 3.5f;
	smartTexture<float> fromUnified(unified);
	smartFor(i, 10, fromCpu, fromUnified, same) { same[i] = fromCpu(20.5f) + fromUnified(20.5f); };
	CHECK(same.get(9) == 6);
}

void testTypes()
{
	auto at = smartOwn<float4>(1);
	at = {make_float4(0.5f, 0, 0, 0)};
	auto near = [](float a, float b) { return fabsf(a - b) < 0.003f; };
	auto one = smartOwn<float>(1); auto two = smartOwn<float2>(1); auto four = smartOwn<float4>(1);

	auto bytes = smartOwn<unsigned char>(2); bytes = {0, 255};
	smartTexture<unsigned char> b(bytes);
	smartLaunch(sample<unsigned char>, 1, b, at, one);
	CHECK(near(one.get(0), 0.5f));
	auto shorts = smartOwn<unsigned short>(2); shorts = {65535, 65535};
	smartTexture<unsigned short> s(shorts);
	smartLaunch(sample<unsigned short>, 1, s, at, one);
	CHECK(near(one.get(0), 1));
	auto pairs = smartOwn<float2>(2); pairs = {make_float2(1, 10), make_float2(3, 20)};
	smartTexture<float2> p(pairs);
	smartLaunch(sample<float2>, 1, p, at, two);
	CHECK(near(two.get(0).x, 2) && near(two.get(0).y, 15));
	auto colors = smartOwn<uchar4>(2); colors = {make_uchar4(255, 0, 0, 255), make_uchar4(0, 0, 51, 255)};
	smartTexture<uchar4> c(colors);
	smartLaunch(sample<uchar4>, 1, c, at, four);
	const float4 v = four.get(0);
	CHECK(near(v.x, 0.5f) && near(v.y, 0) && near(v.z, 0.1f) && near(v.w, 1));
	auto fours = smartOwn<float4>(2); fours = {make_float4(1, 2, 3, 4), make_float4(3, 4, 5, 6)};
	smartTexture<float4> f(fours);
	smartLaunch(sample<float4>, 1, f, at, four);
	CHECK(near(four.get(0).x, 2) && near(four.get(0).w, 5));
}

void testErrors()
{
	auto a = smartOwn<float>(10, 10), b = smartOwn<float>(10, 11), four = smartOwn<float>(2, 2, 2, 2);
	smartMemory<float> none;
	smartTexture<float> t(a);
	checkError([&] { t = b; }, "10 x 11", __LINE__);
	checkError([&] { smartTexture<float> u(none); }, "needs data", __LINE__);
	checkError([&] { smartTexture<float> u(four); }, "at most 3", __LINE__);
	for (int i = 0; i < 200; i++) smartTexture<float> again(a); // freed every time
	if (smartDeviceCount() > 1)
	{
		smartOnDevice second(1);
		auto there = smartOwn<float>(10, 10);
		auto places = smartOwn<float4>(10);
		smartTexture<float> u(there);
		CHECK(u.device() == 1);
		checkError([&] { smartLaunch(sample<float>, 10, u, places, a); }, "different GPUs", __LINE__);
		smartFor(i, 10, u, there) { there[i] = u(1, 1) + 4; };
		CHECK(there.get(9) == 4);
	}
#ifdef SMART_CUDA
	checkError([&] { smartTexture<float> u(smartOwn<float>(200000)); }, "making a texture", __LINE__);
	smartWait();
#endif
}

int main()
try
{
	testBlending();
	testElements();
	testTypes();
	testErrors();
	smartWait();
	printf(failures == 0 ? "All tests with textures passed\n" : "%d FAILED\n", failures);
	return failures != 0;
}
catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); return 1; }
