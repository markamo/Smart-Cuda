// How much time does Smart CUDA add? The same work in plain CUDA, Thrust and Smart CUDA.
//     nvcc -std=c++17 -O2 -DNDEBUG -I../../smartCudaTest/smartCudaTest speed.cu -o speed && ./speed
// Without -DNDEBUG, indexes are checked in kernels. The versions take turns, and the median of all rounds is shown.
#include "smartCuda_lib/smartCuda_030.h"
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <algorithm>
#include <chrono>
#include <functional>

#define OK(x) smartCheck(x, #x)
static const int rounds = 41;
static int failures = 0;

static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Version { const char *name; std::function<void()> work; };

// microseconds for each repeat: median, and the range that holds the middle 80 % of the rounds
static void compare(const char *title, int repeats, std::vector<Version> versions)
{
	std::vector<std::vector<double>> times(versions.size());
	for (int r = -3; r < rounds; r++) // 3 rounds to warm up
		for (size_t k = 0; k < versions.size(); k++)
		{
			size_t v = (k + r + 3) % versions.size(); // another one starts each round
			OK(cudaDeviceSynchronize());
			double start = now();
			for (int i = 0; i < repeats; i++) versions[v].work();
			OK(cudaDeviceSynchronize());
			if (r >= 0) times[v].push_back((now() - start) / repeats);
		}
	printf("%s\n", title);
	double first = 0;
	for (size_t v = 0; v < versions.size(); v++)
	{
		std::sort(times[v].begin(), times[v].end());
		double median = times[v][rounds / 2];
		if (v == 0) first = median;
		printf("  %-28s %10.2f us  (%.2f - %.2f)  %+6.1f %%\n", versions[v].name, median, times[v][rounds / 10], times[v][rounds - 1 - rounds / 10], 100 * (median / first - 1));
	}
}

__global__ void nothing(int *) {}
__global__ void smartNothing(smartView<int>) {}

__global__ void saxpy(const float *x, float *y, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) y[i] = 0.5f * x[i] + 0.25f * y[i];
}
__global__ void smartSaxpy(smartView<const float> x, smartView<float> y)
{
	smartSize i = smartX();
	if (i < y.size()) y[i] = 0.5f * x[i] + 0.25f * y[i];
}
struct Saxpy { __host__ __device__ float operator()(float x, float y) const { return 0.5f * x + 0.25f * y; } };

__global__ void heat(const float *a, float *b, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x, j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
	int k = i + j * w;
	b[k] = a[k] + 0.2f * (a[k - 1] + a[k + 1] + a[k - w] + a[k + w] - 4 * a[k]);
}
__global__ void smartHeatStep(smartView<const float> a, smartView<float> b)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= a.sizeX() - 1 || j >= a.sizeY() - 1) return;
	b(i, j) = a(i, j) + 0.2f * (a(i - 1, j) + a(i + 1, j) + a(i, j - 1) + a(i, j + 1) - 4 * a(i, j));
}

int main()
try
{
	const int n = 1 << 24, w = 1024, h = 1024, small = 1024;
#ifdef NDEBUG
	printf("without index checks (NDEBUG), %d rounds\n\n", rounds);
#else
	printf("with index checks, %d rounds\n\n", rounds);
#endif
	std::vector<float> v(n);
	for (int i = 0; i < n; i++) v[i] = (i % 1000) * 0.001f;
	auto pinned = smartOwn<float, smartPinnedHost>(n);
	pinned = v;

	float *px, *py;
	OK(cudaMalloc((void **)&px, n * sizeof(float)));
	OK(cudaMalloc((void **)&py, n * sizeof(float)));
	auto x = smartOwn<float>(n), y = smartOwn<float>(n), ty = smartOwn<float>(n);
	const size_t bytes = n * sizeof(float);

	compare("allocate and free 64 MB", 1, {
		{"plain", [&] { float *p; OK(cudaMalloc((void **)&p, bytes)); OK(cudaFree(p)); }},
		{"plain, set to 0", [&] { float *p; OK(cudaMalloc((void **)&p, bytes)); OK(cudaMemset(p, 0, bytes)); OK(cudaFree(p)); }},
		{"smartOwn (sets to 0)", [&] { auto p = smartOwn<float>(n); }}});

	compare("copy 64 MB from a vector to the GPU", 1, {
		{"plain", [&] { OK(cudaMemcpy(px, v.data(), bytes, cudaMemcpyHostToDevice)); }},
		{"smart =", [&] { x = v; }}});
	compare("copy 64 MB of pinned memory to the GPU", 1, {
		{"plain", [&] { OK(cudaMemcpy(px, pinned.data(), bytes, cudaMemcpyHostToDevice)); }},
		{"smart =", [&] { x = pinned; }}});
	auto tiny = smartOwn<float>(small);
	std::vector<float> tv(small);
	compare("copy 4 KB from a vector to the GPU", 200, {
		{"plain", [&] { OK(cudaMemcpy(px, tv.data(), small * sizeof(float), cudaMemcpyHostToDevice)); }},
		{"smart =", [&] { tiny = tv; }}});
	OK(cudaMemcpy(px, v.data(), bytes, cudaMemcpyHostToDevice));

	auto one = smartOwn<int>(256);
	compare("start a kernel that does nothing", 500, {
		{"plain", [&] { nothing<<<1, 256>>>(one.data()); }},
		{"plain, checks the error", [&] { nothing<<<1, 256>>>(one.data()); OK(cudaGetLastError()); }},
		{"smartLaunch", [&] { smartLaunch(smartNothing, 256, one); }}});

	OK(cudaMemcpy(py, v.data(), bytes, cudaMemcpyHostToDevice));
	y = v; ty = v;
	compare("y = 0.5 x + 0.25 y, 16 million floats", 5, {
		{"plain", [&] { saxpy<<<(n + 255) / 256, 256>>>(px, py, n); }},
		{"Thrust", [&] { thrust::transform(thrust::device, x.data(), x.data() + n, ty.data(), ty.data(), Saxpy()); }},
		{"smart", [&] { smartLaunch(smartSaxpy, n, x, y); }}});
	auto result = y.toVector();
	if (smartBorrow(py, n).toVector() != result || ty.toVector() != result) { failures++; printf("  DIFFERENT RESULTS\n"); }

	auto a = smartOwn<float>(w, h), b = smartOwn<float>(w, h);
	smartBorrow(a.data(), (smartSize)w * h) = smartBorrow(v).slice(0, w * h);
	float *pa, *pb;
	OK(cudaMalloc((void **)&pa, w * h * 4));
	OK(cudaMalloc((void **)&pb, w * h * 4));
	OK(cudaMemcpy(pa, v.data(), w * h * 4, cudaMemcpyHostToDevice));
	OK(cudaMemset(pb, 0, w * h * 4));
	compare("heat step on 1024 x 1024 floats", 100, {
		{"plain", [&] { heat<<<dim3(w / 16, h / 16), dim3(16, 16)>>>(pa, pb, w, h); std::swap(pa, pb); }},
		{"smart", [&] { smartLaunch(smartHeatStep, a.shape(), a, b); swap(a, b); }}});
	if (smartBorrow(pa, w, h).toVector() != a.toVector()) { failures++; printf("  DIFFERENT RESULTS\n"); }

	// four heat steps on the same input each time, which the pipeline borrows
	float *l[4];
	for (float *&p : l) { OK(cudaMalloc((void **)&p, w * h * 4)); OK(cudaMemset(p, 0, w * h * 4)); }
	smartPipeline<float> p;
	for (const char *name : {"1", "2", "3", "4"}) p.add(name, smartHeatStep);
	dim3 blocks(w / 16, h / 16), threads(16, 16);
	compare("pipeline of 4 heat steps, 1024 x 1024", 50, {
		{"plain", [&] { heat<<<blocks, threads>>>(pa, l[0], w, h); for (int i = 1; i < 4; i++) heat<<<blocks, threads>>>(l[i - 1], l[i], w, h); }},
		{"plain, copies the input", [&] { OK(cudaMemcpy(pb, pa, w * h * 4, cudaMemcpyDeviceToDevice)); heat<<<blocks, threads>>>(pb, l[0], w, h); for (int i = 1; i < 4; i++) heat<<<blocks, threads>>>(l[i - 1], l[i], w, h); }},
		{"smartPipeline", [&] { p.run(a); }}});
	if (smartBorrow(l[3], w, h).toVector() != p.layer(4).toVector()) { failures++; printf("  DIFFERENT RESULTS\n"); }

	// a copy is a snapshot, a borrow is the live state
	for (int side : {512, 1024, 2048, 4096})
	{
		auto now = smartOwn<float>(side, side), before = smartOwn<float>(side, side);
		smartPipeline<float> borrows, copies;
		for (const char *name : {"1", "2"}) { borrows.add(name, smartHeatStep); copies.add(name, smartHeatStep); }
		char title[100];
		snprintf(title, sizeof(title), "copy or borrow, %d x %d floats (%d MB)", side, side, side / 256 * side / 1024);
		compare(title, 20, {
			{"copy: before = now", [&] { before = now; }},
			{"borrow: now.borrow()", [&] { auto live = now.borrow(); if (live.data() != now.data()) failures++; }}});
		snprintf(title, sizeof(title), "pipeline of 2 heat steps, %d x %d", side, side);
		compare(title, 20, {
			{"copies its input", [&] { before = now; copies.run(before); }},
			{"borrows its input", [&] { borrows.run(now); }}});
	}

	for (float *q : {px, py, pa, pb, l[0], l[1], l[2], l[3]}) OK(cudaFree(q));
	printf(failures ? "\nFAILED: the versions do not give the same results\n" : "\nall versions gave the same results\n");
	return failures ? 1 : 0;
}
catch (const std::exception &e) { printf("%s\n", e.what()); return 1; }
