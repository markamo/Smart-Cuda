# 4. The same program three times: plain CUDA, Thrust, Smart CUDA

For everyone who knows one of the three and wants to understand the others. First a dictionary, then six complete programs, each written three times. All of them open a window and draw the same picture.

![The six programs. Two waves, a flame, two patterns, sorting, a mosaic, bodies](../docs/compare.png)

## Dictionary

### Memory
| Plain CUDA | Thrust | Smart CUDA |
|---|---|---|
| `float *a; cudaMalloc(&a, n * sizeof(float));` | `thrust::device_vector<float> a(n);` | `auto a = smartOwn<float>(n);` |
| `cudaFree(a);` | automatic | automatic |
| `cudaMemset(a, 0, n * sizeof(float));` | automatic | automatic |
| `cudaMemcpy(a, v.data(), bytes, cudaMemcpyHostToDevice);` | `thrust::copy(v.begin(), v.end(), a.begin());` | `a = v;` |
| `cudaMemcpy(v.data(), a, bytes, cudaMemcpyDeviceToHost);` | `thrust::copy(a.begin(), a.end(), v.begin());` | `v = a.toVector();` |
| `a + 10` | `a.begin() + 10` | `a.slice(10, count)` |
| `const float *p = a;` | `a.cbegin()` | `a.peek()` |
| `cudaMalloc`, then `cudaMemcpy` from `a` | `auto b = a;` | `auto b = a.copy();` |
| `std::swap(a, b);` | `a.swap(b);` | `swap(a, b);` |
| `a` | `a.data().get()` | `a.data()` |
| a pointer from other code | `thrust::device_ptr<float>(p)` | `smartBorrow(p, n)` |
| `cudaMallocHost`, `cudaMallocManaged` | allocators | `smartOwn<float, smartPinnedHost>`, `smartUnified` |

### Running code
| Plain CUDA | Thrust | Smart CUDA |
|---|---|---|
| `__global__ void f(...)` | a `struct` with `operator()`, or a lambda | `smartCompute f(...)`, or the body of a `smartFor` |
| `f<<<blocks, threads>>>(a, n);` | `thrust::for_each_n(thrust::device, first, n, f);` | `smartLaunch(f, n, a);` |
| `threadIdx.x + blockIdx.x * blockDim.x` | the argument of the function | `smartX()`, or the `i` of the loop |
| `threadIdx.x`, `blockIdx.x`, `blockDim.x` | nothing | `smartXlocal()`, `smartXblock()`, `smartXblockSize()` |
| `f<<<blocks, 64>>>(a, n);` | nothing | `smartLaunchBlocks(f, n, 64, a);` |
| `__shared__ float part[64];` | nothing | `smartShared float part[64];` |
| `__syncthreads();` between two parts | nothing | `smartTogether { ... };` for each part, or `smartBarrier();` |
| a variable used after `__syncthreads()` | nothing | `smartCarry<float> v;` |
| `a[i + w * j]` | `a[k]`, with `i = k % w` and `j = k / w` | `a(i, j)` |
| `__host__ __device__` | the same | `smartAnywhere` |
| `cudaDeviceSynchronize();` | most calls wait by themselves | `smartWait();` |
| `cudaSetDevice(1);` | `cudaSetDevice(1);` | `smartOnDevice gpu(1);` |
| check what every call returns | exceptions | exceptions |

### Algorithms
| Plain CUDA | Thrust | Smart CUDA |
|---|---|---|
| write it yourself | `thrust::reduce(a.begin(), a.end(), 0.0)` | `smartSum(a)` |
| | `thrust::max_element` | `smartHighest(a)` |
| | `thrust::sort` | `smartSort(a)` |
| | `thrust::inclusive_scan` | `smartScan(a, out)` |
| | `thrust::copy_if` | `smartFilter(a, wanted)` |
| | `thrust::sort_by_key`, `reduce_by_key`, `unique`, and many more | use Thrust, with `a.data()` |

### Seeing the result
| Plain CUDA and Thrust | Smart CUDA |
|---|---|
| Open a window, make a buffer in OpenGL, register it, borrow it for each picture, compute the colors, give it back, draw it | `smartWindow window; window.show(a);` |

## The six programs

Lines, without empty lines and comments:

| | Plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|
| [Two waves](#two-waves) | 48 | 32 | 25 |
| [A flame on a metal plate](#a-flame-on-a-metal-plate) | 50 | 44 | 27 |
| [How alike are two patterns?](#how-alike-are-two-patterns) | 68 | 37 | 30 |
| [Sorting](#sorting) | 74 | 38 | 32 |
| [A mosaic](#a-mosaic) | 63 | 41 | 33 |
| [Bodies that pull on each other](#bodies-that-pull-on-each-other) | 83 | 67 | 45 |
| All six | 386 | 259 | 192 |
| The window, needed once | 105 | 105 | in the library |

The first two share a small window of our own, [picture_window.h](../benchmarks/compare/picture_window.h). CUDA and Thrust have none.

```
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8
./build/heat_plain            also heat_thrust and heat_smart, and the same for add, dot, sort, groups and nbody
./build/heat_smart a.ppm      saves picture 100 instead of opening a window
```

**How to read them:** start with `heat`. Open two versions next to each other, and find these five parts in each: making memory, the calculation, starting it, the picture, and cleaning up.

Which one is faster? The programs without a window are measured in [benchmarks/compare](../benchmarks/compare/README.md). In short: plain CUDA is best for many short kernels, Thrust for sums, and Smart CUDA is close to the better one of both.

### Two waves
Two waves spread over water. `y += a * x` adds one to the other.

**Look at:**
* **Memory:** `cudaMalloc` and `cudaFree`, `thrust::device_vector`, `smartOwn`. The last two free themselves.
* **A position in 2D:** plain CUDA computes it from the block and the thread, Thrust with `k % w` and `k / w`, and `smartFor2D` gives you `i` and `j`.
* **The formula** `ring` is the same function in all three.
* **The picture:** plain CUDA and Thrust ask for the memory of the window, fill it with colors, and give it back. In Smart CUDA this is `window.show(y, -2, 2)`.

**Plain CUDA**, 48 lines: [add/plain_live.cu](../benchmarks/compare/add/plain_live.cu)
<!-- file: ../benchmarks/compare/add/plain_live.cu -->
```cpp
// Two waves on water. y += a * x adds them. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

__global__ void rings(float *a, int w, int h, float x, float y, float time)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h) a[i + w * j] = ring(i, j, x, y, time);
}

__global__ void add(float a, const float *x, float *y, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) y[i] += a * x[i];
}

__global__ void colors(const float *a, uchar4 *picture, int n, float low, float high)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(a[i], low, high);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	const int all = (n + 255) / 256;
	float *x, *y;
	CHECK(cudaMalloc(&x, n * sizeof(float)));
	CHECK(cudaMalloc(&y, n * sizeof(float)));
	PictureWindow window(w, h, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		rings<<<blocks, threads>>>(x, w, h, 200.0f, 240.0f, time);
		rings<<<blocks, threads>>>(y, w, h, 440.0f, 240.0f, time);
		add<<<all, 256>>>(1.0f, x, y, n);

		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(y, picture, n, -2.0f, 2.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(x));
	CHECK(cudaFree(y));
	return 0;
}
```

**Thrust**, 32 lines: [add/thrust_live.cu](../benchmarks/compare/add/thrust_live.cu)
<!-- file: ../benchmarks/compare/add/thrust_live.cu -->
```cpp
// Two waves on water. y += a * x adds them. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <cmath>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> x(n), y(n);
	PictureWindow window(w, h, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		thrust::tabulate(x.begin(), x.end(), [=] __device__ (int k) { return ring(k % w, k / w, 200, 240, time); });
		thrust::tabulate(y.begin(), y.end(), [=] __device__ (int k) { return ring(k % w, k / w, 440, 240, time); });
		const float a = 1;
		thrust::transform(x.begin(), x.end(), y.begin(), y.begin(), [=] __device__ (float x, float y) { return a * x + y; });

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, y.begin(), y.end(), picture, [=] __device__ (float v) { return heatColor(v, -2, 2); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 25 lines: [add/smart_live.cu](../benchmarks/compare/add/smart_live.cu)
<!-- file: ../benchmarks/compare/add/smart_live.cu -->
```cpp
// Two waves on water. y += a * x adds them. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto x = smartOwn<float>(w, h), y = smartOwn<float>(w, h);
	smartWindow window(960, 720, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		smartFor2D(i, j, w, h, x, y)
		{
			x(i, j) = ring(i, j, 200, 240, time);
			y(i, j) = ring(i, j, 440, 240, time);
		};
		const float a = 1;
		smartFor(i, n, x, y) { y[i] += a * x[i]; };

		window.show(y, -2, 2);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```

### A flame on a metal plate
Every place becomes the average of its four neighbours, 20 times for each picture.

**Look at:**
* **Two arrays:** all three write to a second array and then exchange them. Reading and writing the same one would be wrong.
* **After the exchange,** Thrust needs new pointers for its functions. In the other two, the variables themselves are exchanged.
* **The edge** has no neighbours on one side, so all three skip it.
* Smart CUDA uses a normal kernel here, to show that this works too. `smartFor2D` would be shorter.

**Plain CUDA**, 50 lines: [heat/plain_live.cu](../benchmarks/compare/heat/plain_live.cu)
<!-- file: ../benchmarks/compare/heat/plain_live.cu -->
```cpp
// A flame moves over a metal plate, and the heat spreads. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

__global__ void burn(float *plate, int w, int h, float x, float y)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h && (i - x) * (i - x) + (j - y) * (j - y) < 100) plate[i + w * j] = 1;
}

__global__ void spread(const float *now, float *next, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
	next[i + w * j] = 0.25f * (now[i - 1 + w * j] + now[i + 1 + w * j] + now[i + w * (j - 1)] + now[i + w * (j + 1)]);
}

__global__ void colors(const float *a, uchar4 *picture, int n, float low, float high)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(a[i], low, high);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	float *now, *next;
	CHECK(cudaMalloc(&now, n * sizeof(float)));
	CHECK(cudaMalloc(&next, n * sizeof(float)));
	CHECK(cudaMemset(now, 0, n * sizeof(float)));
	CHECK(cudaMemset(next, 0, n * sizeof(float)));
	PictureWindow window(w, h, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		burn<<<blocks, threads>>>(now, w, h, 320 + 200 * cosf(time), 240 + 150 * sinf(time));
		for (int step = 0; step < 20; step++)
		{
			spread<<<blocks, threads>>>(now, next, w, h);
			std::swap(now, next);
		}

		uchar4 *picture = window.begin();
		colors<<<(n + 255) / 256, 256>>>(now, picture, n, 0.0f, 1.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(now));
	CHECK(cudaFree(next));
	return 0;
}
```

**Thrust**, 44 lines: [heat/thrust_live.cu](../benchmarks/compare/heat/thrust_live.cu)
<!-- file: ../benchmarks/compare/heat/thrust_live.cu -->
```cpp
// A flame moves over a metal plate, and the heat spreads. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <cmath>

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> now(n), next(n);
	thrust::counting_iterator<int> first(0);
	PictureWindow window(w, h, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float x = 320 + 200 * cosf(time), y = 240 + 150 * sinf(time);
		float *plate = now.data().get();
		thrust::for_each_n(thrust::device, first, n, [=] __device__ (int k)
		{
			const int i = k % w, j = k / w;
			if ((i - x) * (i - x) + (j - y) * (j - y) < 100) plate[k] = 1;
		});
		for (int step = 0; step < 20; step++)
		{
			const float *a = now.data().get(); // the pointers change with every swap
			float *b = next.data().get();
			thrust::for_each_n(thrust::device, first, n, [=] __device__ (int k)
			{
				const int i = k % w, j = k / w;
				if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
				b[k] = 0.25f * (a[k - 1] + a[k + 1] + a[k - w] + a[k + w]);
			});
			now.swap(next);
		}

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, now.begin(), now.end(), picture, [=] __device__ (float v) { return heatColor(v, 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 27 lines: [heat/smart_live.cu](../benchmarks/compare/heat/smart_live.cu)
<!-- file: ../benchmarks/compare/heat/smart_live.cu -->
```cpp
// A flame moves over a metal plate, and the heat spreads. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	next(i, j) = 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1));
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480;
	auto now = smartOwn<float>(w, h), next = smartOwn<float>(w, h);
	smartWindow window(960, 720, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float x = 320 + 200 * cosf(time), y = 240 + 150 * sinf(time);
		smartFor2D(i, j, w, h, now) { if ((i - x) * (i - x) + (j - y) * (j - y) < 100) now(i, j) = 1; };
		for (int step = 0; step < 20; step++)
		{
			smartLaunch(spread, now.shape(), now, next);
			swap(now, next);
		}

		window.show(now, 0, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```

### How alike are two patterns?
The sum of all products `x * y` is largest when both patterns lie on top of each other. The number is shown in the window.

**Look at:**
* **A sum is not simple in parallel:** two threads cannot add to the same number at the same time. In plain CUDA, every thread adds up its own share, and the CPU adds the shares.
* **Thrust and Smart CUDA** have a function for it: `thrust::reduce` and `smartSum`. Note the `0.0` in Thrust: with `0.0f`, it would add as a `float` and be less exact.

**Plain CUDA**, 68 lines: [dot/plain_live.cu](../benchmarks/compare/dot/plain_live.cu)
<!-- file: ../benchmarks/compare/dot/plain_live.cu -->
```cpp
// How alike are two patterns? The sum of x * y tells. It is largest when they lie on top of each other. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

__global__ void rings(float *a, int w, int h, float x, float y, float time)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h) a[i + w * j] = ring(i, j, x, y, time);
}

__global__ void multiply(const float *x, const float *y, float *each, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) each[i] = x[i] * y[i];
}

// each thread adds up its share. the CPU adds the shares
__global__ void sum(const float *a, int n, double *shares)
{
	int t = threadIdx.x + blockIdx.x * blockDim.x, threads = gridDim.x * blockDim.x;
	double sum = 0;
	for (int i = t; i < n; i += threads) sum += a[i];
	shares[t] = sum;
}

__global__ void colors(const float *a, uchar4 *picture, int n, float low, float high)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(a[i], low, high);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	const int all = (n + 255) / 256;
	float *x, *y, *each;
	double *gshares;
	std::vector<double> shares(16 * 256);
	CHECK(cudaMalloc(&x, n * sizeof(float)));
	CHECK(cudaMalloc(&y, n * sizeof(float)));
	CHECK(cudaMalloc(&each, n * sizeof(float)));
	CHECK(cudaMalloc(&gshares, shares.size() * sizeof(double)));
	PictureWindow window(w, h, "dot", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		rings<<<blocks, threads>>>(x, w, h, 320.0f, 240.0f, 0.0f);
		rings<<<blocks, threads>>>(y, w, h, 320 + 60 * sinf(time), 240.0f, 0.0f);
		multiply<<<all, 256>>>(x, y, each, n);
		sum<<<16, 256>>>(each, n, gshares);
		CHECK(cudaMemcpy(shares.data(), gshares, shares.size() * sizeof(double), cudaMemcpyDeviceToHost));
		double total = 0;
		for (double s : shares) total += s;

		char text[50];
		snprintf(text, sizeof(text), "alike: %.3f", total / n);
		window.label(text);
		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(each, picture, n, -1.0f, 1.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(x));
	CHECK(cudaFree(y));
	CHECK(cudaFree(each));
	CHECK(cudaFree(gshares));
	return 0;
}
```

**Thrust**, 37 lines: [dot/thrust_live.cu](../benchmarks/compare/dot/thrust_live.cu)
<!-- file: ../benchmarks/compare/dot/thrust_live.cu -->
```cpp
// How alike are two patterns? The sum of x * y tells. It is largest when they lie on top of each other. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <cmath>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> x(n), y(n), each(n);
	PictureWindow window(w, h, "dot", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float moved = 320 + 60 * sinf(time);
		thrust::tabulate(x.begin(), x.end(), [=] __device__ (int k) { return ring(k % w, k / w, 320, 240, 0); });
		thrust::tabulate(y.begin(), y.end(), [=] __device__ (int k) { return ring(k % w, k / w, moved, 240, 0); });
		thrust::transform(x.begin(), x.end(), y.begin(), each.begin(), thrust::multiplies<float>());
		const double total = thrust::reduce(each.begin(), each.end(), 0.0);

		char text[50];
		snprintf(text, sizeof(text), "alike: %.3f", total / n);
		window.label(text);
		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, each.begin(), each.end(), picture, [=] __device__ (float v) { return heatColor(v, -1, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 30 lines: [dot/smart_live.cu](../benchmarks/compare/dot/smart_live.cu)
<!-- file: ../benchmarks/compare/dot/smart_live.cu -->
```cpp
// How alike are two patterns? The sum of x * y tells. It is largest when they lie on top of each other. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto x = smartOwn<float>(w, h), y = smartOwn<float>(w, h), each = smartOwn<float>(w, h);
	smartWindow window(960, 720, "dot", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float moved = 320 + 60 * sinf(time);
		smartFor2D(i, j, w, h, x, y)
		{
			x(i, j) = ring(i, j, 320, 240, 0);
			y(i, j) = ring(i, j, moved, 240, 0);
		};
		smartFor(i, n, x, y, each) { each[i] = x[i] * y[i]; };
		const double total = smartSum(each);

		char text[50];
		snprintf(text, sizeof(text), "alike: %.3f", total / n);
		window.label(text);
		window.show(each, -1, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```

### Sorting
Random values above a level that goes up and down, sorted from dark to bright.

**Look at:**
* **Keeping some values:** in plain CUDA, every thread takes the next free place with `atomicAdd`. The order gets lost, but they are sorted afterwards anyway.
* **Sorting:** the plain version is a bitonic sort, which compares pairs in about 190 passes. It is short, but Thrust is more than twice as fast. Do not write your own.
* **Smart CUDA calls Thrust** for both.

**Plain CUDA**, 74 lines: [sort/plain_live.cu](../benchmarks/compare/sort/plain_live.cu)
<!-- file: ../benchmarks/compare/sort/plain_live.cu -->
```cpp
// Random values above a level that goes up and down, sorted from dark to bright. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a random number from 0 to 1, from its position
__device__ float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

__global__ void makeValues(float *a, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) a[i] = randomAt(i);
}

__global__ void fill(float *a, int n, float value)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) a[i] = value;
}

// the order does not matter yet, so every thread takes the next free place
__global__ void filter(const float *in, int n, float level, float *out, int *count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n && in[i] > level) out[atomicAdd(count, 1)] = in[i];
}

// one pass of a bitonic sort, for a size that is a power of 2
__global__ void sortPass(float *a, int size, int group, int distance)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= size / 2) return;
	int low = i / distance * distance * 2 + i % distance, high = low + distance;
	bool up = (low / group) % 2 == 0;
	float x = a[low], y = a[high];
	if ((x > y) == up) { a[low] = y; a[high] = x; }
}

// the places behind the last value stay dark
__global__ void colors(const float *a, uchar4 *picture, int n, int count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(i < count ? a[i] : 0, 0, 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int all = (n + 255) / 256;
	int size = 1;
	while (size < n) size *= 2;
	float *in, *out;
	int *gcount, count;
	CHECK(cudaMalloc(&in, n * sizeof(float)));
	CHECK(cudaMalloc(&out, size * sizeof(float)));
	CHECK(cudaMalloc(&gcount, sizeof(int)));
	makeValues<<<all, 256>>>(in, n);
	PictureWindow window(w, h, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		CHECK(cudaMemset(gcount, 0, sizeof(int)));
		fill<<<(size + 255) / 256, 256>>>(out, size, INFINITY);
		filter<<<all, 256>>>(in, n, level, out, gcount);
		for (int group = 2; group <= size; group *= 2)
			for (int distance = group / 2; distance > 0; distance /= 2)
				sortPass<<<(size / 2 + 255) / 256, 256>>>(out, size, group, distance);
		CHECK(cudaMemcpy(&count, gcount, sizeof(int), cudaMemcpyDeviceToHost));

		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(out, picture, n, count);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(in));
	CHECK(cudaFree(out));
	CHECK(cudaFree(gcount));
	return 0;
}
```

**Thrust**, 38 lines: [sort/thrust_live.cu](../benchmarks/compare/sort/thrust_live.cu)
<!-- file: ../benchmarks/compare/sort/thrust_live.cu -->
```cpp
// Random values above a level that goes up and down, sorted from dark to bright. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/fill.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cmath>

// a random number from 0 to 1, from its position
__device__ float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> in(n), out(n);
	thrust::tabulate(in.begin(), in.end(), [=] __device__ (int k) { return randomAt(k); });
	PictureWindow window(w, h, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		auto end = thrust::copy_if(in.begin(), in.end(), out.begin(), [=] __device__ (float v) { return v > level; });
		thrust::sort(out.begin(), end);
		thrust::fill(end, out.end(), 0.0f); // the places behind the last value stay dark

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, out.begin(), out.end(), picture, [=] __device__ (float v) { return heatColor(v, 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 32 lines: [sort/smart_live.cu](../benchmarks/compare/sort/smart_live.cu)
<!-- file: ../benchmarks/compare/sort/smart_live.cu -->
```cpp
// Random values above a level that goes up and down, sorted from dark to bright. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

// a random number from 0 to 1, from its position
smartAnywhere float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

struct Above
{
	float level;
	smartAnywhere bool operator()(float v) const { return v > level; }
};

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto in = smartOwn<float>(n), shown = smartOwn<float>(w, h);
	smartFor(i, n, in) { in[i] = randomAt((unsigned int)i); };
	smartWindow window(960, 720, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		auto out = smartFilter(in, Above{level});
		smartSort(out);

		smartFor(i, n, out, shown) { shown[i] = i < out.size() ? out[i] : 0; }; // the rest stays dark
		window.show(shown, 0, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```

### A mosaic
Every tile gets the mean of its 256 pixels.

**Look at:**
* **Two ways to think:** in plain CUDA and Smart CUDA, all pixels add to the sum of their tile with `atomicAdd`. Thrust first sorts the pixels by tile, and then adds up neighbours.
* **Starting from 0:** plain CUDA needs `cudaMemset`. New memory of Smart CUDA is always 0.

**Plain CUDA**, 63 lines: [groups/plain_live.cu](../benchmarks/compare/groups/plain_live.cu)
<!-- file: ../benchmarks/compare/groups/plain_live.cu -->
```cpp
// A mosaic. Every tile gets the mean of its pixels. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

__global__ void rings(float *a, int w, int h, float x, float y, float time)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h) a[i + w * j] = ring(i, j, x, y, time);
}

// which tile does each pixel belong to?
__global__ void findTiles(int *tile, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h) tile[i + w * j] = i / 16 + w / 16 * (j / 16);
}

__global__ void collect(const int *tile, const float *value, int n, float *sum, int *count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	atomicAdd(&sum[tile[i]], value[i]);
	atomicAdd(&count[tile[i]], 1);
}

__global__ void colors(const int *tile, const float *sum, const int *count, uchar4 *picture, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(sum[tile[i]] / count[tile[i]], -1, 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int tiles = (w / 16) * (h / 16), all = (n + 255) / 256;
	const dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	int *tile, *count;
	float *value, *sum;
	CHECK(cudaMalloc(&tile, n * sizeof(int)));
	CHECK(cudaMalloc(&value, n * sizeof(float)));
	CHECK(cudaMalloc(&sum, tiles * sizeof(float)));
	CHECK(cudaMalloc(&count, tiles * sizeof(int)));
	findTiles<<<blocks, threads>>>(tile, w, h);
	PictureWindow window(w, h, "groups", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		rings<<<blocks, threads>>>(value, w, h, 320.0f, 240.0f, time);
		CHECK(cudaMemset(sum, 0, tiles * sizeof(float)));
		CHECK(cudaMemset(count, 0, tiles * sizeof(int)));
		collect<<<all, 256>>>(tile, value, n, sum, count);

		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(tile, sum, count, picture, n);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(tile));
	CHECK(cudaFree(value));
	CHECK(cudaFree(sum));
	CHECK(cudaFree(count));
	return 0;
}
```

**Thrust**, 41 lines: [groups/thrust_live.cu](../benchmarks/compare/groups/thrust_live.cu)
<!-- file: ../benchmarks/compare/groups/thrust_live.cu -->
```cpp
// A mosaic. Every tile gets the mean of its pixels. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cmath>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int tiles = (w / 16) * (h / 16);
	thrust::device_vector<int> tile(n), sorted(n);
	thrust::device_vector<float> value(n), sum(tiles), count(tiles);
	thrust::tabulate(tile.begin(), tile.end(), [=] __device__ (int k) { return k % w / 16 + w / 16 * (k / w / 16); });
	PictureWindow window(w, h, "groups", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		thrust::tabulate(value.begin(), value.end(), [=] __device__ (int k) { return ring(k % w, k / w, 320, 240, time); });
		sorted = tile;
		thrust::sort_by_key(sorted.begin(), sorted.end(), value.begin());
		thrust::reduce_by_key(sorted.begin(), sorted.end(), value.begin(), thrust::make_discard_iterator(), sum.begin());
		thrust::reduce_by_key(sorted.begin(), sorted.end(), thrust::constant_iterator<float>(1), thrust::make_discard_iterator(), count.begin());

		uchar4 *picture = window.begin();
		const float *s = sum.data().get(), *c = count.data().get();
		thrust::transform(thrust::device, tile.begin(), tile.end(), picture, [=] __device__ (int t) { return heatColor(s[t] / c[t], -1, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 33 lines: [groups/smart_live.cu](../benchmarks/compare/groups/smart_live.cu)
<!-- file: ../benchmarks/compare/groups/smart_live.cu -->
```cpp
// A mosaic. Every tile gets the mean of its pixels. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

smartCompute collect(smartView<int> tile, smartView<float> value, smartView<float, smartWrite> sum, smartView<int, smartWrite> count)
{
	smartSize i = smartX();
	if (i >= tile.size()) return;
	atomicAdd(&sum[tile[i]], value[i]);
	atomicAdd(&count[tile[i]], 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int tiles = (w / 16) * (h / 16);
	auto tile = smartOwn<int>(w, h);
	auto value = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, tile) { tile(i, j) = (int)(i / 16 + w / 16 * (j / 16)); };
	smartWindow window(960, 720, "groups", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		smartFor2D(i, j, w, h, value) { value(i, j) = ring(i, j, 320, 240, time); };
		auto sum = smartOwn<float>(tiles); // new memory is 0
		auto count = smartOwn<int>(tiles);
		smartLaunch(collect, n, tile, value, sum, count);

		smartFor(i, n, tile, value, sum, count) { value[i] = sum[tile[i]] / count[tile[i]]; };
		window.show(value, -1, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```

### Bodies that pull on each other
4000 bodies, and each one feels all others: 16 million pulls in every step.

**Look at:**
* **The physics** is the same in all three, and is most of the work.
* **The picture** is the largest difference. In plain CUDA and Thrust, every body adds light to some pixels, seen from the front. `showPoints` does this in 3D: drag to turn, scroll to zoom. That is why this picture is not exactly the same.
* The pointers in Thrust are taken once, because these arrays are never exchanged.

**Plain CUDA**, 83 lines: [nbody/plain_live.cu](../benchmarks/compare/nbody/plain_live.cu)
<!-- file: ../benchmarks/compare/nbody/plain_live.cu -->
```cpp
// 4000 bodies that pull on each other. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// two groups of bodies, which turn and fly towards each other
__device__ void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

__global__ void startAll(float4 *bodies, float4 *speeds, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) start(i, n, bodies[i], speeds[i]);
}

__global__ void pull(const float4 *bodies, float4 *speeds, int n, float dt)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	const float4 me = bodies[i];
	float ax = 0, ay = 0, az = 0;
	for (int j = 0; j < n; j++)
	{
		const float4 other = bodies[j];
		float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
		float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
		float strength = other.w * near * near * near;
		ax += dx * strength; ay += dy * strength; az += dz * strength;
	}
	speeds[i].x += ax * dt; speeds[i].y += ay * dt; speeds[i].z += az * dt;
}

__global__ void move(float4 *bodies, const float4 *speeds, int n, float dt)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
}

// every body adds light to the pixels around it
__global__ void addLight(const float4 *bodies, int n, int *light, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	const float x = w / 2 + bodies[i].x * h / 2, y = h / 2 - bodies[i].y * h / 2; // seen from the front
	for (int q = (int)y - 1; q <= (int)y + 1; q++)
		for (int p = (int)x - 1; p <= (int)x + 1; p++)
			if (p >= 0 && q >= 0 && p < w && q < h) atomicAdd(&light[p + w * q], p == (int)x && q == (int)y ? 4 : 1);
}

__global__ void colors(const int *light, uchar4 *picture, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(1 - expf(-0.2f * light[i]), 0, 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int count = 4000, groups = (count + 255) / 256;
	const float dt = 0.002f;
	float4 *bodies, *speeds;
	int *light;
	CHECK(cudaMalloc(&bodies, count * sizeof(float4)));
	CHECK(cudaMalloc(&speeds, count * sizeof(float4)));
	CHECK(cudaMalloc(&light, n * sizeof(int)));
	startAll<<<groups, 256>>>(bodies, speeds, count);
	PictureWindow window(w, h, "nbody", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			pull<<<groups, 256>>>(bodies, speeds, count, dt);
			move<<<groups, 256>>>(bodies, speeds, count, dt);
		}

		uchar4 *picture = window.begin();
		CHECK(cudaMemset(light, 0, n * sizeof(int)));
		addLight<<<groups, 256>>>(bodies, count, light, w, h);
		colors<<<(n + 255) / 256, 256>>>(light, picture, n);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(bodies));
	CHECK(cudaFree(speeds));
	CHECK(cudaFree(light));
	return 0;
}
```

**Thrust**, 67 lines: [nbody/thrust_live.cu](../benchmarks/compare/nbody/thrust_live.cu)
<!-- file: ../benchmarks/compare/nbody/thrust_live.cu -->
```cpp
// 4000 bodies that pull on each other. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/fill.h>
#include <thrust/transform.h>
#include <cmath>

// two groups of bodies, which turn and fly towards each other
__device__ void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int count = 4000;
	const float dt = 0.002f;
	thrust::device_vector<float4> gbodies(count), gspeeds(count);
	thrust::device_vector<int> glight(n);
	float4 *bodies = gbodies.data().get(), *speeds = gspeeds.data().get(); // for the functions below
	int *light = glight.data().get();
	thrust::counting_iterator<int> first(0);
	thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i) { start(i, count, bodies[i], speeds[i]); });
	PictureWindow window(w, h, "nbody", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i)
			{
				const float4 me = bodies[i];
				float ax = 0, ay = 0, az = 0;
				for (int j = 0; j < count; j++)
				{
					const float4 other = bodies[j];
					float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
					float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
					float strength = other.w * near * near * near;
					ax += dx * strength; ay += dy * strength; az += dz * strength;
				}
				speeds[i].x += ax * dt; speeds[i].y += ay * dt; speeds[i].z += az * dt;
			});
			thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i)
			{
				bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
			});
		}

		uchar4 *picture = window.begin();
		thrust::fill(glight.begin(), glight.end(), 0);
		thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i) // every body adds light to the pixels around it
		{
			const float x = w / 2 + bodies[i].x * h / 2, y = h / 2 - bodies[i].y * h / 2; // seen from the front
			for (int q = (int)y - 1; q <= (int)y + 1; q++)
				for (int p = (int)x - 1; p <= (int)x + 1; p++)
					if (p >= 0 && q >= 0 && p < w && q < h) atomicAdd(&light[p + w * q], p == (int)x && q == (int)y ? 4 : 1);
		});
		thrust::transform(thrust::device, glight.begin(), glight.end(), picture, [=] __device__ (int v) { return heatColor(1 - expf(-0.2f * v), 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
```

**Smart CUDA**, 45 lines: [nbody/smart_live.cu](../benchmarks/compare/nbody/smart_live.cu)
<!-- file: ../benchmarks/compare/nbody/smart_live.cu -->
```cpp
// 4000 bodies that pull on each other. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// two groups of bodies, which turn and fly towards each other
smartAnywhere void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

int main(int argc, char **argv)
{
	const int n = 4000;
	const float dt = 0.002f;
	auto bodies = smartOwn<float4>(n), speeds = smartOwn<float4>(n);
	smartFor(i, n, bodies, speeds) { start((int)i, n, bodies[i], speeds[i]); };
	smartWindow window(960, 720, "nbody", argc < 2);
	window.camera.yaw = window.camera.pitch = 0; // from the front
	window.camera.zoom = 1.8f;

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			smartFor(i, n, bodies, speeds)
			{
				const float4 me = bodies[i];
				float ax = 0, ay = 0, az = 0;
				for (int j = 0; j < n; j++)
				{
					const float4 other = bodies[j];
					float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
					float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
					float strength = other.w * near * near * near;
					ax += dx * strength; ay += dy * strength; az += dz * strength;
				}
				speeds[i].x += ax * dt; speeds[i].y += ay * dt; speeds[i].z += az * dt;
			};
			smartFor(i, n, bodies, speeds)
			{
				bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
			};
		}

		window.showPoints(bodies, 0.006f); // in 3D: drag to turn, scroll to zoom
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
```
