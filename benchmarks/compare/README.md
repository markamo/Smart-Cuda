# The same problem in plain CUDA, Thrust and Smart CUDA

Six problems, each solved three times. Every file has a function `run`, which takes data from the CPU and returns the result to the CPU. [compare.cu](compare.cu) runs all of them, compares each result with a normal loop on the CPU, and measures the time:
```
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8 --target compareExample
./build/compareExample
```

| | Lines: plain CUDA | Thrust | Smart CUDA | Time: plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|---|---|---|
| [Add two arrays](#add-two-arrays) | 26 | 15 | **6** | 12.5 ms | 12.6 ms | 12.4 ms |
| [Spread heat](#spread-heat) | 33 | 28 | **19** | 5.8 ms | 12.5 ms | 6.6 ms |
| [Sum of products](#sum-of-products) | 34 | 8 | **7** | 6.7 ms | 6.6 ms | 7.1 ms |
| [Filter and sort](#filter-and-sort) | 51 | 18 | **14** | 19.4 ms | 7.9 ms | 8.1 ms |
| [Mean of each group](#mean-of-each-group) | 39 | **19** | 20 | 6.8 ms | 7.8 ms | 6.6 ms |
| [Gravity](#gravity) | 37 | 34 | **21** | 2.2 ms | 4.0 ms | 2.3 ms |
| All six | 220 | 122 | **87** | | | |

Lines without empty lines and comments. Times are the median of 21 rounds on a TITAN RTX with CUDA 12.0, with all copies and allocations. Other programs were running on the computer. CUDA 13.1 gave the same picture, except for gravity with Thrust.

**With a live window:** the same six problems as complete programs are in `plain_live.cu`, `thrust_live.cu` and `smart_live.cu` of each folder, and explained in the [blackbook](../../blackbook/4_three_ways.md).

## When to use which
| | Good for | Less good for |
|---|---|---|
| **Plain CUDA** | Full control: shared memory, streams, textures, the last few percent of speed | Everything around the kernel is your job: memory, sizes in bytes, blocks and threads, errors |
| **Thrust** | Sorting, sums, scans, and anything that is a chain of known algorithms. Many more algorithms than Smart CUDA, and years of testing | Neighbours and 2D data. The work goes into a `struct` that carries its own pointers |
| **Smart CUDA** | Loops, 2D and 3D data, simulations, and seeing the result live. The same file also runs without a GPU | Few algorithms of its own. New, with few users. Starting a kernel takes about 1 us longer |

You do not have to choose one: `a.data()` gives Thrust the pointer of a `smartMemory`, and normal kernels work with both.

These programs were written by the authors of Smart CUDA. If you know a better version for plain CUDA or Thrust, please send it.

## Add two arrays
`y += a * x`, 3 million numbers. The data starts and ends in a `std::vector`.

**Plain CUDA**, 26 lines: [add/plain.cu](add/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void add(float a, const float *x, float *y, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) y[i] += a * x[i];
}

std::vector<float> run(float a, const std::vector<float> &x, std::vector<float> y)
{
	const int n = (int)x.size();
	const size_t bytes = n * sizeof(float);
	float *gx, *gy;
	CHECK(cudaMalloc(&gx, bytes));
	CHECK(cudaMalloc(&gy, bytes));
	CHECK(cudaMemcpy(gx, x.data(), bytes, cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(gy, y.data(), bytes, cudaMemcpyHostToDevice));
	add<<<(n + 255) / 256, 256>>>(a, gx, gy, n);
	CHECK(cudaGetLastError());
	CHECK(cudaMemcpy(y.data(), gy, bytes, cudaMemcpyDeviceToHost));
	CHECK(cudaFree(gx));
	CHECK(cudaFree(gy));
	return y;
}
```

**Thrust**, 15 lines: [add/thrust.cu](add/thrust.cu)
```C++
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <vector>

struct Add
{
	float a;
	__host__ __device__ float operator()(float x, float y) const { return a * x + y; }
};

std::vector<float> run(float a, const std::vector<float> &x, std::vector<float> y)
{
	thrust::device_vector<float> gx(x.begin(), x.end()), gy(y.begin(), y.end());
	thrust::transform(gx.begin(), gx.end(), gy.begin(), gy.begin(), Add{a});
	thrust::copy(gy.begin(), gy.end(), y.begin());
	return y;
}
```

**Smart CUDA**, 6 lines: [add/smart.cu](add/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_030.h"

std::vector<float> run(float a, const std::vector<float> &x, std::vector<float> y)
{
	smartFor(i, x.size(), x, y) { y[i] += a * x[i]; };
	return y;
}
```

One simple loop. This is where `smartFor` saves the most. Nearly all of the time is copying, so the three take the same time. For such a short calculation, a normal loop on the CPU can be the better choice.

## Spread heat
1000 steps on a plate of 700 x 500 places. Each place becomes the average of its four neighbours, and the edge stays as it is.

**Plain CUDA**, 33 lines: [heat/plain.cu](heat/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)
#include <utility>

__global__ void spread(const float *now, float *next, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
	next[i + w * j] = 0.25f * (now[i - 1 + w * j] + now[i + 1 + w * j] + now[i + w * (j - 1)] + now[i + w * (j + 1)]);
}

std::vector<float> run(std::vector<float> plate, int w, int h, int steps)
{
	const size_t bytes = plate.size() * sizeof(float);
	float *now, *next;
	CHECK(cudaMalloc(&now, bytes));
	CHECK(cudaMalloc(&next, bytes));
	CHECK(cudaMemcpy(now, plate.data(), bytes, cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(next, now, bytes, cudaMemcpyDeviceToDevice)); // the edge
	dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	for (int s = 0; s < steps; s++)
	{
		spread<<<blocks, threads>>>(now, next, w, h);
		std::swap(now, next);
	}
	CHECK(cudaGetLastError());
	CHECK(cudaMemcpy(plate.data(), now, bytes, cudaMemcpyDeviceToHost));
	CHECK(cudaFree(now));
	CHECK(cudaFree(next));
	return plate;
}
```

**Thrust**, 28 lines: [heat/thrust.cu](heat/thrust.cu)
```C++
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <vector>

struct Spread
{
	const float *now;
	float *next;
	int w, h;
	__device__ void operator()(int k) const
	{
		int i = k % w, j = k / w;
		if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
		next[k] = 0.25f * (now[k - 1] + now[k + 1] + now[k - w] + now[k + w]);
	}
};

std::vector<float> run(std::vector<float> plate, int w, int h, int steps)
{
	thrust::device_vector<float> now(plate.begin(), plate.end()), next = now; // next: the edge
	for (int s = 0; s < steps; s++)
	{
		thrust::for_each_n(thrust::device, thrust::counting_iterator<int>(0), w * h, Spread{now.data().get(), next.data().get(), w, h});
		now.swap(next);
	}
	thrust::copy(now.begin(), now.end(), plate.begin());
	return plate;
}
```

**Smart CUDA**, 19 lines: [heat/smart.cu](heat/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_030.h"

smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	next(i, j) = 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1));
}

std::vector<float> run(std::vector<float> plate, int w, int h, int steps)
{
	auto now = smartOwn<float>(w, h), next = smartOwn<float>(w, h);
	now = plate;
	next = now; // the edge
	for (int s = 0; s < steps; s++)
	{
		smartLaunch(spread, now.shape(), now, next);
		swap(now, next);
	}
	return now.toVector();
}
```

Plain CUDA is the fastest: Smart CUDA adds about 1 us to each of the 1000 starts, to find the GPU and check for errors. Thrust waits for the GPU after every step, and has to compute `i` and `j` with a division.

## Sum of products
The sum of `x * y`, 3 million numbers, as a `double`.

**Plain CUDA**, 34 lines: [dot/plain.cu](dot/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

// each thread adds up its share. the CPU adds the shares
__global__ void dot(const float *x, const float *y, int n, double *shares)
{
	int t = threadIdx.x + blockIdx.x * blockDim.x, threads = gridDim.x * blockDim.x;
	double sum = 0;
	for (int i = t; i < n; i += threads) sum += (double)x[i] * y[i];
	shares[t] = sum;
}

double run(const std::vector<float> &x, const std::vector<float> &y)
{
	const int n = (int)x.size();
	const size_t bytes = n * sizeof(float);
	float *gx, *gy;
	double *gshares;
	std::vector<double> shares(64 * 256);
	CHECK(cudaMalloc(&gx, bytes));
	CHECK(cudaMalloc(&gy, bytes));
	CHECK(cudaMalloc(&gshares, shares.size() * sizeof(double)));
	CHECK(cudaMemcpy(gx, x.data(), bytes, cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(gy, y.data(), bytes, cudaMemcpyHostToDevice));
	dot<<<64, 256>>>(gx, gy, n, gshares);
	CHECK(cudaGetLastError());
	CHECK(cudaMemcpy(shares.data(), gshares, shares.size() * sizeof(double), cudaMemcpyDeviceToHost));
	CHECK(cudaFree(gx));
	CHECK(cudaFree(gy));
	CHECK(cudaFree(gshares));
	double total = 0;
	for (double s : shares) total += s;
	return total;
}
```

**Thrust**, 8 lines: [dot/thrust.cu](dot/thrust.cu)
```C++
#include <thrust/device_vector.h>
#include <thrust/inner_product.h>
#include <vector>

double run(const std::vector<float> &x, const std::vector<float> &y)
{
	thrust::device_vector<float> gx(x.begin(), x.end()), gy(y.begin(), y.end());
	return thrust::inner_product(gx.begin(), gx.end(), gy.begin(), 0.0);
}
```

**Smart CUDA**, 7 lines: [dot/smart.cu](dot/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"

double run(const std::vector<float> &x, const std::vector<float> &y)
{
	auto each = smartOwn<double>(x.size());
	smartFor(i, x.size(), x, y, each) { each[i] = (double)x[i] * y[i]; };
	return smartSum(each);
}
```

**Thrust is the best choice here:** one line, and nothing to get wrong. Smart CUDA stores the products first and then adds them, which costs a little time and memory. Plain CUDA needs a method of its own: here, every thread adds up a share.

## Filter and sort
Keep the values above a level, and sort them. 3 million numbers.

**Plain CUDA**, 51 lines: [sort/plain.cu](sort/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)
#include <cmath>

__global__ void fill(float *a, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) a[i] = INFINITY;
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

std::vector<float> run(const std::vector<float> &values, float level)
{
	const int n = (int)values.size();
	float *in, *out;
	int *gcount, count;
	CHECK(cudaMalloc(&in, n * sizeof(float)));
	CHECK(cudaMalloc(&gcount, sizeof(int)));
	CHECK(cudaMemset(gcount, 0, sizeof(int)));
	CHECK(cudaMemcpy(in, values.data(), n * sizeof(float), cudaMemcpyHostToDevice));
	int size = 1;
	while (size < n) size *= 2;
	CHECK(cudaMalloc(&out, size * sizeof(float)));
	fill<<<(size + 255) / 256, 256>>>(out, size);
	filter<<<(n + 255) / 256, 256>>>(in, n, level, out, gcount);
	for (int group = 2; group <= size; group *= 2)
		for (int distance = group / 2; distance > 0; distance /= 2)
			sortPass<<<(size / 2 + 255) / 256, 256>>>(out, size, group, distance);
	CHECK(cudaGetLastError());
	CHECK(cudaMemcpy(&count, gcount, sizeof(int), cudaMemcpyDeviceToHost));
	std::vector<float> result(count);
	CHECK(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost));
	CHECK(cudaFree(in));
	CHECK(cudaFree(out));
	CHECK(cudaFree(gcount));
	return result;
}
```

**Thrust**, 18 lines: [sort/thrust.cu](sort/thrust.cu)
```C++
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <vector>

struct Above
{
	float level;
	__host__ __device__ bool operator()(float v) const { return v > level; }
};

std::vector<float> run(const std::vector<float> &values, float level)
{
	thrust::device_vector<float> in(values.begin(), values.end()), out(values.size());
	out.erase(thrust::copy_if(in.begin(), in.end(), out.begin(), Above{level}), out.end());
	thrust::sort(out.begin(), out.end());
	std::vector<float> result(out.size());
	thrust::copy(out.begin(), out.end(), result.begin());
	return result;
}
```

**Smart CUDA**, 14 lines: [sort/smart.cu](sort/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"

struct Above
{
	float level;
	smartAnywhere bool operator()(float v) const { return v > level; }
};

std::vector<float> run(const std::vector<float> &values, float level)
{
	smartMemory<float> in;
	in = values;
	auto out = smartFilter(in, Above{level});
	smartSort(out);
	return out.toVector();
}
```

**Do not write your own sort.** The one in plain CUDA is short and correct, but simple: it takes more than twice as long as the one in Thrust. Smart CUDA calls Thrust for this, so both take the same time.

## Mean of each group
3 million values, each in one of 1000 groups. What is the mean of each group?

**Plain CUDA**, 39 lines: [groups/plain.cu](groups/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void collect(const int *group, const float *value, int n, float *sum, int *count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	atomicAdd(&sum[group[i]], value[i]);
	atomicAdd(&count[group[i]], 1);
}

std::vector<float> run(const std::vector<int> &group, const std::vector<float> &value, int groups)
{
	const int n = (int)group.size();
	int *ggroup, *gcount;
	float *gvalue;
	float *gsum;
	CHECK(cudaMalloc(&ggroup, n * sizeof(int)));
	CHECK(cudaMalloc(&gvalue, n * sizeof(float)));
	CHECK(cudaMalloc(&gsum, groups * sizeof(float)));
	CHECK(cudaMalloc(&gcount, groups * sizeof(int)));
	CHECK(cudaMemcpy(ggroup, group.data(), n * sizeof(int), cudaMemcpyHostToDevice));
	CHECK(cudaMemcpy(gvalue, value.data(), n * sizeof(float), cudaMemcpyHostToDevice));
	CHECK(cudaMemset(gsum, 0, groups * sizeof(float)));
	CHECK(cudaMemset(gcount, 0, groups * sizeof(int)));
	collect<<<(n + 255) / 256, 256>>>(ggroup, gvalue, n, gsum, gcount);
	CHECK(cudaGetLastError());
	std::vector<float> mean(groups);
	std::vector<int> count(groups);
	CHECK(cudaMemcpy(mean.data(), gsum, groups * sizeof(float), cudaMemcpyDeviceToHost));
	CHECK(cudaMemcpy(count.data(), gcount, groups * sizeof(int), cudaMemcpyDeviceToHost));
	CHECK(cudaFree(ggroup));
	CHECK(cudaFree(gvalue));
	CHECK(cudaFree(gsum));
	CHECK(cudaFree(gcount));
	for (int g = 0; g < groups; g++) mean[g] /= count[g];
	return mean;
}
```

**Thrust**, 19 lines: [groups/thrust.cu](groups/thrust.cu)
```C++
#include <thrust/device_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <vector>

// every group needs at least one value, or the groups after it move up
std::vector<float> run(const std::vector<int> &group, const std::vector<float> &value, int groups)
{
	thrust::device_vector<int> ggroup(group.begin(), group.end());
	thrust::device_vector<float> gvalue(value.begin(), value.end()), sum(groups), count(groups);
	thrust::sort_by_key(ggroup.begin(), ggroup.end(), gvalue.begin());
	thrust::reduce_by_key(ggroup.begin(), ggroup.end(), gvalue.begin(), thrust::make_discard_iterator(), sum.begin());
	thrust::reduce_by_key(ggroup.begin(), ggroup.end(), thrust::constant_iterator<float>(1), thrust::make_discard_iterator(), count.begin());
	thrust::transform(sum.begin(), sum.end(), count.begin(), sum.begin(), thrust::divides<float>());
	std::vector<float> mean(groups);
	thrust::copy(sum.begin(), sum.end(), mean.begin());
	return mean;
}
```

**Smart CUDA**, 20 lines: [groups/smart.cu](groups/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_030.h"

smartCompute collect(smartView<int> group, smartView<float> value, smartView<float, smartWrite> sum, smartView<int, smartWrite> count)
{
	smartSize i = smartX();
	if (i >= group.size()) return;
	atomicAdd(&sum[group[i]], value[i]);
	atomicAdd(&count[group[i]], 1);
}

std::vector<float> run(const std::vector<int> &group, const std::vector<float> &value, int groups)
{
	smartMemory<int> ggroup;
	smartMemory<float> gvalue;
	ggroup = group;
	gvalue = value;
	auto sum = smartOwn<float>(groups);
	auto count = smartOwn<int>(groups);
	smartLaunch(collect, ggroup.size(), ggroup, gvalue, sum, count);
	smartFor(g, groups, sum, count) { sum[g] /= count[g]; };
	return sum.toVector();
}
```

Thrust sorts the values by group and then adds neighbours. That is the usual way with its algorithms, but sorting takes a little longer. The other two let all threads add to the right group with `atomicAdd`, which works in a normal kernel. It can be slower with only a few groups, because then many threads want the same place.

## Gravity
8000 bodies, and each one pulls on all others: 64 million pulls.

**Plain CUDA**, 37 lines: [nbody/plain.cu](nbody/plain.cu)
```C++
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void findPulls(const float4 *bodies, float4 *pulls, int n)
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
	pulls[i] = make_float4(ax, ay, az, 0);
}

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	const size_t bytes = n * sizeof(float4);
	float4 *gbodies, *gpulls;
	CHECK(cudaMalloc(&gbodies, bytes));
	CHECK(cudaMalloc(&gpulls, bytes));
	CHECK(cudaMemcpy(gbodies, bodies.data(), bytes, cudaMemcpyHostToDevice));
	findPulls<<<(n + 255) / 256, 256>>>(gbodies, gpulls, n);
	CHECK(cudaGetLastError());
	std::vector<float4> pulls(n);
	CHECK(cudaMemcpy(pulls.data(), gpulls, bytes, cudaMemcpyDeviceToHost));
	CHECK(cudaFree(gbodies));
	CHECK(cudaFree(gpulls));
	return pulls;
}
```

**Thrust**, 34 lines: [nbody/thrust.cu](nbody/thrust.cu)
```C++
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <vector>

struct Pull
{
	const float4 *bodies;
	int n;
	__device__ float4 operator()(int i) const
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
		return make_float4(ax, ay, az, 0);
	}
};

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	thrust::device_vector<float4> gbodies(bodies.begin(), bodies.end()), gpulls(n);
	thrust::counting_iterator<int> first(0);
	thrust::transform(thrust::device, first, first + n, gpulls.begin(), Pull{gbodies.data().get(), n});
	std::vector<float4> pulls(n);
	thrust::copy(gpulls.begin(), gpulls.end(), pulls.begin());
	return pulls;
}
```

**Smart CUDA**, 21 lines: [nbody/smart.cu](nbody/smart.cu)
```C++
#include "smartCuda_lib/smartCuda_030.h"

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	std::vector<float4> pulls(n);
	smartFor(i, n, bodies, pulls)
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
		pulls[i] = make_float4(ax, ay, az, 0);
	};
	return pulls;
}
```

The formula is the same in all three. What differs is what stands around it. With CUDA 13.1, Thrust takes 2.24 ms, as long as the others. We did not find out why it takes longer with CUDA 12.0.

## A complete program
These four contain `main` too, and blur a picture: [plain_cuda.cu](plain_cuda.cu), [thrust.cu](thrust.cu), [smart_kernel.cu](smart_kernel.cu) and [smart_for.cu](smart_for.cu).

How much time Smart CUDA adds to each part of a program is measured in [benchmarks/speed](../speed/README.md).
