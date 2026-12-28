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
