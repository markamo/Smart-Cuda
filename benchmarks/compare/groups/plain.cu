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
