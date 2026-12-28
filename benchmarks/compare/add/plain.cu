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
