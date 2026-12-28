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
