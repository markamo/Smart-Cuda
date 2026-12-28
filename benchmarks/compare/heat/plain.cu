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
