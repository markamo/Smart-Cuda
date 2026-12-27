#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void blur(const float *in, float *out, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
	out[i + w * j] = (in[i - 1 + w * j] + in[i + 1 + w * j] + in[i + w * (j - 1)] + in[i + w * (j + 1)]) / 4;
}

int main()
{
	const int w = 640, h = 480;
	const size_t bytes = w * h * sizeof(float);
	std::vector<float> image(w * h, 1.0f);
	float *in, *out;
	CHECK(cudaMalloc(&in, bytes));
	CHECK(cudaMalloc(&out, bytes));
	CHECK(cudaMemset(out, 0, bytes));
	CHECK(cudaMemcpy(in, image.data(), bytes, cudaMemcpyHostToDevice));
	dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	blur<<<blocks, threads>>>(in, out, w, h);
	CHECK(cudaGetLastError());
	CHECK(cudaMemcpy(image.data(), out, bytes, cudaMemcpyDeviceToHost));
	CHECK(cudaFree(in));
	CHECK(cudaFree(out));
	printf("%g %g\n", image[0], image[1 + w]);
}
