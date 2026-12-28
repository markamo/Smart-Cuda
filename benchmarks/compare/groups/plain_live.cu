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
